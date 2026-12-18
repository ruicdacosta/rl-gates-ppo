"""Paired stress tests of the frozen RPM imitation actor, without training."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from scipy.stats import binomtest

from motor_ppo.environment import load_settings
from motor_ppo.ppo import initialize
from motor_ppo.robustness import RobustEnvironment


class ReserveEnvironment(RobustEnvironment):
    def policy_command(self, state, latent):
        # Only tighten the controller. _advance still checks the original race limits.
        controller = copy.copy(self)
        controller.q = dict(self.q, collective_thrust_max=self.q["collective_thrust_max"]*.99)
        return super(ReserveEnvironment, controller).policy_command(state, latent)


def build(env, apply, batch):
    @jax.jit
    def run(params, key, ranges, delay):
        # Share the compiled dynamics and use the exact RobustEnvironment
        # sampling equations, changing only the amplitudes between tests.
        e = copy.copy(env)
        e.ranges = dict(ranges, observation_delay_ms=[0, 0])
        initial = e._reset(key, batch)
        initial = initial.replace(delay=jnp.full_like(initial.delay, delay))
        def condition(carry):
            return (carry[0] < e.horizon) & (~jnp.all(carry[2]))
        def step(carry):
            k, state, done, flags, success, gates, lap, clearance = carry
            action = apply({"params":params}, e._observe(state))[0]
            after, info = e._advance(state, action)
            return (k+1, after, done | info["done"],
                    jnp.where(done, flags, info["failure_flags"]),
                    success | (~done & info["success"]),
                    jnp.where(done, gates, info["gates"]),
                    jnp.where(done, lap, info["lap_time"]),
                    jnp.where(done, clearance, jnp.minimum(clearance, info["clearance"])))
        zeros = jnp.zeros(batch, jnp.int32)
        inactive = jnp.zeros(batch, bool)
        return jax.lax.while_loop(condition, step, (0, initial, inactive, zeros, inactive,
                                  zeros, initial.lap_time, jnp.full((batch,), jnp.inf)))[3:]
    return run


def summarize(flags, success, gates, lap, clearance):
    n, k = len(success), int(success.sum())
    times = lap[success]
    interval = binomtest(k, n).proportion_ci(confidence_level=.95, method="exact")
    causes = {1:"collision", 2:"nonfinite", 4:"tilt", 8:"rates", 16:"thrust", 32:"speed",
              64:"distance", 128:"backward", 256:"miss", 512:"exit_timeout", 1024:"timeout"}
    return dict(completed=k, episodes=n, ci95=list(interval),
                mean_s=float(times.mean()) if k else None,
                p95_s=float(np.percentile(times, 95)) if k else None,
                p05_clearance_m=float(np.percentile(clearance[success],5)) if k else None,
                failures={name:int(((flags & flag)!=0).sum()) for flag,name in causes.items()
                          if (flags & flag).any()},
                failed_after_gate=np.bincount(gates[~success],minlength=8).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reserve", action="store_true", help="Test 1% collective thrust reserve")
    parser.add_argument("--predict", action="store_true", help="Replay the previous command over delayed telemetry")
    parser.add_argument("--holdout", action="store_true", help="1000 fresh mild trials with 10 ms delay")
    options = parser.parse_args()
    reserve = options.reserve
    settings, config = load_settings("config/ppo_after_imitation.yaml")
    settings.update(observe_rpm=True, actor_width=128, predict_delay=options.predict, protect_motor_transient=True,
                    race_random_start_probability=0., terminate_on_missed_gate=False)
    environment = ReserveEnvironment if reserve else RobustEnvironment
    env = environment(settings, config, strength=1., nominal_fraction=0.)
    actor = initialize(settings, jax.random.PRNGKey(0))
    weights = Path("artifacts/rpm_imitation.msgpack").read_bytes()
    raw = serialization.msgpack_restore(weights)
    params = serialization.from_state_dict(actor.params, raw["train"]["params"])
    ranges = yaml.safe_load(Path("config/ppo_robustness.yaml").read_text())["randomization"]
    ranges.pop("observation_delay_ms")
    profiles = {
        "launch": {}, "combined_1x": ranges,
        "physics": {k:v for k,v in ranges.items() if not k.startswith(("start_", "measured_"))},
        "sensors": {k:v for k,v in ranges.items() if k.startswith("measured_")},
        "extra_start": {k:v for k,v in ranges.items() if k.startswith("start_")},
        "delay_10ms": {},
        "mass_inertia": {"mass_uniform_fraction":.01},
        "thrust_gain": {"shared_thrust_uniform_fraction":.005},
        "motor_lag": {"motor_time_constants_uniform_fraction":.015},
        "motor_mismatch": {"motor_thrust_uniform_fraction":.002},
        "inertia_extra": {"inertia_extra_uniform_fraction":.005},
        "mass_inertia_20pct": {"mass_uniform_fraction":.20},
        "mass_inertia_30pct": {"mass_uniform_fraction":.30},
    }
    for level in (.25, .5, 2., 5.):
        profiles[f"combined_{level:g}x"] = {k:v*level for k,v in ranges.items()}
    seeds = [27181, 27182]
    run = build(env, actor.apply_fn, 250)
    out = Path("outputs/rpm_audit")
    if reserve:
        profiles = {k:profiles[k] for k in ("combined_1x", "launch", "delay_10ms", "combined_2x")}
        out = out / "reserve"
    if options.predict:
        profiles = {"delay_10ms": {}, "combined_delay_10ms": ranges, "launch": {}}
        out = out / "predicted"
    if options.holdout:
        profiles = {"combined_delay_10ms": ranges}
        seeds = [58301, 58302, 58303, 58304]
        out = out / "holdout"
    out.mkdir(exist_ok=True,parents=True)
    summary = dict(update=int(raw["update"]), sha256=hashlib.sha256(weights).hexdigest(),
                   seeds=seeds, batch=250, predict_delay=options.predict,
                   reserve_fraction=.01 if reserve else 0., profiles={})
    for label, profile in profiles.items():
        delay = int(label.endswith("delay_10ms"))
        args = {k:np.float32(profile.get(k,0.)) for k in ranges}
        results = [jax.device_get(run(params,jax.random.PRNGKey(seed),args,delay)) for seed in seeds]
        joined = [np.concatenate(a) for a in zip(*results)]
        report = summarize(*joined)
        summary["profiles"][label] = dict(**report, ranges=profile, delay_ms=delay*10)
        print(label, report["completed"], report["mean_s"], report["failures"], flush=True)
        (out/"results.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
