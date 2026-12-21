"""Paired lateral impulse tests between successive gates on complete laps."""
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

from motor_il.robustness_audit import ReserveEnvironment, summarize
from motor_ppo.environment import load_settings
from motor_ppo.ppo import initialize
from motor_il import tvlqr


class ExpertEnvironment(ReserveEnvironment):
    def policy_command(self, state, latent):
        return latent


def expert_command(env, state, expert):
    packet = state.history[jnp.arange(len(state.gate)), state.delay]
    estimate = env.estimate(state, packet)
    controller = copy.copy(env)
    controller.q = dict(env.q, collective_thrust_max=env.q["collective_thrust_max"]*.99)
    ref, demand, gains = expert
    i = jnp.minimum(state.steps, len(ref)-1)
    def control(x, t):
        return tvlqr.command(controller, x[None], ref[t], demand[t], gains[t])[0][0]
    return jax.vmap(control)(estimate.physical, i)


def load_expert():
    with np.load("artifacts/tvlqr.npz") as data:
        return tuple(jnp.asarray(data[k], jnp.float32) for k in ("reference","demand","gains"))


def build(env, apply, n):
    @jax.jit
    def run(params, key, leg, magnitude):
        reset, timing, direction = jax.random.split(key, 3)
        state = env._reset(reset, n).replace(delay=jnp.ones(n, jnp.int32))
        wait = jax.random.randint(timing, (n,), 10, 36)
        sign = jax.random.rademacher(direction, (n,))

        def step(carry):
            k, s, done, flags, success, gates, lap, clearance, age, hit = carry
            action = (expert_command(env,s,params) if apply is None else
                      apply({"params":params}, env._observe(s))[0])
            active = (s.gate == leg) & ~done
            fire = active & (age == wait)
            # Unannounced impulse just after sampling. Leave telemetry history
            # untouched so neither the predictor nor the actor sees the impulse yet.
            v = s.physical[:, 3:6]
            side = jnp.stack((-v[:, 1], v[:, 0], jnp.zeros(n)), axis=1)
            norm = jnp.linalg.norm(side, axis=1, keepdims=True)
            axis = jnp.where(norm > 1e-6, side/jnp.maximum(norm, 1e-6), jnp.array([1.,0.,0.]))
            dv = (fire * sign * magnitude)[:, None] * axis
            after, info = env._advance(s.replace(physical=s.physical.at[:, 3:6].add(dv)), action)
            return (k+1, after, done | info["done"],
                    jnp.where(done, flags, info["failure_flags"]),
                    success | (~done & info["success"]),
                    jnp.where(done, gates, info["gates"]),
                    jnp.where(done, lap, info["lap_time"]),
                    jnp.where(done, clearance, jnp.minimum(clearance, info["clearance"])),
                    age+active, hit | fire)

        zeros = jnp.zeros(n, jnp.int32)
        mask = jnp.zeros(n, bool)
        result = jax.lax.while_loop(lambda c: (c[0]<env.horizon) & ~jnp.all(c[2]), step,
            (0,state,mask,zeros,mask,zeros,state.lap_time,jnp.full((n,),jnp.inf),zeros,mask))
        return (*result[3:8], result[-1])
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", choices=["tvlqr","original","imitation","ppo"], default="original")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--trained",action="store_true",help="Use local candidates in outputs/disturbance")
    args = parser.parse_args()
    settings, config = load_settings("config/ppo_after_imitation.yaml")
    ranges = yaml.safe_load(Path("config/ppo_robustness.yaml").read_text())["randomization"]
    ranges["observation_delay_ms"] = [0,10]
    settings.update(observe_rpm=True, actor_width=128, predict_delay=True,
                    protect_motor_transient=True, race_random_start_probability=0.,
                    terminate_on_missed_gate=False, robustness_randomization=ranges)
    if args.controller == "tvlqr":
        env = ExpertEnvironment(settings,config,strength=1.,nominal_fraction=0.)
        weights = Path("artifacts/tvlqr.npz").read_bytes()
        params, apply = load_expert(), None
    else:
        env = ReserveEnvironment(settings, config, strength=1., nominal_fraction=0.)
        actor = initialize(settings, jax.random.PRNGKey(0))
        folder = "outputs/disturbance" if args.trained else "artifacts"
        path = ("artifacts/rpm_imitation.msgpack" if args.controller=="original" else
                f"{folder}/disturbance_{args.controller}.msgpack")
        weights = Path(path).read_bytes()
        raw = serialization.msgpack_restore(weights)
        params = serialization.from_state_dict(actor.params, raw["train"]["params"])
        apply = actor.apply_fn
    n, seed = 200, 912371 if args.holdout else 87211
    run = build(env, apply, n)
    key = jax.random.PRNGKey(seed)
    base = jax.device_get(run(params,key,1,0.))
    out = Path("outputs/rpm_audit/midflight")
    if args.trained:
        out = out / "trained"
    if args.holdout:
        out = out / "holdout"
    if args.controller != "original" or args.holdout:
        out = out / args.controller
    out.mkdir(exist_ok=True,parents=True)
    report = dict(sha256=hashlib.sha256(weights).hexdigest(), seed=seed, delay_ms=10,
                  reserve_fraction=.01, ranges={k:v for k,v in ranges.items() if k!="observation_delay_ms"},
                  wait_ticks=[10,35], baseline=summarize(*base[:5]), trials=[])
    print("baseline", report["baseline"]["completed"], flush=True)
    for speed in (.10,.20):
        for leg in range(1,7):
            result = jax.device_get(run(params,key,leg,speed))
            hit = result[-1]
            if not hit.any():
                raise RuntimeError("No impulses applied")
            row = summarize(*(a[hit] for a in result[:5]))
            row.update(after_gate=leg, delta_v_m_s=speed, skipped=int((~hit).sum()),
                       paired_losses=int((hit & base[1] & ~result[1]).sum()),
                       paired_gains=int((hit & ~base[1] & result[1]).sum()))
            print(speed,leg,row["completed"],row["episodes"],row["failures"],flush=True)
            report["trials"].append(row)
            (out/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
