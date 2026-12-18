"""Collect RPM-aware TVLQR examples in physically valid recovery windows."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from motor_il import tvlqr
from motor_ppo.environment import MotorEnvironment, load_settings, rotation
from motor_ppo.optimal_control import PhysicalReplay, RPM_SCALE
from motor_ppo.train import write_json

ROOT = Path("outputs/rpm_il")
LEVELS = dict(small=(.01, .05, 1., .10, .01), medium=(.03, .15, 3., .30, .03),
              large=(.05, .30, 6., .60, .05))
TARGETS = dict(small=300000, medium=300000, large=100000)


def setup(smooth=False, protect=False):
    settings, config = load_settings("config/ppo_after_imitation.yaml")
    settings.update(observe_rpm=True, actor_width=128, race_random_start_probability=0.,
                    terminate_on_missed_gate=False, seed=9101, initial_log_std=-3.)
    with np.load("outputs/tvlqr/smooth.npz" if smooth else "artifacts/tvlqr.npz") as data:
        ref, demand, gains = [jnp.asarray(data[k], jnp.float32) for k in ("reference", "demand", "gains")]
    report = json.loads(Path("artifacts/tvlqr.json").read_text())
    times = report["validation"][report["selected"]][report["gains"]]["nominal_gate_s"]
    if smooth:
        times = json.loads(Path("outputs/tvlqr/smooth.json").read_text())["gate_s"]
    gate = jnp.asarray(np.searchsorted(times, np.arange(len(ref))*settings["policy_dt"]), jnp.int32)
    return MotorEnvironment(dict(settings,protect_motor_transient=protect), config), PhysicalReplay(settings, config), (ref, demand, gains, gate)


def perturb(x, z, std):
    p, v, deg, rate, rpm = std
    r = z[:, 6:9]*jnp.deg2rad(deg)
    angle = jnp.linalg.norm(r, axis=1, keepdims=True)
    a, b = r*jnp.sinc(angle/(2*jnp.pi))/2, jnp.cos(angle/2)
    q, w = x[:, 6:9], x[:, 9:10]
    return jnp.concatenate((x[:, :3]+p*z[:, :3], x[:, 3:6]+v*z[:, 3:6],
                            b*q+w*a+jnp.cross(q, a), b*w-jnp.sum(q*a, axis=1, keepdims=True),
                            x[:, 10:13]+rate*z[:, 9:12], x[:, 13:]*(1+rpm*z[:, 12:])), axis=1)


def valid_start(env, x, gate):
    # Avoid teleporting past a pending gate or back across a completed one.
    def distance(k):
        return ((x[:, :3]-env.centres[k])*env.frames[k, :, 0]).sum(1)
    near_next = distance(gate)
    near_prev = distance(jnp.maximum(gate-1, 0))
    return ((env.clearance(x[:, :3]) >= 0) &
            (jnp.linalg.norm(x[:, 3:6], axis=1) <= env.o["velocity_limit"]) &
            (rotation(x[:, 6:10])[:, 2, 2] >= np.cos(np.deg2rad(env.o["tilt_limit_deg"]))) &
            (jnp.abs(x[:, 10:13]) <= jnp.asarray(env.q["body_rate_max"])).all(1) &
            ((x[:, 13:] >= 0) & (x[:, 13:] <= env.q["maximum_rotor_speed"]*60/(2*np.pi))).all(1) &
            (env.actual_thrust(x).sum(1) <= env.q["collective_thrust_max"]) &
            (near_next <= 0) & ((gate == 0) | (near_prev >= 0)))


def teacher(env, x, phase, expert):
    ref, demand, gains, _ = expert
    def single(state, i):
        return tvlqr.command(env, state[None], ref[i], demand[i], gains[i])[0][0]
    return jax.vmap(single)(x, phase)


def window(env, expert, batch=512, length=48):
    ref, demand, _, gate = expert
    @jax.jit
    def generate(key, std):
        k0, k1, k2 = jax.random.split(key, 3)
        i = jax.random.randint(k1, (batch,), 0, len(ref)-length)
        x = ref[i].at[:, 13:].multiply(RPM_SCALE)
        x = perturb(x, jax.random.normal(k2, (batch, 16)), std)
        state = env.reset(k0, batch)
        previous = jnp.where(i[:, None] == 0, state.previous, demand[i-1]**2)
        state = state.replace(physical=x, steps=i, gate=gate[i], previous=previous)
        valid = valid_start(env, x, gate[i])
        def step(s, k):
            u = teacher(env, s.physical, i+k, expert)
            nxt, info = env.advance(s, u)
            return nxt, (env.observe(s), u, s.gate, info["done"])
        last, (obs, u, g, done) = jax.lax.scan(step, state, jnp.arange(length))
        target = ref[i+length]
        valid &= (~done.any(0) & (last.gate == gate[i+length]) &
                  (jnp.linalg.norm(last.physical[:, :3]-target[:, :3], axis=1) < .035) &
                  (jnp.linalg.norm(last.physical[:, 3:6]-target[:, 3:6], axis=1) < .20))
        return valid, obs, u, g, i
    return generate


def main():
    import argparse
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--smooth", action="store_true")
    args = parser.parse_args()
    if args.smooth:
        ROOT = Path("outputs/rpm_smooth")
    ROOT.mkdir(exist_ok=True, parents=True)
    _, env, expert = setup(args.smooth)
    report = {}
    nominal = tvlqr.collect(tvlqr.evaluator(env), *expert[:3], ROOT)
    print("Nominal", nominal, flush=True)
    report["nominal"] = nominal
    gen = window(env, expert)
    key = jax.random.PRNGKey(9400)
    for level, std in LEVELS.items():
        parts, count, attempts = [], 0, 0
        while count < TARGETS[level]:
            key, sub = jax.random.split(key)
            valid, obs, u, gate, start = jax.device_get(gen(sub, jnp.array(std)))
            ids = np.flatnonzero(valid)
            if len(ids):
                parts.append((obs[:, ids].transpose(1,0,2), u[:, ids].transpose(1,0,2),
                              gate[:, ids].T, start[ids]))
                count += len(ids)*len(obs)
            attempts += len(valid)
            if attempts % 5120 == 0:
                print(level, count, "samples from", attempts, "starts", flush=True)
            if attempts >= 300000 and count < TARGETS[level]:
                raise RuntimeError(f"Too few recoverable {level} starts")
        obs, u, gate, start = map(np.concatenate, zip(*parts))
        np.savez(ROOT/f"{level}.npz", observation=obs.reshape(-1,32), expert_thrust_N=u.reshape(-1,4),
                 gate=gate.ravel(), start=start)
        report[level] = dict(samples=count, accepted=len(start), attempted=attempts,
                             gates=np.bincount(gate.ravel(), minlength=7).tolist(), std=std)
        write_json(ROOT/"collection.json", report)
        print(level, report[level], flush=True)


if __name__ == "__main__":
    main()
