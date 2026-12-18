"""Time-varying LQR about a simulator-verified four-motor flight."""
from pathlib import Path
import json

import casadi as ca
import jax
import jax.numpy as jnp
import numpy as np

from motor_ppo.optimal_control import PhysicalReplay, RPM_SCALE, scaled, transition
from motor_ppo.environment import load_settings


def environment():
    settings, config = load_settings("config/ppo_after_imitation.yaml")
    settings.update(race_random_start_probability=0., terminate_on_missed_gate=False)
    return PhysicalReplay(settings, config)


def linearize(env, states, commands):
    """Differentiate the ten RK4 ticks under one held normalized speed demand."""
    x, u = ca.MX.sym("state", 17), ca.MX.sym("demand", 4)
    y = transition(env)(x, u)[0]
    jac = ca.Function("linear", [x, u], [ca.jacobian(y, x), ca.jacobian(y, u)])
    ref = scaled(states[:-1]).T
    demand = np.sqrt(commands.astype(float)/env.fmax)
    n = len(commands)
    A, B = jac.map(n)(ref.T, demand.T)
    return ref, demand, np.asarray(A).T.reshape(n, 17, 17).transpose(0, 2, 1), np.asarray(B).T.reshape(n, 4, 17).transpose(0, 2, 1)


def riccati(A, B, position=5000., velocity=50., attitude=1000., rate=1., motor=.01, effort=1.):
    Q = np.diag([position]*3+[velocity]*3+[attitude]*4+[rate]*3+[motor]*4)
    R = np.eye(4)*effort
    P = Q.copy()
    gains = np.empty((len(A), 4, 17))
    for k in reversed(range(len(A))):
        a, b = A[k], B[k]
        K = np.linalg.solve(R+b.T@P@b, b.T@P@a)
        closed = a-b@K
        P = Q+K.T@R@K+closed.T@P@closed
        P = (P+P.T)/2
        gains[k] = K
    return gains


def limit_delivered(env, physical, u):
    """Reduce only commands whose predicted motor transient exceeds the cap."""
    # Normalize RPM to the speed at individual maximum thrust. A held target
    # cannot change the sign of a first-order motor's RPM error.
    initial = physical[:, 13:]*(2*jnp.pi/60)*np.sqrt(env.kf/env.fmax)
    target = jnp.sqrt(u/env.fmax)
    t = jnp.arange(1, env.substeps+1)[:, None, None]*env.h
    up = jnp.exp(-t/env.q["motor_time_constant_up"])
    down = jnp.exp(-t/env.q["motor_time_constant_down"])
    def safe(scale):
        desired = target*scale[:, None]
        rpm = desired+(initial-desired)*jnp.where(desired > initial, up, down)
        return env.fmax*jnp.max(jnp.sum(rpm**2, axis=2), axis=0) <= env.q["collective_thrust_max"]-2e-6
    one = jnp.ones(len(u))
    ok = safe(one)
    def bisect(_, bounds):
        lo, hi = bounds
        mid = (lo+hi)*.5
        valid = safe(mid)
        return jnp.where(valid, mid, lo), jnp.where(valid, hi, mid)
    scale, _ = jax.lax.fori_loop(0, 14, bisect, (ok.astype(u.dtype), one))
    return u*scale[:, None]**2, ~ok


def command(env, physical, reference, demand, gain, protect=True):
    """Use the current measured state, with sign-aligned xyzw quaternions."""
    x = physical.at[:, 13:].divide(RPM_SCALE)
    flip = (x[:, 6:10]@reference[6:10]) < 0
    x = x.at[:, 6:10].multiply(jnp.where(flip[:, None], -1., 1.))
    raw = demand-(x-reference)@gain.T
    u = env.fmax*jnp.clip(raw, 0., 1.)**2
    factor = jnp.minimum(1., env.q["collective_thrust_max"]/jnp.maximum(1e-8, u.sum(1)))
    clipped = (factor < 1.) | jnp.any((raw < 0.) | (raw > 1.), axis=1)
    u = u*factor[:, None]
    if protect:
        u, limited = limit_delivered(env, physical, u)
        clipped |= limited
    return u, clipped


def evaluator(env, episodes=100):
    """One exact hover plus matched perturbed starts. End each case on first done."""
    @jax.jit
    def run(key, ref, demands, gains):
        state = env.reset(key, episodes)
        hover = state.physical[:1].at[:, 3:9].set(0.).at[:, 9].set(1.)
        state = jax.tree.map(lambda v: jnp.concatenate((v[:1], v)), state)
        state = state.replace(physical=state.physical.at[:1].set(hover))
        def step(carry, k):
            s, done = carry
            i = jnp.minimum(k, len(ref)-1)
            u, clipped = command(env, s.physical, ref[i], demands[i], gains[i])
            after, info = env.advance(s, u)
            error = jnp.linalg.norm(s.physical[:, :3]-ref[i, :3], axis=1)
            data = (s.physical, u, s.gate, ~done, info["success"], info["failure_flags"],
                    info["gate_crossing_times"], info["clearance"], clipped, error, env.observe(s))
            return (after, done | info["done"]), data
        return jax.lax.scan(step, (state, jnp.zeros(episodes+1, bool)), jnp.arange(len(ref)+10))
    return run


def summarize(result):
    (_, done), (_, _, _, active, success, flags, events, clearance, clip, err, _) = result
    success = (active & success).any(0)
    times = np.where(active[:, :, None], events, -1.).max(0)
    failures = np.where(active, flags, 0).max(0)
    mask = success.copy()
    mask[0] = False
    laps = times[mask, -1]
    reasons = {1:"collision", 2:"nonfinite", 4:"tilt", 8:"rates", 16:"thrust", 32:"speed",
               64:"distance", 128:"backward", 256:"miss", 512:"exit_timeout", 1024:"timeout"}
    return dict(nominal_s=float(times[0, -1]) if success[0] else None,
                nominal_gate_s=times[0].tolist(), completed=int(mask.sum()), episodes=len(mask)-1,
                mean_s=float(laps.mean()) if len(laps) else None,
                min_clearance_m=float(clearance[:, mask][active[:, mask]].min()) if len(laps) else None,
                max_error_m=float(err[:, mask][active[:, mask]].max()) if len(laps) else None,
                clipped_fraction=float(clip[:, 1:][active[:, 1:]].mean()),
                failures={name:int(((failures[1:] & flag)!=0).sum()) for flag,name in reasons.items()},
                unfinished=int((~done[1:]).sum()))


def evaluate(run, seed, ref, demand, K):
    return jax.device_get(run(jax.random.PRNGKey(seed), *[jnp.asarray(v, dtype=jnp.float32)
                                                        for v in (ref, demand, K)]))


def collect(run, ref, demand, gains, root):
    observations, actions, episode, ticks = [], [], [], []
    for batch, seed in enumerate((8201, 8202, 8203)):
        _, data = evaluate(run, seed, ref, demand, gains)
        _, u, _, active, success, *_, obs = data
        keep = active & (active & success).any(0)[None, :]
        keep[:, 0] = False  # exclude the extra deterministic hover
        n, k = np.nonzero(keep.T)
        observations.append(obs[k, n])
        actions.append(u[k, n])
        episode.append(n-1+batch*(active.shape[1]-1))
        ticks.append(k)
    samples = np.concatenate(observations)
    labels = np.concatenate(actions)
    ids = np.concatenate(episode)
    if not len(ids) or not np.isfinite(samples).all() or not np.isfinite(labels).all():
        raise RuntimeError("Invalid training examples")
    np.savez_compressed(root/"imitation_dataset.npz", observation=samples, expert_thrust_N=labels,
                        episode=ids, tick=np.concatenate(ticks))
    return dict(samples=len(ids), successful_laps=len(np.unique(ids)), seeds=[8201,8202,8203])


def main():
    root = Path("outputs/tvlqr")
    root.mkdir(exist_ok=True, parents=True)
    env = environment()
    run = evaluator(env)
    reports, candidates = {}, []
    for name, path in [("fast", Path("artifacts/free_time.npz")), ("tracking", root/"tracking.npz"),
                       ("intermediate", root/"intermediate.npz")]:
        with np.load(path) as data:
            ref, demand, A, B = linearize(env, data["states"], data["commands"])
        reports[name] = {}
        for label, kwargs in [("open", None), ("base", {}), ("tight", dict(position=50000., velocity=500., attitude=2000.)),
                              ("soft", dict(position=10000., velocity=200., attitude=500., effort=8.))]:
            K = np.zeros_like(B.transpose(0, 2, 1)) if kwargs is None else riccati(A, B, **kwargs)
            result = evaluate(run, 2026, ref, demand, K)
            report = summarize(result)
            reports[name][label] = report
            print(name, label, report["completed"], report["mean_s"], flush=True)
            if kwargs is not None and report["completed"] == report["episodes"] and report["nominal_s"]:
                score = (round(report["mean_s"], 3), report["clipped_fraction"])
                candidates.append((score, name, label, ref, demand, K))
        (root/"validation.json").write_text(json.dumps(reports, indent=2))
    if not candidates:
        raise RuntimeError("No controller finished every validation lap")
    _, name, label, ref, demand, K = min(candidates, key=lambda row: row[0])
    print("Selected", name, label, flush=True)
    tests = {}
    for seed in range(8101, 8106):
        result = evaluate(run, seed, ref, demand, K)
        tests[seed] = summarize(result)
        print(seed, tests[seed]["completed"], flush=True)
    summary = dict(selected=name, gains=label, validation_seed=2026, validation=reports,
                   held_out=tests, completed=sum(t["completed"] for t in tests.values()),
                   episodes=sum(t["episodes"] for t in tests.values()))
    np.savez_compressed(root/"expert.npz", reference=ref, demand=demand, gains=K)
    if summary["completed"] >= .98*summary["episodes"]:
        summary["dataset"] = collect(run, ref, demand, K, root)
    (root/"report.json").write_text(json.dumps(summary, indent=2))
    print(summary["completed"], "of", summary["episodes"], summary.get("dataset"), flush=True)


if __name__ == "__main__":
    main()
