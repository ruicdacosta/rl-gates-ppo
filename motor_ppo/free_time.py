"""Minimum lap time on a fixed-rate motor grid with a variable hold count."""
import argparse
import json
from pathlib import Path

import casadi as ca
import numpy as np

from motor_ppo.optimal_control import (nominal, transition, shooting, retime,
                                       rollout, reconstruct, check_model)


def nearest_box(env):
    p = ca.SX.sym("position", 3)
    distances = []
    for box in env.environment.boxes:
        local = box.R.T @ (p-box.c)
        outside = ca.fmax(ca.fabs(local)-box.half, 0)
        distances.append(ca.sumsqr(outside))
    return ca.Function("nearest", [p], [ca.mmin(ca.vertcat(*distances))])


def event(path, time, h):
    """Same linear crossing interpolation as the simulator, including at a grid knot."""
    tick = ca.fmin(path.size2()-1, ca.fmax(0, time/h))
    index = ca.fmin(path.size2()-2, ca.floor(tick))
    before = path[:, index]
    delta = path[:, index+1]-before
    return before+(tick-index)*delta, delta/h


def problem(env, step, states, inputs, gates):
    n = len(inputs)
    op, x, a, positions, _, _ = shooting(env, step, states, inputs, 0)
    op.subject_to(x[2, :] >= env.radius+.004)
    op.subject_to(nearest_box(env).map(n+1)(x[:3, :]) >= (env.radius+.004)**2)
    times = op.variable(len(gates))
    op.set_initial(times, gates)
    op.subject_to(times[0] >= 0)
    op.subject_to(times[1:]-times[:-1] >= 1e-6)
    op.subject_to(op.bounded(0, n*env.dt-times[-1], env.o["post_finish_max_time"]))
    path = ca.horzcat(x[:3, 0], positions)
    for i, gate in enumerate(env.environment.gates):
        point, velocity = event(path, times[i], env.h)
        local = gate.R.T @ (point-gate.c)
        opening = np.asarray(env.openings[i])
        op.subject_to(local[0] == 0)
        op.subject_to(op.bounded(-opening, local[1:], opening))
        op.subject_to(gate.R[:, 0].reshape(1, 3) @ velocity >= 1e-6)
    finish = env.environment.gates[-1]
    normal = finish.R[:, 0].reshape(1, 3)
    op.subject_to(normal@(x[:3, -1]-finish.c) >= env.exit_distance)
    forward = normal@x[3:6, :]
    after = ca.DM(np.arange(n+1)*env.dt).T > times[-1]
    op.subject_to(ca.if_else(after, forward, 1.) >= env.o["min_crossing_speed"])
    op.minimize(times[-1])
    return op, x, a, times


def optimize(env, step, states, commands, gates, count, iterations):
    guess, controls, events = retime(states, commands, gates, count/len(commands))
    op, x, a, times = problem(env, step, guess, controls, events)
    op.solver("ipopt", {"print_time": False}, dict(max_iter=iterations,
              hessian_approximation="limited-memory", mu_strategy="adaptive",
              tol=1e-5, print_level=5, print_frequency_iter=10))
    print("Optimizing", count, "holds", flush=True)
    try:
        sol = op.solve_limited()
    except RuntimeError:
        if op.stats()["return_status"] not in ("Infeasible_Problem_Detected",
                "Restoration_Failed", "Search_Direction_Becomes_Too_Small"):
            raise
        sol = op.debug
    stats = op.stats()
    tape = reconstruct(env, step, sol.value(x), sol.value(a), controls)
    return tape, dict(holds=count, iterations=stats["iter_count"],
                      status=stats["return_status"], predicted_s=float(sol.value(times[-1])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=55)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--resume", action="store_true", help="Continue from the best verified tape in the output directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/free_time"))
    args = parser.parse_args()
    if min(args.iterations, args.trials, args.stride) < 1:
        parser.error("Search settings must be positive")
    env, replay = nominal()
    step = transition(env)
    with np.load("artifacts/nominal.npz") as data:
        seed, states, commands = rollout(replay, data["commands"])
        baseline, _, _ = rollout(replay, data["ppo_commands"])
    if not seed["success"] or not baseline["success"]:
        raise RuntimeError("Reference replays failed")
    check_model(env, step, states, commands)
    args.output.mkdir(exist_ok=True, parents=True)
    best = seed
    history = []
    stride = args.stride
    if args.resume:
        previous = json.loads((args.output/"summary.json").read_text())
        with np.load(args.output/"best.npz") as saved:
            best, states, commands = rollout(replay, saved["commands"])
        if (not best["success"] or not np.allclose(best["gate_s"], previous["best"]["gate_s"], atol=1e-5)
                or not np.allclose(seed["gate_s"], previous["seed"]["gate_s"], atol=1e-5)):
            raise RuntimeError("Saved replay or initial seed changed")
        history = previous["trials"]
        for info in history:
            if not info["accepted"]:
                stride //= 2
        if not stride:
            raise RuntimeError("Command search exhausted at single-hold resolution")
    count = len(commands)-stride
    for _ in range(args.trials):
        if count <= 0:
            break
        tape, info = optimize(env, step, states, commands, best["gate_s"], count, args.iterations)
        report, trace, used = rollout(replay, tape)
        info["replay"] = report
        improved = report["success"] and report["gate_s"][-1] < best["gate_s"][-1]
        info["accepted"] = improved
        history.append(info)
        if improved:
            best, states, commands = report, trace, used
            count = len(commands)-stride
        else:
            stride //= 2
            count = len(commands)-stride
        old, new = baseline["gate_s"][-1], best["gate_s"][-1]
        summary = dict(ppo=baseline, seed=seed, best=best, trials=history,
                       gain_s=old-new, ppo_excess_percent=100*(old/new-1))
        np.savez_compressed(args.output/"best.npz", commands=commands, states=states)
        (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        print("Verified best", new, flush=True)
        if stride == 0 and not improved:
            break


if __name__ == "__main__":
    main()
