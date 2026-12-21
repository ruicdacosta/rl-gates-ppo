"""Export synchronized nominal flights, with identical open-loop verification."""
import json
from pathlib import Path

import numpy as np
from flax import serialization
from motor_ppo.optimal_control import nominal, rollout
from motor_ppo.train import write_json, atomic_bytes


def render(run):
    template = Path(__file__).with_name("four.html").read_text(encoding="utf-8")
    data = json.loads((run/"four.json").read_text())
    page = template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"), allow_nan=False))
    atomic_bytes(run/"four.html", page.encode())


def lqr_flight():
    from motor_il.tvlqr import environment, evaluator, evaluate, summarize
    env = environment()
    with np.load("artifacts/tvlqr.npz") as expert:
        result = evaluate(evaluator(env, 1), 2026, expert["reference"], expert["demand"], expert["gains"])
    report = summarize(result)
    _, (physical, u, _, active, _, _, _, clearance, *_) = result
    n = int(active[:, 0].sum())
    if report["nominal_s"] is None:
        raise RuntimeError("TVLQR failed nominal replay")
    # The scan records the state before each step, including the first inactive step.
    states = physical[:n+1, 0]
    np.testing.assert_array_equal(states[0], np.load("artifacts/free_time.npz")["states"][0])
    samples = np.column_stack((states[:, :3], np.linalg.norm(states[:, 3:6], axis=1),
                               states[:, 6:10], np.vstack((u[:n, 0], u[n-1, 0])), states[:, 3:6]))
    return dict(update=None, expert=True, ticks=n, gate_s=report["nominal_gate_s"],
                clearance_m=float(clearance[:n, 0].min()), success=True, flags=0,
                samples=samples.astype(float).round(6).tolist())


def rpm_flight(path=Path("artifacts/rpm_imitation.msgpack")):
    from motor_ppo.environment import MotorEnvironment
    _, replay = nominal()
    settings = dict(replay.settings, observe_rpm=True, actor_width=128, protect_motor_transient=True)
    closed, _, tape = rollout(MotorEnvironment(settings, replay.config), checkpoint=path)
    report, states, _ = rollout(replay, tape)
    if not closed["success"] or not report["success"]:
        raise RuntimeError("RPM network failed nominal flight")
    np.testing.assert_allclose(closed["gate_s"], report["gate_s"], atol=1e-5)
    samples = np.column_stack((states[:, :3], np.linalg.norm(states[:, 3:6], axis=1),
                               states[:, 6:10], np.vstack((tape, tape[-1])), states[:, 3:6]))
    return dict(**report, update=int(serialization.msgpack_restore(path.read_bytes())["update"]),
                rpm=True, samples=samples.astype(float).round(6).tolist())


def export(run):
    env, replay = nominal()
    run.mkdir(parents=True, exist_ok=True)
    flights = [lqr_flight()]
    for name in ("rpm_imitation", "disturbance_imitation", "disturbance_ppo"):
        flights.append(rpm_flight(Path("artifacts") / (name + ".msgpack")))
    with np.load("artifacts/free_time.npz") as data:
        report, states, tape = rollout(replay, data["commands"])
    if not report["success"] or report["flags"]:
        raise RuntimeError("Optimal control failed replay")
    samples = np.column_stack((states[:, :3], np.linalg.norm(states[:, 3:6], axis=1),
                               states[:, 6:10], np.vstack((tape, tape[-1])), states[:, 3:6]))
    flights.append(dict(**report, update=None, samples=samples.astype(float).round(6).tolist()))
    gates = [dict(p=g.c.tolist(), r=g.R.tolist(), w=g.w, h=g.h) for g in env.environment.gates]
    write_json(run/"four.json", dict(dt=env.dt, physics=env.h, gates=gates, flights=flights))
    render(run)


if __name__ == "__main__":
    export(Path("outputs/replay"))
