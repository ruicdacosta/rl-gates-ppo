"""Re-optimize the free-time lap with space for feedback corrections."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from motor_ppo.free_time import optimize
from motor_ppo.optimal_control import nominal, rollout, transition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intermediate", action="store_true")
    intermediate = parser.parse_args().intermediate
    name = "intermediate" if intermediate else "tracking"
    env, replay = nominal()
    model = transition(env)
    # These are planning bounds only. Dynamics and validation remain unchanged.
    plan = copy.copy(env)
    plan.o = dict(env.o, velocity_limit=2.93 if intermediate else 2.84,
                  tilt_limit_deg=56. if intermediate else 54.)
    plan.q = dict(env.q, collective_thrust_max=.38 if intermediate else .375)
    plan.radius += .008 if intermediate else .012
    with np.load("artifacts/free_time.npz") as data:
        states, commands = data["states"], data["commands"]
    times = json.loads(Path("artifacts/free_time.json").read_text())["best"]["gate_s"]
    tape, solver = optimize(plan, model, states, commands, times, 420 if intermediate else 435, 65)
    report, trace, tape = rollout(replay, tape)
    if not report["success"]:
        raise RuntimeError("Reference rejected by the original simulator")
    root = Path("outputs/tvlqr")
    root.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(root/f"{name}.npz", states=trace, commands=tape)
    (root/f"{name}.json").write_text(json.dumps(dict(solver=solver, replay=report), indent=2))


if __name__ == "__main__":
    main()
