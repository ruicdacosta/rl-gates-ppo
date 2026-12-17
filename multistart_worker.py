"""One isolated multi-start attempt. The coordinator records crashes and continues."""
import argparse
import json
from pathlib import Path
import time
import traceback
import yaml
from geometry import load_environment
from optimization import optimize_trajectory
from reporting import save_result, write_json
from method_registry import METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--method", required=True, choices=list(METHODS))
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        config = yaml.safe_load((args.attempt/"configuration_snapshot.yaml").read_text(encoding="utf-8"))
        seed = json.loads((args.attempt/"requested_seed.json").read_text(encoding="utf-8"))
        env = load_environment(config)
        result = optimize_trajectory(args.method, env.gates, env, config, initialization_seed=seed)
        result["attempt_id"], result["requested_seed"] = seed["id"], seed
        save_result(result, args.attempt, config)
        write_json(args.attempt/"worker_status.json", {"completed": True, "accepted": result["accepted"],
                   "wall_time_s": time.perf_counter()-started})
        return 0 if result["accepted"] else 2
    except Exception as exc:
        write_json(args.attempt/"failure.json", {"error": str(exc), "traceback": traceback.format_exc(),
                   "wall_time_s": time.perf_counter()-started})
        print(traceback.format_exc(), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
