"""Verify evaluated checkpoint identities and publish compact simulation results."""
from pathlib import Path
import hashlib
import json


ROOT = Path("outputs/rpm_audit")
CHECKPOINTS = {"tvlqr":"tvlqr.npz", "original":"rpm_imitation.msgpack",
               "imitation":"disturbance_imitation.msgpack", "ppo":"disturbance_ppo.msgpack"}


def read(path):
    return json.loads(path.read_text())


def main():
    training = Path("outputs/disturbance")
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained",action="store_true",help="Report local candidates")
    args = parser.parse_args()
    data = {k:read(training/(k+".json")) for k in ("examples","imitation","ppo")} if args.trained else {}
    subset = "trained" if args.trained else ""
    runs = {}
    for controller, checkpoint in CHECKPOINTS.items():
        folder = training if args.trained and controller in ("imitation","ppo") else Path("artifacts")
        digest = hashlib.sha256((folder/checkpoint).read_bytes()).hexdigest()
        lateral = read(ROOT/"midflight"/subset/"holdout"/controller/"results.json")
        mixed = read(ROOT/"mixed"/subset/(controller+".json"))
        if digest != lateral["sha256"] or digest != mixed["sha256"]:
            raise ValueError(f"Stale report for {controller}")
        if lateral["seed"] != 912371 or mixed["seeds"] != list(range(912411,912415)):
            raise ValueError("Unexpected holdout seeds")
        if len(lateral["trials"]) != 12 or len(mixed["cases"]) != 5:
            raise ValueError("Incomplete evaluation")
        print(controller,"unperturbed",lateral["baseline"]["completed"],lateral["baseline"]["mean_s"])
        for size in (.1,.2):
            rows = [r for r in lateral["trials"] if r["delta_v_m_s"]==size]
            print(size, sum(r["completed"] for r in rows), sum(r["episodes"] for r in rows),
                  [round(100*r["completed"]/r["episodes"],1) for r in rows])
        print("mixed", [r["completed"] for r in mixed["cases"].values()])
        runs[controller] = dict(lateral=lateral,mixed=mixed)
    data["holdout"] = runs
    (ROOT/("trained_results.json" if args.trained else "results.json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
