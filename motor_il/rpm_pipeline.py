"""Queue performance then randomized PPO only behind verified RPM-aware policies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import yaml

from motor_ppo.train import write_json


def eligible(report, floor=98):
    return (report["episodes"] == 100 and report["completed"] >= floor
            and report["mean_s"] is not None and report["mean_s"] < 5.094193)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--resume-performance", action="store_true",
                        help="Restore an interrupted performance run, including its original training plan")
    args = parser.parse_args()
    root = args.source
    status = root/"pipeline.json"
    def stage(name, **details):
        print(name, details, flush=True)
        write_json(status, dict(stage=name, **details))
    stage("imitation")
    while not (root/"test.json").exists():
        if (root/"status.json").exists() and json.loads((root/"status.json").read_text())["status"]=="failed":
            raise RuntimeError("Imitation training failed")
        time.sleep(10)
    selected = json.loads((root/"best.json").read_text())
    independent = json.loads((root/"test.json").read_text())
    if not all(eligible(r) for r in (selected, independent)):
        stage("needs_recovery", validation=selected, test=independent)
        return
    settings = yaml.safe_load((root/"configuration.yaml").read_text())["ppo"]
    assert settings["observe_rpm"] and settings["actor_width"] == 128
    speed, robust = root/"performance", root/"robustness"
    settings.update(phase="speed", output=str(speed), reference_checkpoint=str(root/"best.msgpack"),
                    initial_log_std=-3., updates=args.updates, num_envs=256, learning_rate=1e-6,
                    potential_reference_lap_s=selected["mean_s"], minimum_validation_success=.98,
                    rollback_success_floor=.95, evaluation_episodes=100, evaluation_seed=9103,
                    test_episodes=100, test_seed=9305, evaluation_interval=50,
                    fine_tuning_source="RPM-aware imitation", seed=9201)
    config = root/"performance.yaml"
    if args.resume_performance:
        if not (speed/"latest.msgpack").is_file() or (robust/"latest.msgpack").exists():
            parser.error("Expected an interrupted performance checkpoint before robustness training")
        training_args = ["--resume", str(speed)]
    else:
        config.write_text(yaml.safe_dump(settings))
        training_args = ["--config", str(config)]
    stage("performance")
    result = subprocess.run([sys.executable,"-u","-m","motor_ppo.train",*training_args,"--no-animation"])
    if result.returncode not in (0,2):
        raise RuntimeError("Performance training failed")
    report = json.loads((speed/"status.json").read_text())
    if (report["status"] != "complete" or report["independent_test"]["eval_success_rate"] < .98):
        stage("needs_performance_review", status=report["status"])
        return
    plan = yaml.safe_load(Path("config/ppo_robustness.yaml").read_text())
    plan.update(source_run=str(speed), output=str(robust), num_envs=256, seed=9501,
                evaluation_seed=9502, test_seed=9503)
    config = root/"robustness.yaml"
    config.write_text(yaml.safe_dump(plan))
    stage("robustness")
    subprocess.run([sys.executable,"-u","-m","motor_ppo.robust_train","--config",str(config)], check=True)
    stage(json.loads((robust/"status.json").read_text())["status"])


if __name__ == "__main__":
    main()
