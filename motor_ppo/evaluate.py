"""Evaluate a saved policy on a separate test seed without training or selection."""
import argparse
from pathlib import Path
import yaml
import jax
import jax.numpy as jnp
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.ppo import initialize
from motor_ppo.evaluation import evaluate, mesh_check
from motor_ppo.train import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/ppo_after_imitation"))
    parser.add_argument("--checkpoint", choices=("best", "latest"), default="best")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--animate", action="store_true", help="Refresh policy.gif with the test rollout")
    args = parser.parse_args(argv)
    if args.episodes < 1: parser.error("episodes must be positive")
    saved = yaml.safe_load((args.run/"configuration.yaml").read_text())
    settings, config = saved["ppo"], saved["model"]
    settings["race_random_start_probability"] = 0.
    settings["terminate_on_missed_gate"] = False
    config["project_root"] = str(Path(__file__).resolve().parents[1])
    env = MotorEnvironment(settings, config)
    train = initialize(settings, jax.random.PRNGKey(0))
    checkpoint = serialization.msgpack_restore((args.run/f"{args.checkpoint}.msgpack").read_bytes())
    params = serialization.from_state_dict(train.params, checkpoint["train"]["params"])
    train = train.replace(params=jax.tree.map(jnp.asarray, params))
    report, rollout = evaluate(env, train, args.seed, args.episodes)
    rollout.update(checkpoint_steps=int(checkpoint["update"])*settings["num_envs"]*settings["rollout_steps"],
                   checkpoint_update=int(checkpoint["update"]), evaluation_split="test; not used for checkpoint selection")
    report["evaluation_split"] = "test; not used for checkpoint selection"
    report["mesh_diagnostic"] = mesh_check(env, rollout)
    write_json(args.run/"test_report.json", report)
    write_json(args.run/"test_rollout.json", rollout)
    print(report, flush=True)
    if args.animate:
        from motor_ppo.visualization import animate_rollout
        animate_rollout(args.run, "test_rollout.json")


if __name__ == "__main__": main()
