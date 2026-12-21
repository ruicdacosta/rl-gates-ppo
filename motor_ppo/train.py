"""Full-track motor PPO; --config config/ppo.yaml explicitly selects hover."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import traceback
from datetime import datetime, timezone
import importlib.metadata
import numpy as np
import yaml
import jax
import jax.numpy as jnp
from flax import serialization
from motor_ppo.environment import load_settings, MotorEnvironment
from motor_ppo.ppo import initialize, build_update
from motor_ppo.evaluation import evaluate, mesh_check
from motor_ppo.objectives import actor_parameter,restore_best_actor,admissible_speed,assert_reference_compatibility,paired_comparison


def atomic_bytes(path, contents):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_bytes(contents)
    # Windows readers can hold the training metrics file across a refresh.
    deadline = time.monotonic() + 30
    delay = .025
    while True:
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if time.monotonic() >= deadline: raise
            time.sleep(delay)
            delay = min(.5, delay*2)


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, indent=2, allow_nan=False).encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--task", choices=["hover", "race"])
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="Continue an existing run and its optimizer/RNG/environment states")
    parser.add_argument("--warm-start", type=Path, help="Initialize network weights only; starts a new task/run")
    parser.add_argument("--no-animation", action="store_true")
    args = parser.parse_args(argv)
    settings, config = load_settings(args.config or Path(__file__).resolve().parents[1]/"config/ppo_after_imitation.yaml")
    if args.resume:
        if args.task or args.num_envs or args.output or args.warm_start or args.config:
            parser.error("--resume loads the saved configuration; only --updates and --no-animation may override")
        saved = yaml.safe_load((args.resume/"configuration.yaml").read_text())
        settings, config = saved["ppo"], saved["model"]
    for name in ("task", "num_envs", "updates"):
        if getattr(args, name) is not None: settings[name] = getattr(args, name)
    config["project_root"] = str(Path(__file__).resolve().parents[1])
    speed=settings.get('phase')=='speed'
    reference_path=None
    if speed:
        settings.setdefault("protect_motor_transient", True)
        reference_path=Path(config['project_root'])/settings['reference_checkpoint']
        reference_config=yaml.safe_load((reference_path.parent/'configuration.yaml').read_text())
        assert_reference_compatibility(settings,config,reference_config)
        if not args.resume:
            if args.warm_start and args.warm_start.resolve()!=reference_path.resolve():
                parser.error('Speed fine-tuning must start from the configured reference checkpoint')
            args.warm_start=reference_path
    if settings["num_envs"] < 1 or settings["updates"] < 1:
        parser.error("num-envs and updates must be positive")
    output = args.resume or args.output or Path(settings["output"])
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    snapshot = {"ppo": settings, "model": config}
    (output/"configuration.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False))
    run = {"status": "initializing", "pid": os.getpid(), "task": settings["task"], "num_envs": settings["num_envs"],
           "phase":settings.get('phase','acquisition'),"reward_objective":settings.get('reward_objective','gate_progress'),
           "potential_shaping":settings.get('potential_shaping',False),
           "potential_reference_lap_s":settings.get('potential_reference_lap_s'),
           "planned_updates": settings["updates"], "update": 0, "steps": 0,
           "physics_backend": "Crazyflow first_principles.dynamics + batched quaternion-normalized RK4",
           "actions": "Four motor thrust commands in N, SDF order FR/BL/FL/BR; no onboard controller",
           "model_notes": "Nominal drag-free model; propeller gyroscopic inertia omitted. Not identified for hardware deployment.",
           "warm_start": str(args.warm_start) if args.warm_start else None,
           "curriculum_history": settings.get("curriculum_history", []),
           "devices": [str(d) for d in jax.devices()], "python": platform.python_version(),
           "versions": {p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "flax", "optax", "crazyflow")}}
    run["source_sha256"]={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("environment.py","ppo.py","evaluation.py","train.py","objectives.py")}
    def status(phase):
        if settings.get('phase_start_update') is not None:
            start=settings['phase_start_update'];start_steps=start*settings['num_envs']*settings['rollout_steps']
            run.update(phase_start_update=start,phase_start_steps=start_steps,
                       phase_update=max(0,run['update']-start),phase_steps=max(0,run['steps']-start_steps),
                       phase_planned_updates=settings['updates']-start)
        run.update(status=phase, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/"status.json", run)
    status("initializing")
    print(f"Output: {output.resolve()} | {settings['num_envs']} parallel worlds | {run['devices']}", flush=True)
    env = MotorEnvironment(settings, config)
    evaluation_env = env
    if env.task == "race":
        evaluation_settings = dict(settings, race_random_start_probability=0.,terminate_on_missed_gate=False)
        evaluation_env = MotorEnvironment(evaluation_settings, config)
    key, init_key, reset_key = jax.random.split(jax.random.PRNGKey(settings["seed"]), 3)
    train = initialize(settings, init_key)
    state = env.reset(reset_key, settings["num_envs"])
    obs = env.observe(state)
    payload = dict(train=train, state=state, obs=obs, key=key, update=jnp.array(0))
    records, start_update, best_score = [], 0, None
    reference_report=None
    if args.resume:
        payload = serialization.from_bytes(payload, (output/"latest.msgpack").read_bytes())
        train, state, obs, key = [payload[k] for k in ("train", "state", "obs", "key")]
        start_update = int(payload["update"])
        records = json.loads((output/"metrics.json").read_text())
        if (output/"best.json").exists():
            old = json.loads((output/"best.json").read_text())["report"]
            best_score = (old["eval_success_rate"], old["eval_mean_gates"] if env.task == "race" else old["eval_mean_duration_s"],
                          -old["eval_lap_s"] if old["eval_lap_s"] is not None else -old["eval_position_rmse_m"] if env.task == "hover" else old["eval_mean_return"])
        if speed:
            reference_report=json.loads((output/'speed_reference.json').read_text())['validation']
    elif args.warm_start:
        raw = serialization.msgpack_restore(args.warm_start.read_bytes())
        loaded=serialization.from_state_dict(train.params,raw['train']['params'])
        params={name:(loaded[name] if not settings.get('actor_only_warm_start') or actor_parameter(name) else value)
                for name,value in train.params.items()}
        params['log_std']=jnp.asarray(params['log_std'])+settings.get('log_std_shift',0.)
        train = train.replace(params=jax.tree.map(jnp.asarray,params))
        payload["train"] = train
    update_fn = build_update(env, settings)
    if speed:run['rollbacks']=sum(bool(record.get('rolled_back',False)) for record in records)
    run.update(update=start_update,steps=start_update*settings["num_envs"]*settings["rollout_steps"])
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    writer = EventFileWriter(str(output/"tensorboard"))
    csv_fields = ["update", "steps", "episodes", "episode_return", "train_success_rate", "train_crash_rate", "saturation_fraction",
                  "actor_loss", "value_loss", "entropy", "approximate_kl", "clip_fraction", "transitions_per_second",
                  "eval_success_rate", "eval_mean_return", "eval_position_rmse_m", "eval_mean_gates", "eval_min_clearance_m",
                  "eval_mean_duration_s", "eval_lap_s", "eval_max_gates", "evaluation_seed", "evaluation_episodes",
                  "baseline_lap_s","best_lap_s","lap_improvement_percent","validation_reliability_met","rolled_back",
                  "value_explained_variance","predicted_value_mean","target_value_mean","latent_std_mean"]
    csv_path = output/"metrics.csv"
    if args.resume and csv_path.exists():
        with csv_path.open(newline="") as stream: csv_fields=next(csv.reader(stream))
    if not args.resume:
        with csv_path.open("w", newline="") as stream: csv.DictWriter(stream, fieldnames=csv_fields).writeheader()
    def save_records(record):
        records.append(record)
        write_json(output/"metrics.json", records)
        with csv_path.open("a", newline="") as stream:
            csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="ignore").writerow(record)
        summary = Summary(value=[Summary.Value(tag=k, simple_value=float(v)) for k, v in record.items()
                                  if isinstance(v, (float, int)) and k not in ("steps", "update")])
        writer.add_event(Event(wall_time=time.time(), step=record["steps"], summary=summary)); writer.flush()
    def validate(record, payload, baseline=False):
        nonlocal best_score,reference_report
        status("evaluating")
        report, rollout = evaluate(evaluation_env, payload["train"], settings["evaluation_seed"], settings["evaluation_episodes"])
        record.update(report)
        if speed and baseline:
            if not admissible_speed(report,settings['minimum_validation_success']):
                raise RuntimeError('Reference policy no longer meets the validation reliability floor; refusing speed tuning')
            reference_report=report
            write_json(output/'speed_reference.json',dict(validation=report,source_checkpoint=str(reference_path),
                       checkpoint_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                       objective='Base successful return = 27 - lap_time_s; optional potential shaping subtracts Phi(initial). Failures receive an additional penalty.'))
        rollout.update(checkpoint_steps=record["steps"], checkpoint_update=record["update"])
        write_json(output/"latest_rollout.json", rollout)
        if baseline: write_json(output/"baseline_rollout.json", rollout)
        # A low position error from an early crash must not beat full-duration flight.
        score = (report["eval_success_rate"], report["eval_mean_gates"] if env.task == "race" else report["eval_mean_duration_s"],
                 -report["eval_lap_s"] if report["eval_lap_s"] is not None else -report["eval_position_rmse_m"] if env.task == "hover" else report["eval_mean_return"])
        eligible=not speed or admissible_speed(report,settings['minimum_validation_success'])
        if speed and best_score is not None:
            eligible=eligible and report['eval_lap_s'] < -best_score[2]-settings.get('minimum_time_gain_s',.01)
        if eligible and (best_score is None or score > best_score):
            best_score = score
            checkpoint_bytes=serialization.to_bytes(payload)
            atomic_bytes(output/"best.msgpack", checkpoint_bytes)
            write_json(output/"best_rollout.json", rollout)
            write_json(output/"best.json", dict(selection_score=score, steps=record["steps"], update=record["update"], report=report,
                       checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest()))
        run["latest_validation"] = report
        run["objective_achieved"] = bool(report["eval_success_rate"] > 0) if env.task == "race" else bool(report["eval_success_rate"] >= 1.)
        if speed:
            record.update(baseline_lap_s=reference_report['eval_lap_s'],best_lap_s=-best_score[2],
                          validation_reliability_met=admissible_speed(report,settings['minimum_validation_success']),
                          lap_improvement_percent=100*(reference_report['eval_lap_s']+best_score[2])/reference_report['eval_lap_s'])
            run.update(baseline_lap_s=reference_report['eval_lap_s'],best_lap_s=-best_score[2],
                       lap_improvement_percent=record['lap_improvement_percent'],
                       objective_achieved=-best_score[2]<reference_report['eval_lap_s']-settings.get('minimum_time_gain_s',.01))
        if env.task=="race":
            print(f"VALIDATION step {record['steps']:,}: full laps {report['eval_success_rate']:.0%}, "
                  f"mean/max gates {report['eval_mean_gates']:.2f}/{report['eval_max_gates']}, lap {report['eval_lap_s']}",flush=True)
        else:
            print(f"VALIDATION step {record['steps']:,}: success {report['eval_success_rate']:.0%}, "
                  f"position RMSE {report['eval_position_rmse_m']:.3f} m",flush=True)
    started = time.perf_counter()
    try:
        if not args.resume:
            initial = dict(update=0, steps=0)
            validate(initial, payload, baseline=True)
            save_records(initial)
            atomic_bytes(output/"latest.msgpack", serialization.to_bytes(payload))
        for iteration in range(start_update+1, settings["updates"]+1):
            run.update(update=iteration, steps=(iteration-1)*settings["num_envs"]*settings["rollout_steps"])
            status("compiling" if iteration == start_update+1 else "training")
            step_start = time.perf_counter()
            train, state, obs, key, report = update_fn(train, state, obs, key,jnp.asarray(iteration))
            report = jax.device_get(report)
            seconds = time.perf_counter()-step_start
            if not all(np.isfinite(v).all() for v in jax.tree.leaves(train.params)):
                raise RuntimeError("Nonfinite PPO parameters; latest good checkpoint retained")
            transitions = settings["num_envs"]*settings["rollout_steps"]
            record = {k:float(v) for k,v in report.items()}
            record.update(update=iteration, steps=iteration*transitions, transitions_per_second=transitions/seconds)
            payload = dict(train=train, state=state, obs=obs, key=key, update=jnp.array(iteration))
            if iteration % settings["evaluation_interval"] == 0 or iteration == settings["updates"]:
                validate(record, payload)
                if speed and record['eval_success_rate']<settings.get('rollback_success_floor',0.):
                    selected=serialization.msgpack_restore((output/'best.msgpack').read_bytes())
                    reference_params=serialization.from_state_dict(train.params,selected['train']['params'])
                    train=restore_best_actor(train,jax.tree.map(jnp.asarray,reference_params))
                    key,reset_key=jax.random.split(key)
                    state=env.reset(reset_key,settings['num_envs']);obs=env.observe(state)
                    payload=dict(train=train,state=state,obs=obs,key=key,update=jnp.array(iteration))
                    record['rolled_back']=True
                    run['rollbacks']=run.get('rollbacks',0)+1
                    print('RESTORED best actor after validation reliability dropped; critic retained.',flush=True)
            atomic_bytes(output/"latest.msgpack", serialization.to_bytes(payload))
            save_records(record)
            run.update(update=iteration, steps=record["steps"], elapsed_session_s=time.perf_counter()-started,
                       last_update_s=seconds, latest_training=record)
            if iteration % 10 == 0 or iteration == 1:
                print(f"UPDATE {iteration}/{settings['updates']} | {record['steps']:,} transitions | "
                      f"{record['transitions_per_second']:.0f}/s | KL {record['approximate_kl']:.4f}", flush=True)
            if iteration % settings["animation_interval"] == 0:
                from motor_ppo.visualization import animate_rollout, learning_plot
                status("rendering")
                learning_plot(output)
                if not args.no_animation: animate_rollout(output)
            status("training")
            if (env.task == "race" and settings.get('stop_on_success',True) and "eval_success_rate" in record and
                    record["eval_success_rate"] >= settings.get("target_validation_success",1.)):
                run["completion_reason"]="validation_success_target_reached"
                break
        from motor_ppo.visualization import animate_rollout, learning_plot
        status("rendering")
        learning_plot(output)
        best_rollout = json.loads((output/"best_rollout.json").read_text())
        write_json(output/"mesh_diagnostic.json", mesh_check(env, best_rollout))
        objective_achieved = env.task != "race" or best_score[0] > 0
        if speed:
            objective_achieved=-best_score[2]<reference_report['eval_lap_s']-settings.get('minimum_time_gain_s',.01)
        run.setdefault("completion_reason","training_budget_finished")
        run["objective_achieved"] = objective_achieved
        if env.task == "race" and (objective_achieved or speed):
            # Freeze selection before this independent test. Never tune/select on it.
            raw=serialization.msgpack_restore((output/"best.msgpack").read_bytes())
            selected=train.replace(params=serialization.from_state_dict(train.params,raw["train"]["params"]))
            test_seed=settings.get('test_seed',settings['evaluation_seed']+1)
            test_report,test_rollout=evaluate(evaluation_env,selected,test_seed,settings.get("test_episodes",100))
            test_report["evaluation_split"]="test; not used for checkpoint selection"
            test_rollout.update(checkpoint_steps=int(raw["update"])*settings["num_envs"]*settings["rollout_steps"],
                                checkpoint_update=int(raw["update"]),evaluation_split=test_report["evaluation_split"])
            test_report["mesh_diagnostic"]=mesh_check(evaluation_env,test_rollout)
            write_json(output/"test_report.json",test_report);write_json(output/"test_rollout.json",test_rollout)
            run["independent_test"]=test_report
            if speed:
                raw_reference=serialization.msgpack_restore(reference_path.read_bytes())
                original=selected.replace(params=serialization.from_state_dict(selected.params,raw_reference['train']['params']))
                reference_test,_=evaluate(evaluation_env,original,test_seed,settings.get('test_episodes',100))
                write_json(output/'reference_test_report.json',reference_test)
                comparison=paired_comparison(reference_test,test_report)
                write_json(output/'speed_comparison.json',comparison)
                run['speed_comparison']=comparison
        if not args.no_animation: animate_rollout(output)
        status("complete" if objective_achieved else "budget_exhausted")
    except KeyboardInterrupt:
        status("interrupted")
        print("Interrupted; resume from latest.msgpack in the same directory.", flush=True)
    except Exception:
        run["error"] = traceback.format_exc()
        status("failed")
        raise
    finally:
        writer.close()
    return 0 if run["status"]=="complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
