"""Reproducible seven-segment multi-start, with every attempt retained."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import time
import traceback
import subprocess
import sys
import os
import numpy as np
import yaml
from optimization import optimize_trajectory
from reporting import save_result, write_json
from trajectories import Trajectory


def _load_worker_result(path, config):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = ("variables", "equality_constraints", "inequality_constraints",
            "maximum_equality_residual", "maximum_inequality_violation")
    return {"method": data["method"], "trajectory": Trajectory.from_dict(data, config["quadrotor"]),
            "validation": data["validation"], "accepted": data["accepted"],
            "solver_status": data["solver_status"], "history": data["solver_history"],
            "initialization": data.get("initialization"), "timing": data["computation_times"],
            "constraint_statistics": {key: data["metrics"][key] for key in keys},
            "constraint_nodes": data.get("constraint_nodes"),
            "refinement_iterations": data["metrics"]["refinement_iterations"],
            "solver_iterations": data["metrics"]["solver_iterations"]}


def _isolated_attempt(method, attempt_dir, config, heartbeat):
    """A native solver failure cannot terminate the coordinator or other starts."""
    command = [sys.executable, "-u", str(Path(config["project_root"])/"multistart_worker.py"),
               "--method", method, "--attempt", str(attempt_dir.resolve())]
    budget = config["optimization"]["multistart"]["attempt_wall_time_limit_s"]
    started = time.perf_counter()
    with (attempt_dir/"worker_console.log").open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=config["project_root"], stdout=stream, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        last_heartbeat = -30.
        while process.poll() is None:
            elapsed = time.perf_counter()-started
            if elapsed-last_heartbeat >= 30.:
                heartbeat(process.pid, elapsed)
                last_heartbeat = elapsed
            if elapsed > budget:
                if sys.platform == "win32":
                    # A Windows venv executable can be a launcher with a child
                    # interpreter. Terminate only this owned worker's process tree.
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                else:
                    process.kill()
                process.wait()
                raise RuntimeError(f"Attempt exceeded the common {budget:g} s wall-time guard; worker terminated")
            time.sleep(.5)
    solution = attempt_dir/"results"/f"{method}_solution.json"
    if not solution.is_file():
        failure = attempt_dir/"failure.json"
        reason = json.loads(failure.read_text(encoding="utf-8"))["error"] if failure.is_file() else "worker exited without a completed result"
        raise RuntimeError(f"Worker exit {process.returncode}: {reason}; see {attempt_dir/'worker_console.log'}")
    return _load_worker_result(solution, config)


def structured_seeds(gates, config):
    """Identical geometric/time input seeds for cubic and quintic construction."""
    o = config["optimization"]
    settings = o["multistart"]
    radius = config["quadrotor"]["collision_radius"]+o["safety_margin"]
    limits = np.array([[g.w/2-radius, g.h/2-radius] for g in gates])
    alternating = np.where(np.arange(len(gates)) % 2 == 0, 1., -1.)
    zeros = np.zeros(len(gates))
    patterns = [("centres", zeros, zeros),
                ("alternating_width", alternating, zeros),
                ("alternating_height", zeros, alternating),
                ("opposite_width", -alternating, zeros),
                ("opposite_height", zeros, -alternating),
                ("diagonal", alternating, -alternating)]
    seeds = []
    for i, first_time in enumerate(settings["first_segment_durations_s"]):
        name, u, v = patterns[i % len(patterns)]
        offsets = np.column_stack((u, v))*limits*settings["offset_fraction"]
        points = np.vstack((config["environment"]["initial_position"],
                            [g.to_world([0., *uv]) for g, uv in zip(gates, offsets)]))
        durations = np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1)/o["initial_speed"], .5)
        durations[0] = first_time
        seed = {"id": f"start_{i+1:02d}_t1_{float(first_time):g}", "index": i+1,
                "first_duration_s": float(first_time), "offset_pattern": name,
                "gate_offsets_m": offsets.tolist(), "segment_durations_s": durations.tolist(),
                "segments": len(gates)}
        seed["input_sha256"] = hashlib.sha256(json.dumps(seed, sort_keys=True).encode()).hexdigest()
        seeds.append(seed)
    return seeds


def _violation_score(result, config):
    """Display fallback only. A small score never substitutes for acceptance."""
    validation = result["validation"]
    tolerance = config["optimization"]["validation_tolerances"]
    scales = {"velocity_m_s": tolerance["velocity"], "box_collision_m": tolerance["collision"],
              "mesh_collision_m": tolerance["collision"], "ground_plane_m": tolerance["collision"],
              "thrust_upper_N": tolerance["thrust"], "thrust_lower_N": tolerance["thrust"],
              "tilt_rad": tolerance["tilt_rad"]}
    return max([float(value)/scales.get(name, tolerance["body_rate"] if "omega_" in name else 1.)
                for name, value in validation["violations"].items()], default=0.)


def _baseline_reference(config, method):
    directory = config["optimization"]["multistart"].get("baseline_results_directory")
    if not directory:
        return None
    path = Path(config["project_root"])/directory/f"{method}_solution.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"file": str(path), "accepted": bool(data["accepted"]),
            "lap_time_s": data["objective_value_s"], "included_as_new_attempt": False}


def run_multistart(gates, environment, config, output, resume=False):
    """Run all starts sequentially; select exclusively by validated lap time."""
    if len(gates) != 7:
        raise ValueError("This experiment is explicitly the seven-gate/seven-segment comparison")
    if not config["optimization"]["time_allocation_initialization"]:
        raise ValueError("Structured multi-start requires the seed-preserving initialization stage")
    output = Path(output)
    results_dir = output/"results"
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds = structured_seeds(gates, config)
    methods = config["optimization"]["methods"]
    best, display_fallback, attempts = {}, {}, []
    started = time.perf_counter()
    summary = {"status": "running", "segments_per_method": 7, "seeds": seeds,
               "coordinator_pid": os.getpid(),
               "planned_attempts": len(seeds)*len(methods), "completed_attempts": 0,
               "attempts": attempts, "best": {},
               "execution_policy": "Sequential paired starts; method order alternates between pairs",
               "selection_policy": "Lowest lap time among IPOPT-successful, independently validated attempts only",
               "primary_constraints": "Unchanged; seed-only duration/offset equalities are removed before minimum-time optimization",
               "baseline_reference": {method: _baseline_reference(config, method) for method in methods}}
    previous_elapsed = 0.
    if resume:
        summary = json.loads((results_dir/"multistart_summary.json").read_text(encoding="utf-8"))
        if summary["seeds"] != seeds or set(summary["baseline_reference"]) != set(methods):
            raise ValueError("Cannot resume with different methods or seeds")
        attempts = summary["attempts"]
        previous_elapsed = summary.get("elapsed_experiment_s", 0.)
        if summary.get("current_attempt"):
            summary.setdefault("interrupted_worker_checkpoints", []).append(summary["current_attempt"])
        summary.update(status="running", coordinator_pid=os.getpid(), resumes=summary.get("resumes", 0)+1)
        for row in attempts:
            path = Path(row["output_directory"])/"results"/f"{row['method']}_solution.json"
            if not path.is_file():
                continue  # Exceptions need not have an evaluable polynomial.
            result = _load_worker_result(path, config)
            result.update(attempt_id=row["attempt_id"], requested_seed=next(s for s in seeds if s["id"] == row["attempt_id"]))
            method = row["method"]
            if method not in display_fallback or _violation_score(result, config) < _violation_score(display_fallback[method], config):
                display_fallback[method] = result
            if result["accepted"] and (method not in best or result["trajectory"].lap_time < best[method]["trajectory"].lap_time):
                best[method] = result
    completed = {(row["method"], row["attempt_id"]) for row in attempts}

    def checkpoint(current=None):
        summary["current_attempt"] = current
        summary["completed_attempts"] = len(attempts)
        summary["elapsed_experiment_s"] = previous_elapsed+time.perf_counter()-started
        summary["best"] = {name: {"attempt_id": value["attempt_id"], "lap_time_s": value["trajectory"].lap_time}
                           for name, value in best.items()}
        write_json(results_dir/"multistart_summary.json", summary)
        if attempts:
            fields = ["method", "attempt_id", "first_duration_seed_s", "offset_pattern", "primary_seed_first_duration_s",
                      "final_first_duration_s", "lap_time_s", "accepted", "solver_status", "solver_s", "total_planning_s",
                      "refinement_iterations", "gates_passed", "maximum_constraint_violation", "error", "output_directory"]
            with (results_dir/"multistart_attempts.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader(); writer.writerows(attempts)

    checkpoint()
    for seed in seeds:
        method_order = methods if seed["index"] % 2 else list(reversed(methods))
        for method in method_order:
            if (method, seed["id"]) in completed:
                continue
            attempt_dir = output/"attempts"/method/seed["id"]
            attempt_dir.mkdir(parents=True, exist_ok=resume)
            attempt_config = copy.deepcopy(config)
            attempt_config["optimization"]["solver_log_directory"] = str((attempt_dir/"results"/"ipopt_logs").resolve())
            attempt_config["optimization"]["failed_solver_diagnostic_max_samples"] = config["optimization"]["multistart"].get("failed_diagnostic_max_samples", 10000)
            (attempt_dir/"configuration_snapshot.yaml").write_text(yaml.safe_dump(attempt_config, sort_keys=False), encoding="utf-8")
            write_json(attempt_dir/"requested_seed.json", seed)
            checkpoint({"method": method, "seed": seed["id"], "output_directory": str(attempt_dir)})
            print(f"MULTI-START {len(attempts)+1}/{summary['planned_attempts']}: {method}, {seed['id']}", flush=True)
            attempt_start = time.perf_counter()
            row = {"method": method, "attempt_id": seed["id"], "first_duration_seed_s": seed["first_duration_s"],
                   "offset_pattern": seed["offset_pattern"], "accepted": False, "error": None,
                   "output_directory": str(attempt_dir)}
            try:
                if config["optimization"]["multistart"].get("isolate_attempts", True):
                    def heartbeat(pid, elapsed):
                        checkpoint({"method": method, "seed": seed["id"], "worker_pid": pid,
                                    "attempt_elapsed_s": elapsed, "output_directory": str(attempt_dir)})
                    result = _isolated_attempt(method, attempt_dir, attempt_config, heartbeat)
                else:
                    result = optimize_trajectory(method, gates, environment, attempt_config, initialization_seed=seed)
                result["attempt_id"] = seed["id"]
                result["requested_seed"] = seed
                save_result(result, attempt_dir, attempt_config)
                primary_seed = result["initialization"]["seed_polynomial"]
                row.update(primary_seed_first_duration_s=primary_seed["segment_durations"][0],
                           primary_seed_sha256=hashlib.sha256(json.dumps(primary_seed, sort_keys=True).encode()).hexdigest(),
                           final_first_duration_s=float(result["trajectory"].durations[0]),
                           lap_time_s=result["trajectory"].lap_time, accepted=result["accepted"],
                           solver_status=result["solver_status"], solver_s=result["timing"]["solver_s"],
                           total_planning_s=result["timing"]["total_planning_s"],
                           construction_s=result["timing"]["construction_s"], validation_s=result["timing"]["validation_s"],
                           refinement_iterations=result["refinement_iterations"],
                           gates_passed=result["validation"]["metrics"]["gates_successfully_traversed"],
                           maximum_constraint_violation=result["validation"]["metrics"]["maximum_constraint_violation"],
                           validation_violations=result["validation"]["violations"])
                if method not in display_fallback or _violation_score(result, config) < _violation_score(display_fallback[method], config):
                    display_fallback[method] = result
                if result["accepted"] and (method not in best or result["trajectory"].lap_time < best[method]["trajectory"].lap_time):
                    best[method] = result
                    save_result(result, output, config)
                    print(f"NEW BEST {method}: {result['trajectory'].lap_time:.6f} s ({seed['id']})", flush=True)
            except Exception as exc:
                row.update(error=str(exc), solver_status="exception", solver_s=None,
                           total_planning_s=time.perf_counter()-attempt_start)
                write_json(attempt_dir/"coordinator_failure.json", {"error": str(exc), "traceback": traceback.format_exc()})
                print(f"{method} {seed['id']} failed: {exc}", flush=True)
            row["elapsed_attempt_s"] = time.perf_counter()-attempt_start
            row["worker_isolated"] = config["optimization"]["multistart"].get("isolate_attempts", True)
            if row["worker_isolated"]:
                row["optimizer_planning_s"] = row["total_planning_s"]
                row["total_planning_s"] = row["elapsed_attempt_s"]
            attempts.append(row)
            checkpoint()

    selected = {}
    for method in methods:
        method_rows = [row for row in attempts if row["method"] == method]
        feasible_rows = [row for row in method_rows if row["accepted"]]
        accepted_times = [row["lap_time_s"] for row in feasible_rows]
        aggregate = {"attempts": len(method_rows), "accepted_attempts": len(feasible_rows),
                     "total_solver_s": sum(row.get("solver_s") or 0. for row in method_rows),
                     "solver_time_is_complete": all(row.get("solver_s") is not None for row in method_rows),
                     "unattributed_failure_wall_s": sum(row["total_planning_s"] for row in method_rows if row.get("solver_s") is None),
                     "total_planning_s": sum(row["total_planning_s"] for row in method_rows),
                     "total_elapsed_attempt_s": sum(row["elapsed_attempt_s"] for row in method_rows),
                     "best_attempt_id": best[method]["attempt_id"] if method in best else None,
                     "best_feasible_lap_s": min(accepted_times) if accepted_times else None,
                     "median_feasible_lap_s": float(np.median(accepted_times)) if accepted_times else None,
                     "worst_feasible_lap_s": max(accepted_times) if accepted_times else None,
                     "distinct_primary_seeds": len({row["primary_seed_sha256"] for row in method_rows if "primary_seed_sha256" in row})}
        reference = summary["baseline_reference"][method]
        aggregate["baseline_lap_s"] = reference["lap_time_s"] if reference and reference["accepted"] else None
        aggregate["improvement_over_baseline_percent"] = (100*(aggregate["baseline_lap_s"]-min(accepted_times))/aggregate["baseline_lap_s"]
                                                        if aggregate["baseline_lap_s"] and accepted_times else None)
        summary.setdefault("method_statistics", {})[method] = aggregate
        if method in best or method in display_fallback:
            chosen = best.get(method, display_fallback.get(method))
            chosen["search_statistics"] = aggregate
            selected[method] = chosen
            save_result(chosen, output, config)
    summary["status"] = "complete"
    checkpoint()
    return selected, summary
