"""Lossless polynomial solutions, sampled references and comparable metrics."""
from pathlib import Path
import csv
import json
import platform
import hashlib
import numpy as np
import casadi as ca
import yaml
from method_registry import METHODS


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=json_default, allow_nan=False), encoding="utf-8")


def result_metrics(result):
    metrics = {**result["validation"]["metrics"], **result["constraint_statistics"],
            "optimization_computation_s": result["timing"]["solver_s"],
            "problem_construction_s": result["timing"]["construction_s"],
            "total_planning_s": result["timing"]["total_planning_s"],
            "refinement_s_included_in_other_timings": result["timing"]["refinement_s"],
            "independent_validation_s": result["timing"]["validation_s"],
            "solver_iterations": result["solver_iterations"],
            "refinement_iterations": result["refinement_iterations"],
            "ipopt_return_status": result["solver_status"], "trajectory_feasible": result["accepted"]}
    if result.get("search_statistics"):
        metrics.update({f"multistart_{key}": value for key, value in result["search_statistics"].items()})
    return metrics


def save_result(result, output, config):
    output = Path(output)/"results"
    output.mkdir(parents=True, exist_ok=True)
    name = result["method"]
    trajectory = result["trajectory"]
    gates = result["validation"]["gate_crossings"]
    requested_dt = config["optimization"]["plot_dt"]
    export_cap = config["optimization"].get("export_max_samples", 100000)
    export_dt = max(requested_dt, trajectory.lap_time/(export_cap-1))
    record = {**trajectory.to_dict(), "method": name, "objective_value_s": trajectory.lap_time,
              "accepted": result["accepted"], "solver_status": result["solver_status"],
              "gate_crossing_times": trajectory.crossing_times.tolist(),
              "gate_crossing_positions": [gate["position"] for gate in gates],
              "gate_crossing_local_offsets": [[gate["u_m"], gate["v_m"]] for gate in gates],
              "validation": result["validation"], "computation_times": result["timing"],
              "metrics": result_metrics(result), "solver_history": result["history"]}
    record["initialization"] = result.get("initialization")
    record["post_finish_duration_s"] = result["history"][-1].get("post_finish_duration_s")
    record["constraint_nodes"] = result.get("constraint_nodes")
    record["attempt_id"] = result.get("attempt_id")
    record["requested_seed"] = result.get("requested_seed")
    record["search_statistics"] = result.get("search_statistics")
    if name in METHODS:
        record["representation"] = {key: value for key, value in METHODS[name].items() if key != "color"}
        if METHODS[name]["family"] == "bspline":
            from splines import bspline_control_fit, bspline_knots
            record["representation"]["knots_s"] = bspline_knots(trajectory.durations, trajectory.degree).tolist()
            record["representation"]["global_control_points"] = bspline_control_fit(trajectory.control_points, trajectory.durations, trajectory.degree).T.tolist()
        elif METHODS[name]["family"] == "minimum_snap":
            record["representation"]["construction"] = "Minimum integrated squared snap at fixed crossing positions/times; outer objective is lap time only"
    record["sample_export_dt_s"] = export_dt
    record["sample_export_budget_exceeded"] = export_dt > requested_dt
    write_json(output/f"{name}_solution.json", record)
    reference = trajectory.sample(export_dt)
    columns = {"time_s": reference["time"], "segment_id": reference["segment_id"]}
    for key, prefix, unit in (("position", "", "m"), ("velocity", "v", "m_s"),
                              ("acceleration", "a", "m_s2"), ("jerk", "j", "m_s3")):
        for axis, label in enumerate("xyz"):
            columns[f"{prefix}{label}_{unit}"] = reference[key][:, axis]
    for axis, label in enumerate(("roll", "pitch", "yaw")):
        columns[f"{label}_rad"] = reference["rpy"][:, axis]
    columns["thrust_N"] = reference["thrust"]
    for axis, label in enumerate("xyz"):
        columns[f"omega_{label}_rad_s"] = reference["omega"][:, axis]
    with (output/f"{name}_trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def save_results(results, output, config, environment, visualization_times=None):
    output = Path(output)/"results"
    output.mkdir(parents=True, exist_ok=True)
    metrics = {name: result_metrics(result) for name, result in results.items()}
    with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", *metrics])
        for metric in next(iter(metrics.values())):
            writer.writerow([metric, *[value[metric] for value in metrics.values()]])
    with (output/"gate_crossings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gate", "method", "crossing_time_s", "u_m", "v_m", "normal_speed_m_s", "passed"])
        for name, result in results.items():
            for gate in result["validation"]["gate_crossings"]:
                writer.writerow([gate["gate"], name, gate["time_s"], gate["u_m"], gate["v_m"], gate["normal_speed_m_s"], gate["passed"]])
    (output/"configuration_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    geometry_path = Path(config["project_root"])/config["environment"]["geometry_file"]
    metadata = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
                "numpy": np.__version__, "casadi": ca.__version__, "geometry_sha256": hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
                "provenance": environment.provenance,
                "visualization_timings": visualization_times or {},
                "timing_note": "refinement_s overlaps construction, solver and validation totals; do not add it again",
                "results": {name: {"history": result["history"], "timing": result["timing"],
                                   "initialization": result.get("initialization"),
                                   "search_statistics": result.get("search_statistics")} for name, result in results.items()}}
    if all(name in results and results[name]["accepted"] for name in ("bezier3", "bezier5")):
        t3, t5 = [results[name]["trajectory"].lap_time for name in ("bezier3", "bezier5")]
        metadata["quintic_lap_time_improvement_percent"] = 100*(t3-t5)/t3
    write_json(output/"solver_statistics.json", metadata)
