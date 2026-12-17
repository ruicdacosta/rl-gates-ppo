"""Offline CrazyRun minimum-time trajectory experiment; no ROS/Gazebo required."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import time
import traceback
import copy
from configuration import load_config
from geometry import load_environment
from optimization import optimize_trajectory
from reporting import save_result, save_results, write_json
from trajectories import elevate_degree
from method_registry import METHODS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Directory containing the three YAML files")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-animation", action="store_true")
    parser.add_argument("--multistart", action="store_true", help="Run all structured seven-segment starts for each method")
    parser.add_argument("--output", type=Path, help="New experiment directory (must not already exist)")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted multi-start experiment in place")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.resume:
        if args.config or args.methods or args.output:
            parser.error("--resume uses the saved experiment configuration")
        import yaml
        config = yaml.safe_load((args.resume/"results/configuration_snapshot.yaml").read_text(encoding="utf-8"))
        config["project_root"] = str(Path(__file__).resolve().parent)
        config["optimization"]["multistart"]["enabled"] = True
    o = config["optimization"]
    if args.methods:
        o["methods"] = args.methods
    if args.no_plots:
        o["plots"] = False
    if args.no_animation:
        o["animation"] = False
    if args.multistart:
        o["multistart"]["enabled"] = True
    stamp = datetime.now(ZoneInfo("Europe/Lisbon")).strftime("%Y%m%d_%H%M%S_%f")
    output = args.resume or args.output or Path(config["project_root"])/o["output_directory"]/stamp
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    o["solver_log_directory"] = str((output/"results"/"ipopt_logs").resolve())
    (output/"results").mkdir(exist_ok=True)
    import yaml
    (output/"results"/"configuration_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    environment = load_environment(config)
    results, failures = {}, {}
    print(f"Experiment directory: {output.resolve()}", flush=True)
    if o.get("multistart", {}).get("enabled", False):
        from multistart import run_multistart
        results, search_summary = run_multistart(environment.gates, environment, config, output, resume=bool(args.resume))
        failures = {method: "No evaluable attempt" for method in o["methods"] if method not in results}
        if failures:
            write_json(output/"failures.json", failures)
    else:
        for method in o["methods"]:
            print(f"Optimizing {method} ...", flush=True)
            try:
                result = optimize_trajectory(method, environment.gates, environment, config)
                results[method] = result
                save_result(result, output, config)
            except Exception as exc:
                failures[method] = {"error": str(exc), "traceback": traceback.format_exc()}
                write_json(output/"failures.json", failures)
                print(f"{method} failed: {exc}", flush=True)
    diagnostic = None
    if o["degree_elevation_diagnostic"] and "bezier3" in results and results["bezier3"]["accepted"]:
        diagnostic_config = copy.deepcopy(config)
        diagnostic_config["optimization"]["solver_log_directory"] += "/degree_elevation_diagnostic"
        diagnostic = optimize_trajectory("bezier5", environment.gates, environment, diagnostic_config,
                                         elevate_degree(results["bezier3"]["trajectory"], 5))
        diagnostic["method"] = "bezier5_degree_elevated_diagnostic"
        save_result(diagnostic, output, config)
    visualization_times = {}
    if results:
        save_results(results, output, config, environment)
        if o["plots"] or o["animation"]:
            from visualization import plot_comparison, animate_comparison
            if o["plots"]:
                started = time.perf_counter()
                plot_comparison(results, environment, config, output)
                visualization_times["plots_s"] = time.perf_counter()-started
            if o["animation"]:
                accepted_results = {name: result for name, result in results.items() if result["accepted"]}
                if accepted_results:
                    started = time.perf_counter()
                    animate_comparison(accepted_results, environment, config, output)
                    visualization_times["animation_s"] = time.perf_counter()-started
        save_results(results, output, config, environment, visualization_times)
        for name, result in results.items():
            print(f"{name}: {result['trajectory'].lap_time:.4f} s, feasible={result['accepted']}; "
                  f"violations={result['validation']['violations']}", flush=True)
    # Nonzero exit means the requested comparison was not entirely accepted.
    return 0 if not failures and all(result["accepted"] for result in results.values()) and results else 2


if __name__ == "__main__":
    raise SystemExit(main())
