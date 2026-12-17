"""Seed diversity, release of auxiliary restrictions, and honest search selection."""
import copy
import json
import numpy as np
import casadi as ca
import pytest
from configuration import load_config
from geometry import load_environment
from multistart import structured_seeds, run_multistart
from optimization import initial_guess, time_allocation_initial_guess, build_optimization_problem


def test_shared_seeds_are_distinct_admissible_and_c2():
    config = load_config()
    env = load_environment(config)
    seeds = structured_seeds(env.gates, config)
    assert [s["first_duration_s"] for s in seeds] == [3., 4., 5., 6., 8., 12.]
    assert len({s["input_sha256"] for s in seeds}) == 6
    radius = config["quadrotor"]["collision_radius"]+config["optimization"]["safety_margin"]
    for seed in seeds:
        paths = []
        for degree in (3, 5):
            path = initial_guess(degree, env.gates, config, seed["segment_durations_s"], seed["gate_offsets_m"])
            paths.append(path)
            assert path.durations[0] == seed["first_duration_s"]
            for i, gate in enumerate(env.gates):
                local = gate.to_local(path.control_points[i, :, -1])
                assert np.allclose(local, [0, *seed["gate_offsets_m"][i]])
                assert abs(local[1]) < gate.w/2-radius
                assert abs(local[2]) < gate.h/2-radius
                if i:
                    for order in (0, 1, 2):
                        assert np.allclose(path.segment(i-1, 1., order), path.segment(i, 0., order), atol=1e-7)
        assert np.array_equal(paths[0].durations, paths[1].durations)
        assert np.allclose(paths[0].control_points[:, :, -1], paths[1].control_points[:, :, -1])


@pytest.mark.parametrize("method", ["bezier3", "bezier5", "bspline3", "bspline5", "minsnap7"])
def test_seed_duration_survives_initialization_but_is_released_in_primary(method):
    config = load_config()
    config["optimization"]["initialization_max_iter"] = 30
    env = load_environment(config)
    realized = []
    for seed in (structured_seeds(env.gates, config)[0], structured_seeds(env.gates, config)[-1]):
        trajectory, metadata = time_allocation_initial_guess(method, env.gates, config, seed)
        assert trajectory.durations[0] == pytest.approx(seed["first_duration_s"], abs=1e-5)
        assert metadata["duration_scale"] == 1.
        assert metadata["uniform_dilation_disabled_to_preserve_seed"]
        realized.append(trajectory.durations[0])
        problem = build_optimization_problem(method, env.gates, env, config, warm_start=trajectory)
        lower, upper = np.array(ca.evalf(problem.opti.lbg)), np.array(ca.evalf(problem.opti.ubg))
        expected = {"bezier3": (58, 37), "bezier5": (100, 37),
                    "bspline3": (52, 31), "bspline5": (58, 31), "minsnap7": (22, 1)}
        variables, equalities = expected[method]
        assert int(np.sum(lower == upper)) == equalities  # No seed equalities.
        assert problem.opti.nx == variables
    assert abs(realized[0]-realized[1]) > 8.


def test_multistart_selects_validated_results_and_counts_every_attempt(tmp_path, monkeypatch):
    import multistart
    config = load_config()
    config["optimization"]["methods"] = ["bezier3", "bezier5"]
    config["optimization"]["multistart"]["first_segment_durations_s"] = [3., 4., 5.]
    config["optimization"]["multistart"]["baseline_results_directory"] = None
    config["optimization"]["multistart"]["isolate_attempts"] = False
    env = load_environment(config)
    execution_order = []
    def fake_optimize(method, gates, environment, attempt_config, initialization_seed):
        seed = initialization_seed
        execution_order.append((seed["index"], method))
        path = initial_guess(3 if method == "bezier3" else 5, gates, config,
                             seed["segment_durations_s"], seed["gate_offsets_m"])
        # The fastest candidate is deliberately invalid. It must never win.
        accepted = seed["index"] != 1
        path.durations *= ({1: 1., 2: 6., 3: 5.}[seed["index"]])/path.lap_time
        return {"method": method, "trajectory": path, "accepted": accepted,
                "initialization": {"seed_polynomial": {"segment_durations": seed["segment_durations_s"]}},
                "validation": {"violations": {} if accepted else {"box_collision_m": .1},
                               "metrics": {"gates_successfully_traversed": 7, "maximum_constraint_violation": 0. if accepted else .1}},
                "solver_status": "Solve_Succeeded", "refinement_iterations": 1,
                "timing": {"solver_s": 2., "total_planning_s": 3., "construction_s": .2, "validation_s": .8}}
    monkeypatch.setattr(multistart, "optimize_trajectory", fake_optimize)
    serialized = {}
    def fake_save(result, directory, settings):
        path = directory/"results"/f"{result['method']}_solution.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        serialized[str(path)] = copy.deepcopy(result)
    monkeypatch.setattr(multistart, "save_result", fake_save)
    monkeypatch.setattr(multistart, "_load_worker_result", lambda path, settings: copy.deepcopy(serialized[str(path)]))
    results, summary = run_multistart(env.gates, env, config, tmp_path)
    assert summary["status"] == "complete" and summary["completed_attempts"] == 6
    assert execution_order == [(1, "bezier3"), (1, "bezier5"), (2, "bezier5"),
                               (2, "bezier3"), (3, "bezier3"), (3, "bezier5")]
    for result in results.values():
        assert result["accepted"] and result["trajectory"].lap_time == pytest.approx(5.)
        stats = result["search_statistics"]
        assert stats["accepted_attempts"] == 2 and stats["attempts"] == 3
        assert stats["total_solver_s"] == 6. and stats["total_planning_s"] == 9.
        assert stats["distinct_primary_seeds"] == 3
        assert stats["best_attempt_id"].startswith("start_03")
    saved = json.loads((tmp_path/"results/multistart_summary.json").read_text())
    assert saved["completed_attempts"] == 6
    assert (tmp_path/"results/multistart_attempts.csv").is_file()
    # Simulate interruption before the last attempt was committed. Resume must
    # recover earlier bests and costs, and rerun only the unfinished attempt.
    saved["status"] = "running"
    saved["attempts"].pop()
    (tmp_path/"results/multistart_summary.json").write_text(json.dumps(saved))
    resumed, summary = run_multistart(env.gates, env, config, tmp_path, resume=True)
    assert len(execution_order) == 7 and execution_order[-1] == (3, "bezier5")
    assert summary["status"] == "complete" and len(summary["attempts"]) == 6
    for result in resumed.values():
        assert result["accepted"] and result["trajectory"].lap_time == pytest.approx(5.)
        assert result["search_statistics"]["total_solver_s"] == 6.


def test_isolated_worker_crash_is_reported(tmp_path, monkeypatch):
    import multistart
    class CrashedWorker:
        returncode = 17
        pid = 123456
        def poll(self):
            return self.returncode
    monkeypatch.setattr(multistart.subprocess, "Popen", lambda *args, **kwargs: CrashedWorker())
    with pytest.raises(RuntimeError, match="Worker exit 17"):
        multistart._isolated_attempt("bezier3", tmp_path, load_config(), lambda *args: None)
    assert (tmp_path/"worker_console.log").is_file()


def test_real_isolated_worker_writes_result(tmp_path):
    import yaml
    import multistart
    config = load_config()
    config["environment"]["gates"] = config["environment"]["gates"][:1]
    config["environment"]["gate_order"] = [1]
    o = config["optimization"]
    o.update(max_refinements=0, constraint_intervals=5, validation_dt=.01,
             feasibility_initialization=False, initialization_max_iter=5,
             solver_log_directory=str(tmp_path/"results/ipopt_logs"), failed_solver_diagnostic_max_samples=1000)
    o["ipopt"].update(max_iter=60, max_cpu_time=10.)
    o["multistart"]["attempt_wall_time_limit_s"] = 120.
    env = load_environment(config)
    seed = structured_seeds(env.gates, config)[0]
    (tmp_path/"configuration_snapshot.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path/"requested_seed.json").write_text(json.dumps(seed), encoding="utf-8")
    result = multistart._isolated_attempt("bezier3", tmp_path, config, lambda *args: None)
    assert result["trajectory"].degree == 3
    assert len(result["trajectory"].durations) == 1
    assert (tmp_path/"worker_status.json").is_file()
    assert result["initialization"]["requested_seed"]["first_duration_s"] == 3.
