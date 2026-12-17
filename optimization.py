"""Simultaneous geometry/time optimization with CasADi Opti and IPOPT."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
import casadi as ca
from dynamics import flatness_function
from trajectories import traj_curves, Trajectory, BezierBasis, seed_data
from method_registry import METHODS
from splines import bspline_extraction, bspline_control_fit, bspline_initial_guess, minimum_snap_controls, minimum_snap_initial_guess


def obj_function(segment_durations):
    return ca.sum1(ca.vec(segment_durations))


def smooth_box_signed_distance(position, box, epsilon):
    """C2 lower bound on signed OBB distance, with useful interior gradients.

    Exact signed distance is ||max(q,0)|| + min(max(q),0). Every
    replacement below underestimates its corresponding term. Unlike exterior
    squared distance, this provides a restoration direction inside a solid.
    Called on one position by a mapped SX kernel.
    """
    y = ca.mtimes(ca.DM(box.R.T), position-ca.repmat(ca.DM(box.c), 1, position.shape[1]))
    z = ca.sqrt(y*y+epsilon**2)-epsilon-ca.repmat(ca.DM(box.half), 1, position.shape[1])
    positive = ca.if_else(z > 0, z*z*z/(z*z+epsilon**2), 0)
    outside = ca.sqrt(ca.sum1(positive*positive)+epsilon**2)-epsilon
    maximum = ca.mmax(z)
    # Explicit shifting is essential: unshifted exp(z/eps) overflows at metre scales.
    maximum_lower = maximum+epsilon*ca.log(ca.sum1(ca.exp((z-maximum)/epsilon)))-epsilon*np.log(3.)
    inside = (maximum_lower-ca.sqrt(maximum_lower**2+epsilon**2))/2
    return outside+inside


@lru_cache(maxsize=None)
def _curve_kernel(degree):
    """Keep AD local to a single curve node instead of differentiating large slices."""
    basis = BezierBasis(degree)
    controls = ca.SX.sym("controls", 3, degree+1)
    duration, s = ca.SX.sym("duration"), ca.SX.sym("s")
    return ca.Function(f"curve_degree_{degree}", [controls, duration, s],
                       [basis.derivative(controls, duration, s, order) for order in range(4)])


def initial_guess(degree, gates, config, durations=None, crossing_offsets=None):
    """Equality-constrained minimum-jerk interpolation for both degrees.

    This quadratic calculation is only an initializer, solved with NumPy linear
    algebra. IPOPT is the sole trajectory optimization solver.
    """
    n, d = len(gates), degree
    e, o, q = config["environment"], config["optimization"], config["quadrotor"]
    knots, durations = seed_data(gates, config, durations, crossing_offsets)
    basis = BezierBasis(degree)
    fixed = np.zeros((n*(d+1), 3))
    unknown = []
    for i in range(n):
        fixed[i*(d+1)] = knots[i]
        fixed[i*(d+1)+d] = knots[i+1]
        unknown.extend(range(i*(d+1)+1, i*(d+1)+d))
    rows, targets = [], []
    for order, target in ((1, e["initial_velocity"]), (2, e["initial_acceleration"])):
        row = np.zeros(n*(d+1))
        row[:d+1] = basis.derivative(np.eye(d+1), durations[0], 0., order)
        rows.append(row); targets.append(target)
    for i in range(n-1):
        for order in (1, 2):
            row = np.zeros(n*(d+1))
            row[i*(d+1):(i+1)*(d+1)] = basis.derivative(np.eye(d+1), durations[i], 1., order)
            row[(i+1)*(d+1):(i+2)*(d+1)] = -basis.derivative(np.eye(d+1), durations[i+1], 0., order)
            rows.append(row); targets.append([0., 0., 0.])
    E = np.asarray(rows)
    A, rhs = E[:, unknown], np.asarray(targets)-E@fixed
    x0 = np.linalg.lstsq(A, rhs, rcond=None)[0]
    _, singular, vh = np.linalg.svd(A, full_matrices=True)
    rank = np.sum(singular > singular[0]*1e-12)
    null = vh[rank:].T
    if null.shape[1]:
        nodes, weights = np.polynomial.legendre.leggauss(5)
        cost = []
        for i in range(n):
            for node, weight in zip((nodes+1)/2, weights/2):
                row = np.zeros(n*(d+1))
                row[i*(d+1):(i+1)*(d+1)] = np.sqrt(weight*durations[i])*basis.derivative(np.eye(d+1), durations[i], node, 3)
                cost.append(row)
        cost = np.asarray(cost)
        free_cost = cost[:, unknown]
        correction = np.linalg.lstsq(free_cost@null, -(free_cost@x0+cost@fixed), rcond=None)[0]
        x0 += null@correction
    fixed[unknown] = x0
    controls = fixed.reshape(n, d+1, 3).transpose(0, 2, 1)
    return Trajectory(d, controls, durations, q, e["initial_yaw"])


def method_initial_guess(method, gates, config, durations=None, crossing_offsets=None):
    definition = METHODS[method]
    if definition["family"] == "bspline":
        return bspline_initial_guess(definition["degree"], gates, config, durations, crossing_offsets)
    if definition["family"] == "minimum_snap":
        return minimum_snap_initial_guess(gates, config, durations, crossing_offsets)
    return initial_guess(definition["degree"], gates, config, durations, crossing_offsets)


@dataclass
class OptimizationProblem:
    opti: object
    durations: object
    offsets: object
    controls: list
    nodes: list
    construction_time: float
    exit_duration: object
    representation: object


def _decision_geometry(flag_traj, gates, config):
    o, e, q = config["optimization"], config["environment"], config["quadrotor"]
    basis = traj_curves(flag_traj)
    n, d = len(gates), basis.degree
    opti = ca.Opti()
    durations, offsets = opti.variable(n), opti.variable(2, n)
    opti.subject_to(durations >= o["min_duration"])
    radius = q["collision_radius"]+o["safety_margin"]
    endpoints = [ca.DM(e["initial_position"])]
    for i, gate in enumerate(gates):
        endpoints.append(ca.DM(gate.c)+ca.mtimes(ca.DM(gate.R[:, 1:]), offsets[:, i]))
        opti.subject_to(opti.bounded(-gate.w/2+radius, offsets[0, i], gate.w/2-radius))
        opti.subject_to(opti.bounded(-gate.h/2+radius, offsets[1, i], gate.h/2-radius))
    family = METHODS[flag_traj]["family"]
    representation = {"family": family}
    if family == "bspline":
        coefficients = opti.variable(3, n+d)
        representation["coefficients"] = coefficients
        controls = [coefficients@E.T for E in bspline_extraction(durations, d)]
        opti.subject_to(controls[0][:, 0] == endpoints[0])
        for i in range(n):
            opti.subject_to(controls[i][:, -1] == endpoints[i+1])
        for order, name in ((1, "initial_velocity"), (2, "initial_acceleration")):
            opti.subject_to(basis.derivative(controls[0], durations[0], 0., order) == ca.DM(e[name]))
    elif family == "minimum_snap":
        controls = minimum_snap_controls(durations, ca.horzcat(*endpoints), e["initial_velocity"], e["initial_acceleration"])
    else:
        controls = []
        for i in range(n):
            if i == 0:
                p1 = endpoints[0]+durations[0]/d*ca.DM(e["initial_velocity"])
                p2 = 2*p1-endpoints[0]+durations[0]**2/(d*(d-1))*ca.DM(e["initial_acceleration"])
                internal = ca.horzcat(p1, p2)
                if d > 3:
                    internal = ca.horzcat(internal, opti.variable(3, d-3))
            else:
                internal = opti.variable(3, d-1)
            controls.append(ca.horzcat(endpoints[i], internal, endpoints[i+1]))
        for i in range(n-1):
            for order in (1, 2):
                opti.subject_to(basis.derivative(controls[i], durations[i], 1., order) ==
                                basis.derivative(controls[i+1], durations[i+1], 0., order))
    for i, gate in enumerate(gates):
        opti.subject_to(ca.dot(ca.DM(gate.normal), basis.derivative(controls[i], durations[i], 1., 1)) >= o["min_crossing_speed"])
    return opti, durations, offsets, controls, basis, representation


def _set_initial(opti, durations, offsets, controls, seed, gates, representation=None):
    opti.set_initial(durations, seed.durations)
    local_offsets = np.column_stack([gate.to_local(seed.control_points[i, :, -1])[1:] for i, gate in enumerate(gates)])
    opti.set_initial(offsets, local_offsets)
    if representation and representation["family"] == "bspline":
        opti.set_initial(representation["coefficients"], bspline_control_fit(seed.control_points, seed.durations, seed.degree))
        return
    if representation and representation["family"] == "minimum_snap":
        return
    for i in range(len(gates)):
        if i == 0 and seed.degree > 3:
            opti.set_initial(controls[i][:, 3:-1], seed.control_points[i, :, 3:-1])
        elif i > 0:
            opti.set_initial(controls[i][:, 1:-1], seed.control_points[i, :, 1:-1])


def _finite_initializer_iterate(opti, controls, durations, degree, config, fallback, seed_spec):
    """Keep useful progress on an unsuccessful auxiliary solve, never accept it."""
    if seed_spec is None:
        return fallback, "original seed retained"
    try:
        points = np.stack([opti.debug.value(p) for p in controls])
        times = np.asarray(opti.debug.value(durations)).reshape(-1)
        target = seed_spec["first_duration_s"]
        if (np.isfinite(points).all() and np.isfinite(times).all() and np.all(times > 0)
                and abs(times[0]-target) <= 1e-5):
            return Trajectory(degree, points, times, config["quadrotor"], config["environment"]["initial_yaw"]), "finite unconverged initializer iterate"
    except (RuntimeError, ValueError):
        pass
    return fallback, "structured interpolation retained"


def time_allocation_initial_guess(flag_traj, gates, config, seed_spec=None):
    """Common, separately timed IPOPT initialization; never the lap objective.

    Fixed total seed time prevents the minimum-jerk initializer making time
    infinite. Free gate offsets and allocation avoid the unstable cubic forward
    interpolation at chord-length durations. Only the primary solve determines
    an accepted minimum-time result.
    """
    started = time.perf_counter()
    o, q, e = config["optimization"], config["quadrotor"], config["environment"]
    seed = method_initial_guess(flag_traj, gates, config,
                         None if seed_spec is None else seed_spec["segment_durations_s"],
                         None if seed_spec is None else seed_spec["gate_offsets_m"])
    opti, durations, offsets, controls, basis, representation = _decision_geometry(flag_traj, gates, config)
    opti.subject_to(ca.sum1(durations) == seed.lap_time)
    opti.subject_to(durations >= o["initialization_min_duration"])
    if seed_spec is not None:
        # Seed-only equalities: removed completely in the primary lap-time NLP.
        opti.subject_to(durations[0] == seed_spec["first_duration_s"])
        opti.subject_to(offsets == ca.DM(np.asarray(seed_spec["gate_offsets_m"]).T))
    cost = 0
    nodes, weights = np.polynomial.legendre.leggauss(5)
    for i in range(len(gates)):
        for s, weight in zip((nodes+1)/2, weights/2):
            jerk = basis.derivative(controls[i], durations[i], float(s), 3)
            cost += float(weight)*durations[i]*ca.dot(jerk, jerk)
    opti.minimize(cost/1000.)
    _set_initial(opti, durations, offsets, controls, seed, gates, representation)
    settings = dict(o["ipopt"])
    settings.update(max_iter=o["initialization_max_iter"], max_cpu_time=o["initialization_max_cpu_time"],
                    hessian_approximation="exact")
    opti.solver("ipopt", {"expand": METHODS[flag_traj]["family"] != "minimum_snap", "print_time": False}, settings)
    construction_s = time.perf_counter()-started
    solve_start = time.perf_counter()
    try:
        solution = opti.solve()
        seed = Trajectory(basis.degree, np.stack([solution.value(p) for p in controls]),
                          solution.value(durations), q, e["initial_yaw"])
        status = opti.stats().get("return_status", "unknown")
        success = True
        seed_source = "converged initialization"
    except RuntimeError:
        status = opti.stats().get("return_status", "unknown")
        success = False
        seed, seed_source = _finite_initializer_iterate(opti, controls, durations, basis.degree, config, seed, seed_spec)
    solver_s = time.perf_counter()-solve_start
    scale = 1.
    if seed_spec is None and np.allclose(e["initial_velocity"], 0) and np.allclose(e["initial_acceleration"], 0):
        # Uniform dilation preserves zero initial v/a and exact C2 geometry.
        for _ in range(30):
            sample = seed.sample(max(seed.lap_time/1000., .01))
            speed_ok = o["velocity_limit"] is None or np.linalg.norm(sample["velocity"], axis=1).max() <= .8*o["velocity_limit"]
            if (speed_ok and sample["thrust"].max() <= .9*q["collective_thrust_max"] and
                    np.rad2deg(sample["tilt"].max()) <= .9*o["tilt_limit_deg"] and
                    np.all(np.abs(sample["omega"]).max(axis=0) <= .8*np.array(q["body_rate_max"]))):
                break
            seed.durations *= 1.2
            scale *= 1.2
    metadata = {"policy": "fixed-total-time minimum-jerk allocation with free gate offsets, then common dynamic time dilation",
                "status": status, "success": success, "construction_s": construction_s, "solver_s": solver_s,
                "iterations": int(opti.stats().get("iter_count", 0)), "duration_scale": scale,
                "total_s": time.perf_counter()-started, "lap_time_seed_s": seed.lap_time,
                "fallback": None if success else seed_source,
                "requested_seed": seed_spec,
                "preserved_first_duration_s": None if seed_spec is None else float(seed.durations[0]),
                "offsets_fixed_only_in_first_auxiliary_stage": seed_spec is not None,
                "uniform_dilation_disabled_to_preserve_seed": seed_spec is not None}
    return seed, metadata


def build_optimization_problem(flag_traj, gates, environment, config, nodes=None, warm_start=None):
    start = time.perf_counter()
    o, e, q = config["optimization"], config["environment"], config["quadrotor"]
    opti, durations, offsets, controls, basis, representation = _decision_geometry(flag_traj, gates, config)
    n, d = len(gates), basis.degree
    radius = q["collision_radius"]+o["safety_margin"]
    exit_duration = opti.variable()
    opti.subject_to(opti.bounded(o["min_duration"], exit_duration, o["post_finish_max_time"]))
    exit_s = 1+exit_duration/durations[-1]
    exit_position = basis.derivative(controls[-1], durations[-1], exit_s)
    exit_distance = radius+gates[-1].thickness/2+o["post_finish_extra_clearance"]
    opti.subject_to(ca.dot(ca.DM(gates[-1].normal), exit_position-ca.DM(gates[-1].c)) == exit_distance)
    if nodes is None:
        nodes = [np.linspace(0, 1, o["constraint_intervals"]+1) for _ in gates]
    states = [[] for _ in range(4)]
    kernel = _curve_kernel(d)
    for i in range(n):
        count = len(nodes[i])
        values = kernel.map(count)(ca.repmat(controls[i], 1, count),
                                   ca.repmat(durations[i], 1, count), ca.DM(np.asarray(nodes[i]).reshape(1, -1)))
        for order in range(4):
            states[order].append(values[order])
    post_count = o["post_finish_constraint_intervals"]
    post_s = 1+ca.DM(np.linspace(0, 1, post_count+1)[1:].reshape(1, -1))*exit_duration/durations[-1]
    post_values = kernel.map(post_count)(ca.repmat(controls[-1], 1, post_count),
                                          ca.repmat(durations[-1], 1, post_count), post_s)
    for order in range(4):
        states[order].append(post_values[order])
    opti.subject_to(ca.mtimes(ca.DM(gates[-1].normal.reshape(1, 3)), post_values[1]) >= o["min_crossing_speed"])
    position, velocity, acceleration, jerk = [ca.horzcat(*state) for state in states]
    if e.get("ground_plane_z") is not None:
        opti.subject_to(position[2, :] >= e["ground_plane_z"]+radius)
    flat = flatness_function(q, e["initial_yaw"]).map(position.shape[1])
    thrust, tilt_cos, omega, _ = flat(acceleration, jerk)
    opti.subject_to(opti.bounded((o["min_thrust"]/q["collective_thrust_max"])**2,
                                (thrust/q["collective_thrust_max"])**2, 1.))
    opti.subject_to(tilt_cos >= np.cos(np.deg2rad(o["tilt_limit_deg"])))
    limits = ca.repmat(ca.DM(q["body_rate_max"]), 1, position.shape[1])
    opti.subject_to(opti.bounded(-1., omega/limits, 1.))
    if o["velocity_limit"] is not None:
        opti.subject_to(ca.sum1(velocity*velocity)/o["velocity_limit"]**2 <= 1.)
    if environment.boxes:
        point = ca.SX.sym("point", 3)
        distances = ca.vertcat(*[smooth_box_signed_distance(point, box, o["collision_smoothing"])
                                for box in environment.boxes])
        collision_kernel = ca.Function("collision", [point], [distances])
        distance_matrix = collision_kernel.map(position.shape[1])(position)
        opti.subject_to(ca.vec(distance_matrix)/radius >= 1.)
    opti.minimize(obj_function(durations))
    seed = warm_start or method_initial_guess(flag_traj, gates, config)
    _set_initial(opti, durations, offsets, controls, seed, gates, representation)
    normal_speed = float(gates[-1].normal@seed.segment(n-1, 1, 1))
    opti.set_initial(exit_duration, np.clip(exit_distance/max(normal_speed, .2), .05, .8*o["post_finish_max_time"]))
    solver_options = dict(o["ipopt"])
    if o.get("solver_log_directory"):
        log_directory = Path(o["solver_log_directory"])
        log_directory.mkdir(parents=True, exist_ok=True)
        node_count = sum(len(x) for x in nodes)+post_count
        solver_options.update(output_file=str((log_directory/f"{flag_traj}_{node_count}_nodes.log").resolve()),
                              file_print_level=5)
    opti.solver("ipopt", {"expand": o.get("expand_symbolics", False), "print_time": False}, solver_options)
    return OptimizationProblem(opti, durations, offsets, controls, nodes, time.perf_counter()-start, exit_duration, representation)


def _constraint_statistics(problem, getter):
    g = np.asarray(getter(problem.opti.g)).reshape(-1)
    lower = np.asarray(ca.evalf(problem.opti.lbg)).reshape(-1)
    upper = np.asarray(ca.evalf(problem.opti.ubg)).reshape(-1)
    equal = np.isfinite(lower) & np.isfinite(upper) & (lower == upper)
    violation = np.maximum(np.maximum(lower-g, g-upper), 0)
    return {"variables": int(problem.opti.nx), "equality_constraints": int(sum(equal)),
            "inequality_constraints": int(sum(~equal)),
            "maximum_equality_residual": float(np.max(violation[equal], initial=0)),
            "maximum_inequality_violation": float(np.max(violation[~equal], initial=0))}


def feasibility_initial_guess(flag_traj, gates, environment, config, seed, seed_spec=None):
    """Fixed-time minimum-jerk restoration using the actual sampled constraints.

    Used identically for both degrees. Its objective generates a seed only; the
    following primary solve always replaces it by the pure lap-time objective.
    """
    import copy
    begin = time.perf_counter()
    settings = copy.deepcopy(config)
    o = settings["optimization"]
    o["ipopt"].update(max_cpu_time=o["feasibility_max_cpu_time"], max_iter=o["feasibility_max_iter"])
    if o.get("solver_log_directory"):
        o["solver_log_directory"] += "/feasibility_initialization"
    problem = build_optimization_problem(flag_traj, gates, environment, settings, warm_start=seed)
    problem.opti.subject_to(ca.sum1(problem.durations) == seed.lap_time)
    if seed_spec is not None:
        # Allow gate offsets to move, but retain the chosen duration branch until
        # the unrestricted minimum-time solve starts.
        problem.opti.subject_to(problem.durations[0] == seed_spec["first_duration_s"])
    basis = traj_curves(flag_traj)
    cost = 0
    nodes, weights = np.polynomial.legendre.leggauss(5)
    for i in range(len(gates)):
        for s, weight in zip((nodes+1)/2, weights/2):
            jerk = basis.derivative(problem.controls[i], problem.durations[i], float(s), 3)
            cost += float(weight)*problem.durations[i]*ca.dot(jerk, jerk)
    problem.opti.minimize(cost/1000.)
    construction_s = time.perf_counter()-begin
    started = time.perf_counter()
    try:
        solution = problem.opti.solve()
        seed = Trajectory(basis.degree, np.stack([solution.value(p) for p in problem.controls]),
                          solution.value(problem.durations), config["quadrotor"], config["environment"]["initial_yaw"])
        success = True
        seed_source = "converged feasibility initialization"
    except RuntimeError:
        success = False
        seed, seed_source = _finite_initializer_iterate(problem.opti, problem.controls, problem.durations,
                                                       basis.degree, config, seed, seed_spec)
    stats = problem.opti.stats()
    metadata = {"status": stats.get("return_status", "unknown"), "success": success,
                "iterations": int(stats.get("iter_count", 0)), "construction_s": construction_s,
                "solver_s": time.perf_counter()-started, "total_s": time.perf_counter()-begin,
                "policy": "Fixed-total-seed-time minimum-jerk restoration with all sampled primary constraints",
                "fallback": None if success else seed_source,
                "first_duration_fixed_only_during_initialization": seed_spec is not None}
    return seed, metadata


def refine_nodes(nodes, validation):
    """Reproduce the next normalized collocation grid from a saved validation."""
    refined = []
    for i, old in enumerate(nodes):
        candidates = [s for s in validation["refinement_nodes"][i] if s <= 1.]
        if not candidates and not any(validation["refinement_nodes"]):
            candidates = ((np.asarray(old[:-1])+old[1:])/2).tolist()
        refined.append(np.unique(np.r_[old, candidates]))
    return refined


def optimize_trajectory(flag_traj, gates, environment, config, warm_start=None,
                        initial_nodes=None, refinement_offset=0, initialization_seed=None):
    from validation import validate_trajectory
    begin = time.perf_counter()
    if config["optimization"].get("solver_log_directory"):
        Path(config["optimization"]["solver_log_directory"]).parent.mkdir(parents=True, exist_ok=True)
    timing = {"construction_s": 0., "solver_s": 0., "validation_s": 0., "refinement_s": 0.}
    history, nodes = [], initial_nodes
    max_refinements = config["optimization"]["max_refinements"]
    trajectory = warm_start
    initialization = None
    if trajectory is None and config["optimization"].get("time_allocation_initialization", True):
        trajectory, initialization = time_allocation_initial_guess(flag_traj, gates, config, initialization_seed)
        timing["construction_s"] += initialization["construction_s"]
        timing["solver_s"] += initialization["solver_s"]
        print(f"{flag_traj}: initialization {initialization['status']}, seed lap {trajectory.lap_time:.3f} s", flush=True)
        if config["optimization"].get("feasibility_initialization", True):
            trajectory, feasibility = feasibility_initial_guess(flag_traj, gates, environment, config, trajectory, initialization_seed)
            initialization["feasibility_stage"] = feasibility
            timing["construction_s"] += feasibility["construction_s"]
            timing["solver_s"] += feasibility["solver_s"]
            print(f"{flag_traj}: feasibility initialization {feasibility['status']}", flush=True)
        initialization["seed_polynomial"] = trajectory.to_dict()
        if config["optimization"].get("solver_log_directory"):
            from reporting import write_json
            write_json(Path(config["optimization"]["solver_log_directory"]).parent/"initialization.json", initialization)
    for refinement in range(refinement_offset, max_refinements+1):
        iteration_start = time.perf_counter()
        import copy
        iteration_config = copy.deepcopy(config)
        iteration_config["optimization"]["post_finish_constraint_intervals"] *= 2**refinement
        if refinement >= 4:
            iteration_config["optimization"]["ipopt"]["mu_init"] = config["optimization"]["late_refinement_mu_init"]
        problem = build_optimization_problem(flag_traj, gates, environment, iteration_config, nodes, trajectory)
        timing["construction_s"] += problem.construction_time
        started = time.perf_counter()
        error = None
        try:
            solution = problem.opti.solve()
            getter = solution.value
        except RuntimeError as exc:
            error = str(exc).splitlines()[-1]
            getter = problem.opti.debug.value
        timing["solver_s"] += time.perf_counter()-started
        stats = problem.opti.stats()
        durations = np.asarray(getter(problem.durations)).reshape(-1)
        controls = np.stack([np.asarray(getter(p)) for p in problem.controls])
        if not np.all(np.isfinite(controls)) or np.any(~np.isfinite(durations)) or np.any(durations <= 0):
            raise RuntimeError(f"{flag_traj}: IPOPT returned no evaluable trajectory: {stats.get('return_status')}")
        trajectory = Trajectory(traj_curves(flag_traj).degree, controls, durations,
                                config["quadrotor"], config["environment"]["initial_yaw"])
        constraint_stats = _constraint_statistics(problem, getter)
        if config["optimization"].get("solver_log_directory"):
            from reporting import write_json
            write_json(Path(config["optimization"]["solver_log_directory"]).parent/
                       f"{flag_traj}_candidate_{refinement}.json",
                       {**trajectory.to_dict(), "solver_status": stats.get("return_status"),
                        "constraint_statistics": constraint_stats, "validated": False})
        started = time.perf_counter()
        validation_config = config
        if error is not None and config["optimization"].get("failed_solver_diagnostic_max_samples"):
            validation_config = copy.deepcopy(config)
            validation_config["optimization"]["validation_max_samples"] = min(
                config["optimization"]["validation_max_samples"],
                config["optimization"]["failed_solver_diagnostic_max_samples"])
        validation = validate_trajectory(trajectory, gates, environment, validation_config)
        validation["diagnostic_only_after_solver_failure"] = error is not None
        timing["validation_s"] += time.perf_counter()-started
        accepted = bool(stats.get("success", False)) and validation["feasible"]
        history.append({"refinement": refinement, "status": stats.get("return_status", "unknown"),
                        "success": bool(stats.get("success", False)), "iterations": int(stats.get("iter_count", 0)),
                        "lap_time_s": trajectory.lap_time, "error": error,
                        "constraint_statistics": constraint_stats, "validation_feasible": validation["feasible"],
                        "post_finish_duration_s": float(getter(problem.exit_duration)),
                        "nodes_per_segment": [len(x) for x in problem.nodes]})
        if config["optimization"].get("solver_log_directory"):
            from reporting import write_json
            write_json(Path(config["optimization"]["solver_log_directory"]).parent/
                       f"{flag_traj}_refinement_{refinement}.json",
                       {"solver": history[-1], "validation": validation})
        if refinement:
            timing["refinement_s"] += time.perf_counter()-iteration_start
        print(f"{flag_traj}: refinement {refinement}, {stats.get('return_status')}, "
              f"lap {trajectory.lap_time:.4f} s, accepted={accepted}", flush=True)
        if not validation["feasible"]:
            print(f"{flag_traj}: validation violations {validation['violations']}", flush=True)
        if accepted or error is not None or refinement == max_refinements:
            break
        nodes = refine_nodes(problem.nodes, validation)
    timing["total_planning_s"] = time.perf_counter()-begin
    return {"method": flag_traj, "trajectory": trajectory, "validation": validation,
            "accepted": accepted, "solver_status": history[-1]["status"], "history": history,
            "initialization": initialization,
            "constraint_statistics": constraint_stats, "timing": timing,
            "constraint_nodes": [np.asarray(node).tolist() for node in problem.nodes],
            "refinement_iterations": refinement_offset+len(history)-1,
            "solver_iterations": sum(h["iterations"] for h in history)+(initialization["iterations"]+
                                  initialization.get("feasibility_stage", {}).get("iterations", 0) if initialization else 0)}
