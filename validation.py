"""Independent NumPy and triangle-mesh validation, including polynomial crossings."""
from math import comb
import time
import numpy as np
from dynamics import reconstruct_numeric
from geometry import box_clearance, point_triangle_distance


def _bernstein_scalar_to_power(coefficients):
    degree = len(coefficients)-1
    power = np.zeros(degree+1)
    for k in range(degree+1):
        for j in range(degree-k+1):
            power[k+j] += coefficients[k]*comb(degree, k)*comb(degree-k, j)*(-1)**j
    return power


def gate_plane_intersections(trajectory, gate, position_tolerance=1e-7):
    """All isolated gate-plane roots; coplanar segments are explicitly flagged."""
    events = []
    starts = np.r_[0., trajectory.crossing_times[:-1]]
    for i, controls in enumerate(trajectory.control_points):
        local_coefficients = gate.normal@(controls-gate.c[:, None])
        power = _bernstein_scalar_to_power(local_coefficients)
        if np.max(np.abs(power)) < position_tolerance:
            events.append({"segment": i+1, "coplanar": True, "time": float(starts[i])})
            continue
        roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polytrim(power, tol=1e-12))
        # Explicit endpoint checks cover roots perturbed just outside [0,1].
        candidates = [float(z.real) for z in roots if abs(z.imag) < 1e-7 and -1e-7 <= z.real <= 1+1e-7]
        if abs(local_coefficients[0]) < position_tolerance:
            candidates.append(0.)
        if abs(local_coefficients[-1]) < position_tolerance:
            candidates.append(1.)
        for s in sorted(candidates):
            s = float(np.clip(s, 0, 1))
            t = float(starts[i]+s*trajectory.durations[i])
            if any(abs(ev["time"]-t) < 1e-6 for ev in events):
                continue
            p, velocity = trajectory.segment(i, s), trajectory.segment(i, s, 1)
            local = gate.to_local(p)
            events.append({"segment": i+1, "coplanar": False, "time": t,
                           "local": local.tolist(), "normal_speed": float(gate.normal@velocity),
                           "inside_opening": bool(abs(local[1]) <= gate.w/2 and abs(local[2]) <= gate.h/2)})
    return sorted(events, key=lambda event: event["time"])


def _constraint_arrays(reference, environment, config, use_mesh=True):
    o, q = config["optimization"], config["quadrotor"]
    radius = q["collision_radius"]+o["safety_margin"]
    tol = o["validation_tolerances"]
    arrays = {"thrust_upper_N": reference["thrust"]-q["collective_thrust_max"],
              "thrust_lower_N": o["min_thrust"]-reference["thrust"],
              "tilt_rad": reference["tilt"]-np.deg2rad(o["tilt_limit_deg"])}
    tolerances = {"thrust_upper_N": tol["thrust"], "thrust_lower_N": tol["thrust"], "tilt_rad": tol["tilt_rad"]}
    if config["environment"].get("ground_plane_z") is not None:
        arrays["ground_plane_m"] = config["environment"]["ground_plane_z"]+radius-reference["position"][:, 2]
        tolerances["ground_plane_m"] = tol["collision"]
    for axis in range(3):
        arrays[f"omega_{axis}_rad_s"] = np.abs(reference["omega"][:, axis])-q["body_rate_max"][axis]
        tolerances[f"omega_{axis}_rad_s"] = tol["body_rate"]
    if o["velocity_limit"] is not None:
        arrays["velocity_m_s"] = np.linalg.norm(reference["velocity"], axis=1)-o["velocity_limit"]
        tolerances["velocity_m_s"] = tol["velocity"]
    box = box_clearance(reference["position"], environment, radius)
    arrays["box_collision_m"] = -box
    tolerances["box_collision_m"] = tol["collision"]
    mesh = None
    if use_mesh:
        mesh = point_triangle_distance(reference["position"], environment.triangles)-radius
        arrays["mesh_collision_m"] = -mesh
        tolerances["mesh_collision_m"] = tol["collision"]
    return arrays, tolerances, box, mesh


def post_finish_validation(trajectory, gates, environment, config):
    o = config["optimization"]
    radius = config["quadrotor"]["collision_radius"]+o["safety_margin"]
    gate = gates[-1]
    needed = radius+gate.thickness/2+o["post_finish_extra_clearance"]
    dt = o["validation_dt"]
    plane_coefficients = gate.normal@(trajectory.control_points[-1]-gate.c[:, None])-needed
    power = _bernstein_scalar_to_power(plane_coefficients)
    roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polytrim(power, tol=1e-12))
    exits = sorted([(root.real-1)*trajectory.durations[-1] for root in roots
                    if abs(root.imag) < 1e-7 and root.real > 1 and
                    (root.real-1)*trajectory.durations[-1] <= o["post_finish_max_time"]+1e-7])
    if not exits:
        return {"feasible": False, "reason": "Terminal polynomial does not clear the final gate within the validation horizon",
                "duration_s": float(o["post_finish_max_time"])}
    exit_time = float(exits[0])
    # Stop at the exact clearance root. Rounding up to a time-grid point would
    # incorrectly constrain motion after the required continuation has ended.
    times = np.unique(np.r_[np.arange(0, exit_time, dt), exit_time])
    s = 1+times/trajectory.durations[-1]
    end = len(times)
    reference = {name: trajectory.segment(len(gates)-1, s[:end], order).T
                 for order, name in enumerate(("position", "velocity", "acceleration", "jerk"))}
    reference.update(reconstruct_numeric(reference["acceleration"], reference["jerk"], config["quadrotor"], trajectory.yaw))
    arrays, tolerances, box, mesh = _constraint_arrays(reference, environment, config)
    violations = {name: float(np.max(value)) for name, value in arrays.items() if np.max(value) > tolerances[name]}
    residuals = {name: max(0., float(np.max(value))) for name, value in arrays.items()}
    # Continue in the required direction throughout the slab, rather than loop away.
    normal_speed = reference["velocity"]@gate.normal
    if np.min(normal_speed) < o["min_crossing_speed"]-o["validation_tolerances"]["velocity"]:
        violations["normal_speed_m_s"] = float(o["min_crossing_speed"]-np.min(normal_speed))
    constraint_nodes = []
    if violations:
        # The optimizer can constrain the same terminal polynomial beyond s=1.
        # Its continuation duration is excluded from the objective and saved lap.
        constraint_nodes = s[:end][np.linspace(0, end-1, min(16, end)).astype(int)].tolist()
    return {"feasible": not violations, "duration_s": float(times[end-1]), "violations": violations,
            "residuals_by_unit": residuals,
            "constraint_nodes": constraint_nodes,
            "minimum_mesh_clearance_m": float(np.min(mesh)), "minimum_box_clearance_m": float(np.min(box)),
            "included_in_lap_time": False, "policy": "Last polynomial continued only for terminal feasibility validation"}


def validate_trajectory(trajectory, gates, environment, config):
    begin = time.perf_counter()
    o, e = config["optimization"], config["environment"]
    tol = o["validation_tolerances"]
    budget = o.get("validation_max_samples", 50000)
    budget_exceeded = trajectory.lap_time/o["validation_dt"] > budget
    actual_dt = max(o["validation_dt"], trajectory.lap_time/(budget-1)) if budget_exceeded else o["validation_dt"]
    reference = trajectory.sample(actual_dt)
    # Add both sides of every knot explicitly, including jerk/body-rate limits.
    side_data = {name: [] for name in ("position", "velocity", "acceleration", "jerk")}
    side_times, side_segments = [], []
    for i in range(len(gates)):
        for s in (0., 1.):
            for order, name in enumerate(side_data):
                side_data[name].append(trajectory.segment(i, s, order))
            side_times.append(float((0 if i == 0 else trajectory.crossing_times[i-1])+s*trajectory.durations[i]))
            side_segments.append(i+1)
    sides = {name: np.asarray(values) for name, values in side_data.items()}
    sides.update(reconstruct_numeric(sides["acceleration"], sides["jerk"], config["quadrotor"], trajectory.yaw))
    for name in sides:
        reference[name] = np.concatenate((reference[name], sides[name]))
    reference["time"] = np.r_[reference["time"], side_times]
    reference["segment_id"] = np.r_[reference["segment_id"], side_segments]
    arrays, tolerances, box, mesh = _constraint_arrays(reference, environment, config)
    residuals = {name: max(0., float(np.max(value))) for name, value in arrays.items()}
    violations = {name: residual for name, residual in residuals.items() if residual > tolerances[name]}
    if budget_exceeded:
        violations["validation_sample_budget_exceeded"] = 1.
    for name in ("position", "velocity", "acceleration", "jerk", "thrust", "omega", "tilt"):
        if not np.isfinite(reference[name]).all():
            violations[f"nonfinite_{name}"] = 1.
    residuals["minimum_duration_s"] = max(0., float(o["min_duration"]-trajectory.durations.min()))
    if residuals["minimum_duration_s"] > tol["time"]:
        violations["minimum_duration_s"] = residuals["minimum_duration_s"]
    initial = trajectory.evaluate(0.)
    for name in ("position", "velocity", "acceleration"):
        value = float(np.max(np.abs(initial[name]-e[f"initial_{name}"])))
        residuals[f"initial_{name}"] = value
        if value > tol[name]:
            violations[f"initial_{name}"] = value
    continuity, jerk_jumps, rate_jumps = [], [], []
    for i in range(len(gates)-1):
        errors = [float(np.max(np.abs(trajectory.segment(i, 1, k)-trajectory.segment(i+1, 0, k)))) for k in range(3)]
        continuity.append(errors)
        jerk_jumps.append(float(np.linalg.norm(trajectory.segment(i, 1, 3)-trajectory.segment(i+1, 0, 3))))
        left = reconstruct_numeric(trajectory.segment(i, 1, 2), trajectory.segment(i, 1, 3), config["quadrotor"], trajectory.yaw)
        right = reconstruct_numeric(trajectory.segment(i+1, 0, 2), trajectory.segment(i+1, 0, 3), config["quadrotor"], trajectory.yaw)
        rate_jumps.append(float(np.linalg.norm(left["omega"]-right["omega"])))
    for k, name in enumerate(("position", "velocity", "acceleration")):
        residual = max([x[k] for x in continuity], default=0.)
        residuals[f"continuity_{name}"] = residual
        if residual > tol[name]:
            violations[f"continuity_{name}"] = residual
    gate_reports = []
    radius = config["quadrotor"]["collision_radius"]+o["safety_margin"]
    for i, gate in enumerate(gates):
        expected = trajectory.crossing_times[i]
        p = trajectory.segment(i, 1.)
        local = gate.to_local(p)
        events = gate_plane_intersections(trajectory, gate, tol["position"])
        directed = [event for event in events if not event["coplanar"] and event["inside_opening"] and
                    event["normal_speed"] >= o["min_crossing_speed"]-tol["velocity"]]
        correct_time = [event for event in directed if abs(event["time"]-expected) <= tol["time"]]
        earlier = [event for event in events if not event["coplanar"] and event["inside_opening"] and event["time"] < expected-tol["time"]]
        admissible = abs(local[0]) <= tol["position"] and abs(local[1]) <= gate.w/2-radius+tol["position"] and abs(local[2]) <= gate.h/2-radius+tol["position"]
        # A positive simple polynomial root establishes a negative-to-positive local crossing.
        success = bool(correct_time and admissible and not earlier and not any(x["coplanar"] for x in events))
        residuals[f"gate_{gate.id}_plane_m"] = float(abs(local[0]))
        residuals[f"gate_{gate.id}_opening_m"] = max(0., float(abs(local[1])-gate.w/2+radius),
                                                      float(abs(local[2])-gate.h/2+radius))
        residuals[f"gate_{gate.id}_direction_m_s"] = max(0., float(o["min_crossing_speed"]-gate.normal@trajectory.segment(i, 1, 1)))
        gate_reports.append({"gate": gate.id, "time_s": float(expected), "position": p.tolist(),
                             "u_m": float(local[1]), "v_m": float(local[2]), "plane_residual_m": float(abs(local[0])),
                             "normal_speed_m_s": float(gate.normal@trajectory.segment(i, 1, 1)),
                             "passed": success, "events": events, "unintended_earlier_crossings": earlier})
        if not success:
            violations[f"gate_{gate.id}"] = 1.
    continuation = post_finish_validation(trajectory, gates, environment, config)
    residuals.update({f"post_finish_{name}": value for name, value in continuation.get("residuals_by_unit", {}).items()})
    if not continuation["feasible"]:
        violations["post_finish"] = 1.
    speed = np.linalg.norm(reference["velocity"], axis=1)
    acceleration = np.linalg.norm(reference["acceleration"], axis=1)
    jerk = np.linalg.norm(reference["jerk"], axis=1)
    ordered = np.argsort(reference["time"])
    length = float(np.trapz(speed[ordered], reference["time"][ordered]))
    refinement_nodes = [[] for _ in gates]
    bad = np.zeros(len(speed), dtype=bool)
    magnitude = np.zeros(len(speed))
    for name, values in arrays.items():
        bad |= values > tolerances[name]
        magnitude = np.maximum(magnitude, values/tolerances[name])
    starts = np.r_[0., trajectory.crossing_times[:-1]]
    for i in range(len(gates)):
        indices = np.flatnonzero(bad & (reference["segment_id"] == i+1))
        if len(indices):
            # Spread refinement over the entire violating interval, including its worst point.
            indices = indices[np.argsort(reference["time"][indices])]
            count = o["max_added_nodes_per_segment"]
            selected = indices[np.linspace(0, len(indices)-1, min(count, len(indices))).astype(int)]
            selected = np.r_[selected, indices[np.argmax(magnitude[indices])]]
            refinement_nodes[i] = np.unique(np.clip((reference["time"][selected]-starts[i])/trajectory.durations[i], 0, 1)).tolist()
    if not continuation["feasible"]:
        refinement_nodes[-1] = np.unique(np.r_[refinement_nodes[-1], continuation.get("constraint_nodes", [])]).tolist()
    metrics = {"lap_time_s": trajectory.lap_time, "trajectory_length_m": length,
               "maximum_velocity_m_s": float(speed.max()), "maximum_acceleration_m_s2": float(acceleration.max()),
               "maximum_jerk_m_s3": float(jerk.max()), "maximum_jerk_discontinuity_m_s3": max(jerk_jumps, default=0.),
               "maximum_thrust_N": float(reference["thrust"].max()), "minimum_thrust_N": float(reference["thrust"].min()),
               "maximum_tilt_deg": float(np.rad2deg(reference["tilt"].max())),
               "maximum_body_rate_discontinuity_rad_s": max(rate_jumps, default=0.),
               "minimum_obstacle_clearance_m": float(mesh.min()), "minimum_box_clearance_m": float(box.min()),
               "gates_successfully_traversed": sum(x["passed"] for x in gate_reports),
               "maximum_constraint_violation": max(residuals.values(), default=0.)}
    for axis, label in enumerate(("roll", "pitch", "yaw")):
        metrics[f"maximum_body_{label}_rate_rad_s"] = float(np.abs(reference["omega"][:, axis]).max())
    return {"feasible": not violations, "violations": violations, "residuals_by_unit": residuals,
            "metrics": metrics, "gate_crossings": gate_reports, "continuity_residuals": continuity,
            "jerk_jumps": jerk_jumps, "body_rate_jumps": rate_jumps, "post_finish": continuation,
            "refinement_nodes": refinement_nodes, "validation_s": time.perf_counter()-begin,
            "requested_validation_dt_s": o["validation_dt"], "actual_validation_dt_s": actual_dt,
            "validation_sample_budget_exceeded": budget_exceeded,
            "guarantee": "Numerical validation at configured dt with both knot sides; not a continuous-time certificate",
            "actuator_feasibility": "Not established: no torque allocation or motor dynamics; body rates may jump"}
