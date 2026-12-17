"""Focused mathematical and physical checks for the research baseline."""
import copy
import json
import numpy as np
import casadi as ca
import pytest
from configuration import load_config
from geometry import Gate, Box, Environment, rotation_yaw, load_environment, point_triangle_distance, box_clearance
from trajectories import BezierBasis, Trajectory, elevate_degree
from dynamics import reconstruct_numeric, flatness_function, attitude_matrix
from optimization import initial_guess, build_optimization_problem, smooth_box_signed_distance, optimize_trajectory, obj_function
from validation import gate_plane_intersections, validate_trajectory


@pytest.fixture
def config():
    return load_config()


@pytest.mark.parametrize("degree", [3, 5])
def test_endpoints_and_analytical_derivatives(degree):
    basis = BezierBasis(degree)
    controls = np.arange(3*(degree+1), dtype=float).reshape(3, degree+1)**2/100
    assert np.allclose(basis.derivative(controls, 2., 0), controls[:, 0])
    assert np.allclose(basis.derivative(controls, 2., 1), controls[:, -1])
    assert np.allclose(basis.derivative(controls, 2., 0, 1), degree*(controls[:, 1]-controls[:, 0])/2)
    # Interior central differences are only a test oracle, never used in the NLP.
    h, s = 1e-5, .37
    for order in range(1, degree+1):
        fd = (basis.derivative(controls, 2., s+h, order-1)-basis.derivative(controls, 2., s-h, order-1))/(4*h)
        assert np.allclose(fd, basis.derivative(controls, 2., s, order), atol=1e-7)
    assert np.allclose(basis.derivative(controls, 2., s, degree+1), 0)


@pytest.mark.parametrize("degree", [3, 5])
def test_duration_scaling_and_symbolic_agreement(degree):
    basis = BezierBasis(degree)
    rng = np.random.default_rng(4)
    controls = rng.normal(size=(3, degree+1))
    C, T, S = ca.MX.sym("C", 3, degree+1), ca.MX.sym("T"), ca.MX.sym("s")
    for order in range(5):
        f = ca.Function("evaluation", [C, T, S], [basis.derivative(C, T, S, order)])
        numeric = basis.derivative(controls, 2., .4, order)
        assert np.allclose(f(controls, 2., .4).full().ravel(), numeric)
        assert np.allclose(basis.derivative(controls, 4., .4, order), numeric/2**order)


def test_gate_frames_and_transforms(config):
    env = load_environment(config)
    for gate in env.gates:
        assert np.allclose(gate.R.T@gate.R, np.eye(3))
        assert np.isclose(np.linalg.det(gate.R), 1)
        local = np.array([0., .12, -.08])
        assert np.allclose(gate.to_local(gate.to_world(local)), local)
        assert np.isclose(gate.normal@(gate.to_world(local)-gate.c), 0)
    with pytest.raises(ValueError):
        Gate(1, np.zeros(3), -np.eye(3), .5, .5, .05)


def test_hover_and_independent_dynamics(config):
    q = config["quadrotor"]
    numeric = reconstruct_numeric(np.zeros((1, 3)), np.zeros((1, 3)), q)
    assert numeric["thrust"][0] == pytest.approx(q["mass"]*q["gravity"])
    assert np.allclose(numeric["rpy"], 0)
    assert np.allclose(numeric["omega"], 0)
    a, j = np.array([2., -1., .5]), np.array([.4, 1.3, -.2])
    for yaw in (0., .7):
        f, cos_tilt, rates, rpy = flatness_function(q, yaw)(a, j)
        numeric = reconstruct_numeric(a, j, q, yaw)
        assert np.allclose(rates.full().ravel(), numeric["omega"][0])
        assert np.allclose(rpy.full().ravel(), numeric["rpy"][0])
        R = attitude_matrix(numeric["rpy"][0])
        assert np.allclose(R[:, 2], (a+[0, 0, q["gravity"]])/np.linalg.norm(a+[0, 0, q["gravity"]]))
        assert numeric["rpy"][0, 2] == pytest.approx(yaw)
        # R^T Rdot, rather than Euler derivatives, is the body angular velocity.
        h = 1e-5
        left = reconstruct_numeric(a-h*j, j, q, yaw)["rpy"][0]
        right = reconstruct_numeric(a+h*j, j, q, yaw)["rpy"][0]
        hat = R.T@((attitude_matrix(right)-attitude_matrix(left))/(2*h))
        assert np.allclose([hat[2, 1], hat[0, 2], hat[1, 0]], numeric["omega"][0], atol=1e-8)


def test_collision_safe_passage_frame_and_missing_gate(config):
    env = load_environment(config)
    radius = config["quadrotor"]["collision_radius"]+config["optimization"]["safety_margin"]
    for gate in env.gates:
        # In particular, new G7 (formerly G6) must collide despite its omission from upstream STL.
        centre, bar = gate.c, gate.to_world([0, .275, 0])
        assert box_clearance([centre], env, radius)[0] > 0
        assert box_clearance([bar], env, radius)[0] < 0
        assert point_triangle_distance([centre], env.triangles)[0]-radius > 0
        assert point_triangle_distance([bar], env.triangles)[0]-radius < 0
    assert env.provenance["corrected_collision_triangles"] == 1668
    for gate in env.gates:
        # The two connected supports must remain separate despite interleaved OBJ vertices.
        below_opening = gate.to_world([0., 0., -.45])
        assert box_clearance([below_opening], env, radius)[0] > 0
    assert all(b.half[1] < .018 for b in env.boxes if "support" in b.name)


def test_triangle_distance_inside_and_outside_box():
    import trimesh
    mesh = trimesh.creation.box(extents=[2., 2., 2.])
    p = np.array([[0., 0., 0.], [2., 0., 0.], [1., 0., 0.], [2., 2., 0.]])
    distance = point_triangle_distance(p, mesh.triangles)
    assert np.allclose(distance, [-1., 1., 0., np.sqrt(2)])


def test_smooth_collision_distance_is_conservative():
    box = Box("test", np.zeros(3), rotation_yaw(.4), np.array([.2, .3, .4]))
    p = ca.MX.sym("p", 3)
    distance = smooth_box_signed_distance(p, box, 1e-5)
    f = ca.Function("distance", [p], [distance, ca.hessian(distance, p)[0], ca.gradient(distance, p)])
    special = np.vstack((np.zeros(3), [.01, .03, .08], box.corners(), box.R@box.half,
                         box.R@np.array([box.half[0], 0., 0.])))
    for point in np.vstack((np.random.default_rng(12).normal(size=(100, 3)), special)):
        value, hessian, gradient = f(point)
        assert float(value) <= box.distance(point)+1e-12
        assert np.isfinite(hessian.full()).all()
        assert np.isfinite(gradient.full()).all()
    assert np.linalg.norm(f([.01, .03, .08])[2].full()) > .5


def straight_trajectory(reverse=False):
    controls = np.array([[[0., 1/3, 2/3, 1.], [0., 0., 0., 0.], [1., 1., 1., 1.]]])
    if reverse:
        controls = controls[:, :, ::-1]
    return Trajectory(3, controls, np.array([2.]))


def test_gate_crossing_direction_and_times():
    gate = Gate(1, np.array([.5, 0., 1.]), np.eye(3), .5, .5, .05)
    event = gate_plane_intersections(straight_trajectory(), gate)[0]
    assert event["time"] == pytest.approx(1.)
    assert event["normal_speed"] > 0
    assert event["inside_opening"]
    wrong = gate_plane_intersections(straight_trajectory(True), gate)[0]
    assert wrong["normal_speed"] < 0


@pytest.mark.parametrize("degree", [3, 5])
def test_initial_conditions_and_continuity(config, degree):
    env = load_environment(config)
    trajectory = initial_guess(degree, env.gates, config)
    for order, key in enumerate(("initial_position", "initial_velocity", "initial_acceleration")):
        assert np.allclose(trajectory.segment(0, 0, order), config["environment"][key], atol=1e-8)
    for i in range(6):
        for order in range(3):
            assert np.allclose(trajectory.segment(i, 1, order), trajectory.segment(i+1, 0, order), atol=1e-7)
    assert np.allclose(trajectory.crossing_times, np.cumsum(trajectory.durations))
    assert trajectory.lap_time == pytest.approx(sum(trajectory.durations))
    # Deliberately break one shared derivative: validation must not trust IPOPT.
    changed = trajectory.control_points.copy()
    changed[2, 0, 1] += .1
    assert not np.allclose(BezierBasis(degree).derivative(changed[2], trajectory.durations[2], 0, 1), trajectory.segment(1, 1, 1))


def test_serialization_and_degree_elevation():
    original = straight_trajectory()
    elevated = elevate_degree(original, 5)
    times = np.linspace(0, 2., 50)
    for key in ("position", "velocity", "acceleration", "jerk"):
        assert np.allclose(original.evaluate(times)[key], elevated.evaluate(times)[key])
    restored = Trajectory.from_dict(json.loads(json.dumps(elevated.to_dict())))
    assert np.allclose(restored.evaluate(times)["position"], original.evaluate(times)["position"])
    with pytest.raises(ValueError):
        original.evaluate(2.1)


def test_nlp_sizes_and_pure_time_objective(config):
    env = load_environment(config)
    for method, expected in (("bezier3", 58), ("bezier5", 100)):
        problem = build_optimization_problem(method, env.gates, env, config)
        assert problem.opti.nx == expected
        assert float(obj_function(ca.DM([1, 2, 3]))) == 6
        bounds = np.array(ca.evalf(problem.opti.lbg)) == np.array(ca.evalf(problem.opti.ubg))
        assert np.sum(bounds) == 37


def test_ipopt_one_gate_and_wrong_direction_rejected(config):
    config = copy.deepcopy(config)
    config["environment"]["initial_position"] = [0., 0., 1.]
    config["optimization"].update(max_refinements=2, validation_dt=.01, constraint_intervals=10)
    config["optimization"]["ipopt"]["max_iter"] = 300
    gate = Gate(1, np.array([1., 0., 1.]), np.eye(3), .5, .5, .05)
    floor = np.array([[[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.]],
                      [[-5., -5., 0.], [5., 5., 0.], [-5., 5., 0.]]])
    env = Environment([gate], [], floor, floor, {})
    # Empty obstacle boxes are valid for this isolated solver check.
    result = optimize_trajectory("bezier3", env.gates, env, config)
    assert result["accepted"], result["validation"]["violations"]
    wrong_gate = Gate(1, gate.c.copy(), rotation_yaw(np.pi), .5, .5, .05)
    report = validate_trajectory(result["trajectory"], [wrong_gate], env, config)
    assert not report["feasible"]
    assert not report["gate_crossings"][0]["passed"]
