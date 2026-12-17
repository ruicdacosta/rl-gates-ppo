"""Check actual spline spaces, conditional snap minimization, and solver integration."""
import copy
import numpy as np
import casadi as ca
import pytest
from configuration import load_config
from geometry import Gate, Environment, load_environment
from optimization import method_initial_guess, build_optimization_problem, optimize_trajectory
from splines import bspline_extraction, minimum_snap_controls, _hermite_matrix
from trajectories import BezierBasis


def test_corrected_course_order():
    c = load_config()
    gates = c["environment"]["gates"]
    assert [g["legacy_id"] for g in gates] == [7, 1, 2, 3, 4, 5, 6]
    assert [g["id"] for g in gates] == list(range(1, 8))
    assert c["environment"]["course_version"] == 2


@pytest.mark.parametrize("degree", [3, 5])
def test_bspline_extraction_and_continuity(degree):
    T = np.array([1.2, .9, 2.1, 1.5, .8, 1.8, 1.])
    extraction = bspline_extraction(T, degree)
    coefficients = np.random.default_rng(17).normal(size=(3, len(T)+degree))
    basis = BezierBasis(degree)
    for E in extraction:
        assert np.allclose(E.sum(axis=1), 1., atol=1e-12)
        assert E.min() > -1e-12
    for i in range(len(T)-1):
        for order in range(degree):
            assert np.allclose(basis.derivative(coefficients@extraction[i].T, T[i], 1., order),
                               basis.derivative(coefficients@extraction[i+1].T, T[i+1], 0., order), atol=1e-8)
    symbol = ca.MX.sym("T", len(T))
    value = ca.vertcat(*[ca.vec(E) for E in bspline_extraction(symbol, degree)])
    f = ca.Function("extraction_derivatives", [symbol], [value, ca.jacobian(value, symbol)])
    _, jacobian = f(T)
    step = 1e-5
    finite = np.column_stack([(np.array(f(T+step*np.eye(len(T))[i])[0]).ravel()-
                               np.array(f(T-step*np.eye(len(T))[i])[0]).ravel())/(2*step) for i in range(len(T))])
    assert np.allclose(jacobian, finite, atol=1e-8)


def test_cubic_bspline_and_c2_bezier_are_same_space():
    c = load_config(); e = load_environment(c)
    a = method_initial_guess("bezier3", e.gates, c)
    b = method_initial_guess("bspline3", e.gates, c)
    assert np.allclose(a.control_points, b.control_points, atol=1e-7)


def test_minimum_snap_interpolation_and_variational_optimality():
    T = np.array([1.2, .9, 2.1])
    q = np.array([[0., 1., .3, 2.], [0., .2, .7, 0.], [1., 1.3, 1., 1.5]])
    P = minimum_snap_controls(T, q, np.zeros(3), np.zeros(3))
    basis = BezierBasis(7)
    for i in range(len(T)):
        assert np.allclose(P[i][:, 0], q[:, i])
        assert np.allclose(P[i][:, -1], q[:, i+1])
        if i:
            for order in range(4):
                assert np.allclose(basis.derivative(P[i-1], T[i-1], 1., order),
                                   basis.derivative(P[i], T[i], 0., order), atol=1e-7)
    for order in (1, 2):
        assert np.allclose(basis.derivative(P[0], T[0], 0., order), 0., atol=1e-9)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    def cost(controls):
        return sum(w*T[i]/2*np.sum(basis.derivative(p, T[i], (s+1)/2, 4)**2)
                   for i, p in enumerate(controls) for s, w in zip(nodes, weights))
    # Independent perturbations of each free knot derivative span the admissible space.
    base = cost(P)
    for knot in range(4):
        for order in range(1 if knot else 3, 4):
            delta = [np.zeros_like(p) for p in P]
            for side, segment in ((0, knot), (1, knot-1)):
                if 0 <= segment < 3:
                    column = 2+2*(order-1)+side
                    delta[segment][0] = _hermite_matrix()[:, column]*T[segment]**order
            plus, minus = cost([p+d for p, d in zip(P, delta)]), cost([p-d for p, d in zip(P, delta)])
            assert plus >= base-1e-5 and minus >= base-1e-5
            assert abs(plus-minus) < 1e-5*max(base, 1.)
    symbol = ca.MX.sym("T", 3)
    value = ca.vertcat(*[ca.vec(p) for p in minimum_snap_controls(symbol, q, np.zeros(3), np.zeros(3))])
    f = ca.Function("snap_derivatives", [symbol], [value, ca.jacobian(value, symbol)])
    _, J = f(T)
    finite = np.column_stack([(np.array(f(T+1e-5*np.eye(3)[i])[0]).ravel()-np.array(f(T-1e-5*np.eye(3)[i])[0]).ravel())/2e-5 for i in range(3)])
    assert np.allclose(J, finite, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("method", ["bspline3", "bspline5", "minsnap7"])
def test_spline_ipopt_one_gate(method):
    c = copy.deepcopy(load_config())
    c["environment"]["initial_position"] = [0., 0., 1.]
    c["optimization"].update(max_refinements=2, validation_dt=.01, constraint_intervals=10)
    c["optimization"]["ipopt"]["max_iter"] = 300
    gate = Gate(1, np.array([1., 0., 1.]), np.eye(3), .5, .5, .05)
    floor = np.array([[[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.]],
                      [[-5., -5., 0.], [5., 5., 0.], [-5., 5., 0.]]])
    env = Environment([gate], [], floor, floor, {})
    result = optimize_trajectory(method, env.gates, env, c)
    assert result["accepted"], result["validation"]["violations"]
