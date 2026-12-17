"""CasADi-compatible B-splines and conditional minimum-snap interpolation.

All methods export exact per-span Bernstein polynomials, so numerical validation,
serialization and future real-time evaluation use the same independent evaluator.
No SciPy optimizer or numerical differentiation is used.
"""
from functools import lru_cache
import numpy as np
import casadi as ca
from trajectories import BezierBasis, Trajectory, bernstein, seed_data


def bspline_knots(durations, degree):
    times = np.cumsum(durations)
    return np.r_[np.zeros(degree+1), times[:-1], np.full(degree+1, times[-1])]


@lru_cache(maxsize=None)
def _extraction_kernel(n, degree):
    T = ca.SX.sym("durations", n)
    times = ca.cumsum(T)
    U = [0.]*(degree+1)+[times[i] for i in range(n-1)]+[times[-1]]*(degree+1)
    samples = np.linspace(0, 1, degree+1)
    inverse = np.linalg.inv(np.asarray([bernstein(degree, s) for s in samples]))
    extraction = []
    for i in range(n):
        span = degree+i
        rows = []
        for s in samples:
            x = (0. if i == 0 else times[i-1])+float(s)*T[i]
            N = [ca.SX(1.)]
            left, right = [None]*(degree+1), [None]*(degree+1)
            for j in range(1, degree+1):
                left[j], right[j] = x-U[span+1-j], U[span+j]-x
                saved = ca.SX(0.)
                for r in range(j):
                    value = N[r]/(right[r+1]+left[j-r])
                    N[r] = saved+right[r+1]*value
                    saved = left[j-r]*value
                N.append(saved)
            row = [ca.SX(0.)]*(n+degree)
            for j in range(degree+1):
                row[i+j] = N[j]
            rows.append(ca.horzcat(*row))
        extraction.append(ca.DM(inverse)@ca.vertcat(*rows))
    return ca.Function(f"bspline_extraction_{n}_{degree}", [T], extraction)


def bspline_extraction(durations, degree):
    symbolic = isinstance(durations, (ca.MX, ca.SX, ca.DM))
    n = int(durations.numel()) if symbolic else len(durations)
    values = _extraction_kernel(n, degree)(durations)
    values = [values] if n == 1 else list(values)
    return values if symbolic else [np.asarray(value) for value in values]


def bspline_control_fit(control_points, durations, degree):
    extraction = bspline_extraction(durations, degree)
    target = np.vstack([P.T for P in control_points])
    return np.linalg.lstsq(np.vstack(extraction), target, rcond=None)[0].T


def bspline_initial_guess(degree, gates, config, durations=None, crossing_offsets=None):
    knots, durations = seed_data(gates, config, durations, crossing_offsets)
    extraction = bspline_extraction(durations, degree)
    basis = BezierBasis(degree)
    rows = [extraction[0][0]]+[E[-1] for E in extraction]
    rows += [basis.derivative(extraction[0].T, durations[0], 0., order) for order in (1, 2)]
    target = np.vstack((knots, config["environment"]["initial_velocity"], config["environment"]["initial_acceleration"]))
    A = np.asarray(rows)
    coefficients = np.linalg.lstsq(A, target, rcond=None)[0]
    _, singular, vh = np.linalg.svd(A, full_matrices=True)
    rank = np.sum(singular > singular[0]*1e-12)
    null = vh[rank:].T
    if null.shape[1]:
        nodes, weights = np.polynomial.legendre.leggauss(5)
        cost = np.vstack([np.sqrt(float(w)*durations[i]/2)*basis.derivative(E.T, durations[i], (s+1)/2, 3)
                          for i, E in enumerate(extraction) for s, w in zip(nodes, weights)])
        coefficients += null@np.linalg.lstsq(cost@null, -cost@coefficients, rcond=None)[0]
    controls = np.stack([coefficients.T@E.T for E in extraction])
    return Trajectory(degree, controls, durations, config["quadrotor"], config["environment"]["initial_yaw"])


def _hermite_matrix():
    y = np.eye(8)
    p0, p7 = y[0], y[1]
    p1, p6 = p0+y[2]/7, p7-y[3]/7
    p2, p5 = 2*p1-p0+y[4]/42, 2*p6-p7+y[5]/42
    p3 = 3*p2-3*p1+p0+y[6]/210
    p4 = p7-3*p6+3*p5-y[7]/210
    return np.vstack((p0, p1, p2, p3, p4, p5, p6, p7))


@lru_cache(maxsize=None)
def _minimum_snap_kernel(n):
    """Eliminate shared knot derivatives using a small SPD linear system.

    At fixed positions/times this is the exact unconstrained minimum integrated
    squared snap interpolant, with prescribed initial velocity/acceleration and
    free terminal derivatives. The outer NLP minimizes lap time only.
    """
    T = ca.MX.sym("durations", n)
    positions = ca.MX.sym("positions", 3, n+1)
    v0, a0 = ca.MX.sym("initial_velocity", 3), ca.MX.sym("initial_acceleration", 3)
    H = ca.DM(_hermite_matrix())
    D = np.diff(np.eye(8), n=4, axis=0)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    gram = sum(float(w)/2*np.outer(bernstein(3, (s+1)/2), bernstein(3, (s+1)/2))
               for s, w in zip(nodes, weights))
    energy = H.T@ca.DM(D.T@gram@D)@H
    count = 3*n+1  # initial jerk, plus velocity/acceleration/jerk at later knots
    Q, rhs = ca.MX.zeros(count, count), ca.MX.zeros(count, 3)
    characteristic_time = ca.sum1(T)/n
    fixed_parts, derivative_maps = [], []
    for i in range(n):
        fixed, mapping = ca.MX.zeros(8, 3), ca.MX.zeros(8, count)
        fixed[0, :], fixed[1, :] = positions[:, i].T, positions[:, i+1].T
        for side, knot in enumerate((i, i+1)):
            for order in (1, 2, 3):
                row = 2+2*(order-1)+side
                if knot == 0 and order < 3:
                    fixed[row, :] = T[i]**order*(v0 if order == 1 else a0).T
                else:
                    column = 0 if knot == 0 else 1+3*(knot-1)+order-1
                    mapping[row, column] = (T[i]/characteristic_time)**order
        weighted_energy = energy/T[i]**7
        Q += mapping.T@weighted_energy@mapping
        rhs -= mapping.T@weighted_energy@fixed
        fixed_parts.append(fixed); derivative_maps.append(mapping)
    derivatives = ca.solve(Q, rhs, "csparse")
    controls = [(H@(fixed+mapping@derivatives)).T for fixed, mapping in zip(fixed_parts, derivative_maps)]
    return ca.Function(f"minimum_snap_{n}", [T, positions, v0, a0], controls)


def minimum_snap_controls(durations, positions, initial_velocity, initial_acceleration):
    symbolic = isinstance(durations, (ca.MX, ca.SX, ca.DM))
    n = int(durations.numel()) if symbolic else len(durations)
    values = _minimum_snap_kernel(n)(durations, positions, initial_velocity, initial_acceleration)
    values = [values] if n == 1 else list(values)
    return values if symbolic else [np.asarray(value) for value in values]


def minimum_snap_initial_guess(gates, config, durations=None, crossing_offsets=None):
    knots, durations = seed_data(gates, config, durations, crossing_offsets)
    controls = minimum_snap_controls(durations, knots.T, config["environment"]["initial_velocity"],
                                     config["environment"]["initial_acceleration"])
    return Trajectory(7, np.stack(controls), durations, config["quadrotor"], config["environment"]["initial_yaw"])
