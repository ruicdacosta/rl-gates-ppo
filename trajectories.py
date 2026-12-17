"""Degree-generic Bézier curves, physical-time derivatives and saved references."""
from dataclasses import dataclass
from math import comb, factorial
import numpy as np
import casadi as ca
from method_registry import METHODS


def bernstein(degree, s):
    return [(comb(degree, k)*(1-s)**(degree-k)*s**k) for k in range(degree+1)]


@dataclass(frozen=True)
class BezierBasis:
    degree: int

    def derivative(self, controls, duration, s, order=0):
        """Controls are columns (3,d+1); s may be a scalar or a NumPy array."""
        symbolic = isinstance(controls, (ca.MX, ca.SX, ca.DM))
        if order > self.degree:
            if symbolic:
                return ca.DM.zeros(3, 1)
            return np.zeros((3,) + np.shape(s))
        differences = controls
        for _ in range(order):
            differences = differences[:, 1:] - differences[:, :-1]
        scale = factorial(self.degree)/factorial(self.degree-order)/duration**order
        weights = bernstein(self.degree-order, s)
        if symbolic:
            return scale * ca.mtimes(differences, ca.vertcat(*weights))
        return scale * (differences @ np.asarray(weights))


def traj_curves(flag_traj, Gates=None, config=None):
    if flag_traj not in METHODS:
        raise ValueError(f"Unknown trajectory method: {flag_traj}")
    return BezierBasis(METHODS[flag_traj]["degree"])


def seed_data(gates, config, durations=None, crossing_offsets=None):
    """Shared waypoint/time data; does not select a trajectory representation."""
    n = len(gates)
    offsets = np.zeros((n, 2)) if crossing_offsets is None else np.asarray(crossing_offsets, dtype=float)
    if offsets.shape != (n, 2) or not np.isfinite(offsets).all():
        raise ValueError("Crossing-offset seed must have shape (number of gates, 2) and be finite")
    knots = np.vstack((config["environment"]["initial_position"],
                       [g.to_world([0., *offset]) for g, offset in zip(gates, offsets)]))
    if durations is None:
        durations = np.maximum(np.linalg.norm(np.diff(knots, axis=0), axis=1)/config["optimization"]["initial_speed"], .5)
    else:
        durations = np.asarray(durations, dtype=float).copy()
    if durations.shape != (n,) or not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError("Duration seed must contain one finite positive value per segment")
    return knots, durations


@dataclass
class Trajectory:
    degree: int
    control_points: np.ndarray  # (segments, 3, degree+1)
    durations: np.ndarray
    quadrotor: object = None
    yaw: float = 0.

    def __post_init__(self):
        self.control_points = np.asarray(self.control_points, dtype=float)
        self.durations = np.asarray(self.durations, dtype=float).reshape(-1)
        if self.control_points.shape != (len(self.durations), 3, self.degree+1):
            raise ValueError("Control-point shape is inconsistent with degree and durations")
        if np.any(self.durations <= 0):
            raise ValueError("Segment durations must be positive")

    @property
    def crossing_times(self):
        return np.cumsum(self.durations)

    @property
    def lap_time(self):
        return float(np.sum(self.durations))

    def segment(self, index, s, order=0):
        return BezierBasis(self.degree).derivative(self.control_points[index], self.durations[index], s, order)

    def evaluate(self, t):
        """Evaluate in physical time. Out-of-domain calls raise; no silent extrapolation."""
        scalar = np.ndim(t) == 0
        times = np.atleast_1d(t).astype(float)
        if np.any(times < -1e-10) or np.any(times > self.lap_time+1e-10):
            raise ValueError("Reference time is outside the trajectory interval")
        times = np.clip(times, 0, self.lap_time)
        indices = np.minimum(np.searchsorted(self.crossing_times, times, side="right"), len(self.durations)-1)
        starts = np.r_[0., self.crossing_times[:-1]]
        result = {"time": times, "segment_id": indices+1}
        for order, name in enumerate(("position", "velocity", "acceleration", "jerk", "snap")):
            values = np.empty((len(times), 3))
            for i in np.unique(indices):
                mask = indices == i
                s = (times[mask]-starts[i])/self.durations[i]
                values[mask] = self.segment(i, s, order).T
            result[name] = values
        if self.quadrotor is not None:
            from dynamics import reconstruct_numeric
            result.update(reconstruct_numeric(result["acceleration"], result["jerk"], self.quadrotor, self.yaw))
        return {key: value[0] for key, value in result.items()} if scalar else result

    def sample(self, dt):
        times = np.unique(np.r_[np.arange(0, self.lap_time, dt), 0., self.crossing_times])
        return self.evaluate(times)

    def to_dict(self):
        return {"degree": self.degree, "control_points": self.control_points.tolist(),
                "segment_durations": self.durations.tolist(), "yaw_rad": self.yaw}

    @classmethod
    def from_dict(cls, data, quadrotor=None):
        return cls(data["degree"], data["control_points"], data["segment_durations"], quadrotor, data.get("yaw_rad", 0.))


def elevate_degree(trajectory, target_degree):
    points = trajectory.control_points.copy()
    degree = trajectory.degree
    if target_degree < degree:
        raise ValueError("Degree elevation cannot reduce degree")
    while degree < target_degree:
        out = np.empty((len(points), 3, degree+2))
        out[:, :, 0], out[:, :, -1] = points[:, :, 0], points[:, :, -1]
        for k in range(1, degree+1):
            alpha = k/(degree+1)
            out[:, :, k] = alpha*points[:, :, k-1]+(1-alpha)*points[:, :, k]
        points, degree = out, degree+1
    return Trajectory(degree, points, trajectory.durations.copy(), trajectory.quadrotor, trajectory.yaw)
