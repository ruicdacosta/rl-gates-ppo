"""Drag-free flatness model; body FLU, world Z up, ZYX Euler attitude."""
import numpy as np
import casadi as ca


def flatness_function(quadrotor, yaw=0.):
    a, j = ca.SX.sym("a", 3), ca.SX.sym("j", 3)
    A = a + ca.DM([0, 0, quadrotor["gravity"]])
    norm = ca.sqrt(ca.dot(A, A) + 1e-24)
    b = A/norm
    db = (j-b*ca.dot(b, j))/norm
    cy, sy = np.cos(yaw), np.sin(yaw)
    x, y, z = cy*b[0]+sy*b[1], -sy*b[0]+cy*b[1], b[2]
    dx, dy, dz = cy*db[0]+sy*db[1], -sy*db[0]+cy*db[1], db[2]
    # Smooth denominator floors protect IPOPT iterates outside the upright set.
    cos_roll = ca.sqrt(x*x+z*z+1e-24)
    roll = ca.atan2(-y, cos_roll)
    pitch = ca.atan2(x, z)
    roll_dot = -dy/cos_roll
    pitch_dot = (z*dx-x*dz)/(x*x+z*z+1e-24)
    omega = ca.vertcat(roll_dot, pitch_dot*ca.cos(roll), -pitch_dot*ca.sin(roll))
    return ca.Function("flatness", [a, j], [quadrotor["mass"]*norm, b[2], omega,
                                           ca.vertcat(roll, pitch, yaw)],
                       ["acceleration", "jerk"], ["thrust", "tilt_cos", "omega", "rpy"])


def reconstruct_numeric(acceleration, jerk, quadrotor, yaw=0.):
    """Independent NumPy reconstruction, shared physical conventions with the NLP."""
    a, j = np.atleast_2d(acceleration), np.atleast_2d(jerk)
    A = a + [0, 0, quadrotor["gravity"]]
    norm = np.linalg.norm(A, axis=1)
    b = A/np.maximum(norm[:, None], 1e-12)
    db = (j-b*np.sum(b*j, axis=1)[:, None])/np.maximum(norm[:, None], 1e-12)
    cy, sy = np.cos(yaw), np.sin(yaw)
    x, y, z = cy*b[:, 0]+sy*b[:, 1], -sy*b[:, 0]+cy*b[:, 1], b[:, 2]
    dx, dy, dz = cy*db[:, 0]+sy*db[:, 1], -sy*db[:, 0]+cy*db[:, 1], db[:, 2]
    roll = np.arctan2(-y, np.hypot(x, z))
    pitch = np.arctan2(x, z)
    roll_dot = -dy/np.maximum(np.hypot(x, z), 1e-12)
    pitch_dot = (z*dx-x*dz)/np.maximum(x*x+z*z, 1e-24)
    omega = np.column_stack((roll_dot, pitch_dot*np.cos(roll), -pitch_dot*np.sin(roll)))
    return {"thrust": quadrotor["mass"]*norm, "omega": omega,
            "rpy": np.column_stack((roll, pitch, np.full(len(a), yaw))),
            "tilt": np.arccos(np.clip(b[:, 2], -1, 1)), "specific_thrust": norm}


def attitude_matrix(rpy):
    roll, pitch, yaw = np.asarray(rpy)
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])
