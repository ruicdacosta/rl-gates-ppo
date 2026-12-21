"""Nominal minimum-time shooting and independent replay in the racing environment."""
import argparse
import json
from pathlib import Path

import casadi as ca
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from motor_ppo.environment import MotorEnvironment, load_settings
from motor_ppo.ppo import initialize


class PhysicalReplay(MotorEnvironment):
    def command(self, thrust):
        return thrust


def nominal():
    settings, config = load_settings("config/ppo_after_imitation.yaml")
    settings.update(reset_velocity_std=0., reset_attitude_std_rad=0.,
                    race_random_start_probability=0., terminate_on_missed_gate=False)
    return MotorEnvironment(dict(settings, observe_rpm=True, actor_width=128, protect_motor_transient=True), config), PhysicalReplay(settings, config)


def rollout(env, commands=None, *, checkpoint="artifacts/rpm_imitation.msgpack"):
    key = jax.random.PRNGKey(2026)
    state = env.reset(key, 1)
    if commands is None:
        train = initialize(env.settings, key)
        raw = serialization.msgpack_restore(Path(checkpoint).read_bytes())
        params = serialization.from_state_dict(train.params, raw["train"]["params"])
        act = jax.jit(lambda obs: train.apply_fn({"params": params}, obs)[0])
    else:
        if (not np.isfinite(commands).all() or commands.min() < 0 or
                commands.max() > env.fmax+1e-7 or
                commands.sum(axis=1).max() > env.q["collective_thrust_max"]+1e-7):
            raise ValueError("Invalid motor commands")
    states, inputs = [np.asarray(state.physical[0])], []
    events = np.full(len(env.centres), -1.)
    clearance = np.inf
    for k in range(env.horizon if commands is None else len(commands)):
        action = act(env.observe(state)) if commands is None else jnp.asarray(commands[k:k+1], dtype=jnp.float32)
        state, info = env.advance(state, action)
        info = jax.device_get(info)
        states.append(np.asarray(state.physical[0]))
        inputs.append(info["command"][0])
        events = np.maximum(events, info["gate_crossing_times"][0])
        clearance = min(clearance, float(info["clearance"][0]))
        if info["done"][0]:
            break
    report = dict(success=bool(info["success"][0]), gate_s=events.tolist(),
                  clearance_m=clearance, flags=int(info["failure_flags"][0]), ticks=len(inputs))
    print(report, flush=True)
    return report, np.array(states), np.array(inputs)


RPM_SCALE = 20000.


def transition(env):
    """Scaled RPM states, normalized motor speed demands, fixed command hold."""
    q = env.q
    x = ca.SX.sym("state", 17)
    a = ca.SX.sym("demand", 4)
    inertia = ca.DM(q["inertia_diagonal"])
    lever = ca.DM([q["rotor_xy_offset"]]*2+[q["moment_coefficient"]])
    k = env.kf*(RPM_SCALE*2*np.pi/60)**2
    limit = q["maximum_rotor_speed"]*60/(2*np.pi*RPM_SCALE)

    def rhs(s):
        quat, w, rpm = s[6:10], s[10:13], s[13:]
        i, j, z, t = ca.vertsplit(quat/ca.norm_2(quat))
        axis = ca.vertcat(2*(i*z+j*t), 2*(j*z-i*t), 1-2*(i*i+j*j))
        forces = k*rpm**2
        dv = axis*ca.sum1(forces)/q["mass"]-ca.vertcat(0, 0, q["gravity"])
        dq = .5*ca.vertcat(quat[3]*w+ca.cross(quat[:3], w), -ca.dot(quat[:3], w))
        torque = lever*(ca.DM(np.asarray(env.mixing))@forces)
        dw = (torque-ca.cross(w, inertia*w))/inertia
        delta = a*np.sqrt(env.fmax/k)-rpm
        dr = delta/ca.if_else(delta > 0, q["motor_time_constant_up"], q["motor_time_constant_down"])
        return ca.vertcat(s[3:6], dv, dq, dw, dr)

    h = env.h
    b = rhs(x)
    c = rhs(x+h*b/2)
    d = rhs(x+h*c/2)
    y = x+h*(b+2*c+2*d+rhs(x+h*d))/6
    y = ca.vertcat(y[:6], y[6:10]/ca.norm_2(y[6:10]), y[10:13],
                   ca.fmin(limit, ca.fmax(0, y[13:])))
    tick = ca.Function("tick", [x, a], [y])
    state, demand = ca.MX.sym("x", 17), ca.MX.sym("a", 4)
    y, positions = state, []
    for _ in range(env.substeps):
        y = tick(y, demand)
        positions.append(y[:3])
    return ca.Function("hold", [state, demand], [y, ca.horzcat(*positions)])


def scaled(states):
    x = states.astype(float).T.copy()
    x[13:] /= RPM_SCALE
    return x


def check_model(env, step, states, inputs):
    x = scaled(states)
    end, _ = step.map(len(inputs))(x[:, :-1], np.sqrt(inputs.T.astype(float)/env.fmax))
    errors = np.max(np.abs(np.array(end)-x[:, 1:]), axis=1)
    print("Maximum one-hold errors (scaled RPM)", errors, flush=True)
    if not np.all(np.isfinite(errors)) or errors.max() > 5e-5:
        raise RuntimeError("Model disagreement")
    return errors.tolist()


def corridors(op, p, reference, env):
    """Keep nodes on the seed side of nearby expanded boxes."""
    for box in env.environment.boxes:
        local = (reference-box.c)@box.R
        diff = (local-np.clip(local, -box.half, box.half))@box.R.T
        distance = np.linalg.norm(diff, axis=1)
        idx = np.flatnonzero(distance < env.radius+.35)
        if idx.size:
            normal = (diff[idx]/distance[idx, None]).T
            offset = p[:, idx]-reference[idx].T
            op.subject_to(ca.sum1(normal*offset) >= (env.radius+.004-distance[idx])[None, :])
    op.subject_to(p[2, :] >= env.radius+.004)


def shooting(env, step, states, inputs, start):
    n = len(inputs)-start
    ref = scaled(states[start:])
    seed = np.sqrt(inputs[start:].T.astype(float)/env.fmax)
    op = ca.Opti()
    x = op.variable(17, n+1)
    a = op.variable(4, n)
    op.set_initial(x, ref)
    op.set_initial(a, seed)
    op.subject_to(x[:, 0] == ref[:, 0])
    end, positions = step.map(n)(x[:, :-1], a)
    op.subject_to(x[:, 1:] == end)
    op.subject_to(op.bounded(0, ca.vec(a), 1))
    cap = env.q["collective_thrust_max"]
    op.subject_to(env.fmax*ca.sum1(a**2) <= cap-1e-5)
    k = env.kf*(RPM_SCALE*2*np.pi/60)**2
    op.subject_to(k*ca.sum1(x[13:, :]**2) <= cap-.001)
    rates = np.asarray(env.q["body_rate_max"])[:, None]-.4
    op.subject_to(ca.vec(x[10:13, :]/rates)**2 <= 1)
    op.subject_to(1-2*ca.sum1(x[6:8, :]**2) >= np.cos(np.deg2rad(env.o["tilt_limit_deg"]))+.003)
    op.subject_to(ca.sum1(x[3:6, :]**2) <= (env.o["velocity_limit"]-.012)**2)
    return op, x, a, positions, ref, seed


def solve(env, step, states, inputs, gates, tail, iterations):
    start = max(0, len(inputs)-tail) if tail else 0
    n = len(inputs)-start
    op, x, a, positions, ref, seed = shooting(env, step, states, inputs, start)
    corridors(op, x[:3, :], ref[:3].T, env)

    for i, t in enumerate(gates):
        if t <= start*env.dt:
            continue
        g = env.environment.gates[i]
        lo = max(0, int((t-.24)/env.dt)-start)
        hi = min(n, int((t+.05)/env.dt)-start)
        normal = g.R[:, 0].reshape(1, 3)
        op.subject_to(normal@(x[:3, lo]-g.c) <= -.001)
        op.subject_to(normal@(x[:3, hi]-g.c) >= .001)
    # The final approach is monotone. Each 1 ms interval contributes
    # one tick before crossing, a fraction at crossing, and zero thereafter.
    op.subject_to(normal@x[3:6, lo:] >= env.o["min_crossing_speed"]+.05)
    op.subject_to(normal@(x[:3, -1]-g.c) >= env.exit_distance+.001)
    path = ca.horzcat(x[:3, lo], positions[:, lo*env.substeps:])
    s = normal@(path-g.c)
    frac = -s[:, :-1]/ca.fmax(s[:, 1:]-s[:, :-1], 1e-9)
    lap = (start+lo)*env.dt+env.h*ca.sum2(ca.fmin(1, ca.fmax(0, frac)))
    op.minimize(100*(lap+.006*ca.sumsqr(a-seed)))
    op.solver("ipopt", {"print_time": False}, dict(print_level=0, max_iter=iterations,
              hessian_approximation="limited-memory", mu_strategy="adaptive", tol=1e-5))
    print("Shooting intervals", n, flush=True)
    sol = op.solve_limited()
    print(op.stats()["return_status"], "predicted lap", sol.value(lap), flush=True)
    return sol.value(x), sol.value(a), op.stats()["return_status"]


def reconstruct(env, step, states, demands, inputs):
    """Project an unfinished shooting iterate onto the dynamics with local LQR.

    This produces a fixed command tape offline. Replay receives no feedback.
    """
    s, u = ca.MX.sym("state", 17), ca.MX.sym("u", 4)
    y = step(s, u)[0]
    linear = ca.Function("linear", [s, u], [ca.jacobian(y, s), ca.jacobian(y, u)])
    n = demands.shape[1]
    aa, bb = linear.map(n)(states[:, :-1], demands)
    aa, bb = np.array(aa), np.array(bb)
    cost = np.diag([5000]*3+[50]*3+[1000]*4+[1]*3+[.01]*4)
    value = cost.copy()
    gains = []
    for k in reversed(range(n)):
        A, B = aa[:, 17*k:17*k+17], bb[:, 4*k:4*k+4]
        gain = np.linalg.solve(np.eye(4)+B.T@value@B, B.T@value@A)
        value = cost + A.T@value@(A-B@gain)
        value = (value+value.T)/2
        gains.append(gain)
    actual = states[:, 0]
    tape = inputs.astype(float).copy()
    for k, gain in enumerate(reversed(gains)):
        demand = np.clip(demands[:, k]-gain@(actual-states[:, k]), 0, 1)
        demand *= min(1., np.sqrt(env.q["collective_thrust_max"]/
                                 max(env.fmax*(demand@demand), 1e-12)))
        tape[k-n] = env.fmax*demand**2
        actual = np.asarray(step(actual, demand)[0]).ravel()
    return tape.astype(np.float32)


def validate(replay, step, states, inputs, x, a, baseline):
    n = a.shape[1]
    ref = scaled(states[-n-1:])
    seed = np.sqrt(inputs[-n:].T.astype(float)/replay.fmax)
    for weight in (1., .95, .85, .7, .5, .25, .1):
        tape = reconstruct(replay, step, ref+weight*(x-ref), seed+weight*(a-seed), inputs)
        report, trace, used = rollout(replay, tape)
        if report["success"] and report["gate_s"][-1] < baseline["gate_s"][-1]:
            return report, trace, used, weight
    raise RuntimeError("No verified improvement over the PPO seed")


def retime(states, inputs, gates, ratio):
    """Resample the initial guess only. The plant still advances at 100 Hz."""
    n = len(inputs)
    m = round(n*ratio)
    def sample(data, grid):
        return np.column_stack([np.interp(grid, np.arange(len(data)), col) for col in data.T])
    guess = sample(states, np.linspace(0, n, m+1))
    guess[:, 3:6] *= n/m
    guess[:, 10:13] *= n/m
    guess[:, 6:10] /= np.linalg.norm(guess[:, 6:10], axis=1, keepdims=True)
    guess[0] = states[0]
    return guess, sample(inputs, np.arange(m)*n/m), np.asarray(gates)*m/n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail", type=int, default=0, help="Optimize last N holds only (0 for all)")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--ratio", type=float, default=1., help="Duration of initial guess relative to PPO")
    parser.add_argument("--output", type=Path, default=Path("outputs/ocp"))
    args = parser.parse_args()
    env, replay = nominal()
    with np.load("artifacts/nominal.npz") as seed:
        baseline, states, inputs = rollout(replay, seed["ppo_commands"])
    if not baseline["success"]:
        raise RuntimeError("Nominal seed failed")
    if args.tail < 0 or (args.tail and (len(inputs)-args.tail)*env.dt >= baseline["gate_s"][-1]):
        parser.error("Tail must include the final crossing")
    step = transition(env)
    errors = check_model(env, step, states, inputs)
    if not .75 <= args.ratio <= 1 or (args.ratio != 1 and args.tail):
        parser.error("Use a full lap for compression and a ratio between .75 and 1.")
    guess, controls, times = retime(states, inputs, baseline["gate_s"], args.ratio)
    x, a, status = solve(env, step, guess, controls, times, args.tail, args.iterations)
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output/"iterate.npz", x=x, a=a, status=status)
    report, trace, used, weight = validate(replay, step, guess, controls, x, a, baseline)
    old, new = baseline["gate_s"][-1], report["gate_s"][-1]
    summary = dict(ppo=baseline, replay=report, solver_status=status, iterations_limit=args.iterations,
                   optimized_holds=a.shape[1], reconstruction_weight=weight,
                   hold_errors_scaled=errors, gain_s=old-new, ppo_excess_percent=100*(old/new-1))
    summary["initial_ratio"] = args.ratio
    np.savez_compressed(args.output/"nominal.npz", commands=used, states=trace,
                        ppo_commands=inputs, ppo_states=states)
    (args.output/"nominal.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(f"Verified gain {old-new:.6f} s, PPO excess {100*(old/new-1):.3f}%")


if __name__ == "__main__":
    main()
