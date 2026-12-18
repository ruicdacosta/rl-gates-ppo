import numpy as np
from pathlib import Path
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("casadi")
import jax.numpy as jnp
from motor_il.tvlqr import command, environment, limit_delivered, riccati, linearize
from motor_ppo.optimal_control import RPM_SCALE


def test_archived_expert_under_launch_errors():
    from motor_il.tvlqr import evaluator, evaluate, summarize
    with np.load(Path(__file__).resolve().parents[1]/"artifacts/tvlqr.npz") as expert:
        result = evaluate(evaluator(environment()), 2026, expert["reference"],
                          expert["demand"], expert["gains"])
    report = summarize(result)
    assert report["nominal_s"] == pytest.approx(4.083294, abs=.001)
    assert report["completed"] == 100
    assert report["min_clearance_m"] > 0


def test_tracking_command_is_invariant_to_quaternion_sign():
    env = environment()
    with np.load("artifacts/free_time.npz") as data:
        x, u = data["states"][:9], data["commands"][:8]
    ref, demand, A, B = linearize(env, x, u)
    gains = riccati(A, B)
    assert gains.shape == (8, 4, 17)
    assert np.isfinite(gains).all()
    physical = jnp.asarray(x[:2]).at[1].set(x[0]).at[1, 6:10].multiply(-1)
    args = [jnp.asarray(v[0]) for v in (ref, demand, gains)]
    action, _ = command(env, physical, *args)
    np.testing.assert_allclose(action, np.stack([u[0]]*2), atol=1e-6)
    # Check the scaled RPM and control columns against a perturbed RK4 step.
    du = np.array([.0001, -.0001, 0., 0.])
    dx = np.zeros(17)
    dx[13] = .0001
    physical = physical[:1].at[0, 13].add(dx[13]*RPM_SCALE)
    for _ in range(env.substeps):
        physical = env.integrate(physical, jnp.asarray(env.fmax*(demand[0:1]+du)**2))
    expected = ref[1]+A[0]@dx+B[0]@du
    actual = np.asarray(physical[0]).copy()
    actual[13:] /= RPM_SCALE
    np.testing.assert_allclose(actual, expected, atol=4e-6)


def test_asymmetric_motor_transient():
    env = environment()
    x = env.reset(jax.random.PRNGKey(1), 2).physical
    start = jnp.array([.119, .119, .081, .081])
    x = x.at[:, 13:].set(jnp.sqrt(start/env.kf)*60/(2*jnp.pi))
    requested = start[::-1][None, :]
    safe, clipped = limit_delivered(env, x[:1], requested)
    assert bool(clipped[0])
    commands = jnp.concatenate((safe, requested))
    peaks = []
    for _ in range(env.substeps):
        x = env.integrate(x, commands)
        peaks.append(np.asarray(env.actual_thrust(x).sum(axis=1)))
    protected, raw = np.max(peaks, axis=0)
    assert protected <= .40001 < raw
