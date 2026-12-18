"""Numerical parity and command replay in the learning environment."""
import numpy as np
from pathlib import Path
import json
import pytest

jax = pytest.importorskip("jax")
ca = pytest.importorskip("casadi")
import jax.numpy as jnp
from motor_ppo.optimal_control import nominal, rollout, scaled, transition, retime
from motor_ppo.free_time import event, problem


def test_event_interpolation_across_control_boundaries():
    time = ca.MX.sym("time")
    points = ca.MX(ca.DM(np.arange(25)[None, :]**2))
    point, velocity = event(points, time, .001)
    sample = ca.Function("sample", [time], [point, velocity, ca.jacobian(point, time)])
    for k in (0, 9, 10, 22):
        p, v, gradient = sample((k+.25)*.001)
        assert float(p) == pytest.approx(k*k+.25*(2*k+1))
        assert float(v) == pytest.approx((2*k+1)*1000)
        assert float(gradient) == pytest.approx(float(v))


def test_time_only_objective_and_free_events():
    env, _ = nominal()
    root = Path(__file__).resolve().parents[1]/"artifacts"
    with np.load(root/"nominal.npz") as data:
        states, commands = data["states"], data["commands"]
    times = np.asarray(json.loads((root/"nominal.json").read_text())["replay"]["gate_s"])
    op, x, a, t = problem(env, transition(env), states, commands, times)
    assert not ca.depends_on(op.f, x) and not ca.depends_on(op.f, a)
    objective = ca.Function("objective", [t], [op.f])
    assert float(objective(times)) == times[-1]
    assert float(objective(times*.91)) == pytest.approx(times[-1]*.91)
    # Changing the initial gate times cannot change any constraint.
    other, *_ = problem(env, transition(env), states, commands, times*.91)
    values = op.debug.value(op.x, op.initial())
    def constraints(model):
        return ca.Function("constraints", [model.x], [model.g, model.lbg, model.ubg])(values)
    for first, second in zip(constraints(op), constraints(other)):
        np.testing.assert_allclose(first, second)


def test_compressed_guess_preserves_start_and_control_grid():
    root = Path(__file__).resolve().parents[1]/"artifacts"
    with np.load(root/"nominal.npz") as data:
        states, commands = data["ppo_states"], data["ppo_commands"]
    times = np.asarray(json.loads((root/"nominal.json").read_text())["ppo"]["gate_s"])
    for ratio in (1., .94, .90):
        x, u, t = retime(states, commands, times, ratio)
        assert len(u) == round(ratio*len(commands)) == len(x)-1
        np.testing.assert_array_equal(x[0], states[0])
        np.testing.assert_allclose(x[-1, :3], states[-1, :3])
        np.testing.assert_allclose(np.linalg.norm(x[:, 6:10], axis=1), 1.)
        np.testing.assert_allclose(t, times*len(u)/len(commands))
        assert not np.shares_memory(u, commands)


def test_substeps_with_mixed_motor_transients():
    env, _ = nominal()
    state = env.reset(jax.random.PRNGKey(1), 1).physical
    state = state.at[0, 10:13].set(jnp.array([2., -1., .5]))
    command = jnp.array([[.03, .11, .0, .08]])
    end, positions = transition(env)(scaled(np.asarray(state)),
                                     np.sqrt(np.asarray(command.T)/env.fmax))
    for k in range(env.substeps):
        state = env.integrate(state, command)
        np.testing.assert_allclose(np.asarray(positions)[:, k], state[0, :3], atol=2e-6)
    np.testing.assert_allclose(np.asarray(end), scaled(np.asarray(state)), atol=5e-6)


def test_replay_rejects_unphysical_commands():
    _, replay = nominal()
    for command in [[.11]*4, [.12, 0, 0, 0], [-.01]*4, [np.nan]*4]:
        with pytest.raises(ValueError, match="Invalid motor commands"):
            rollout(replay, np.array([command]))


def test_saved_laps_in_original_simulator():
    _, replay = nominal()
    root = Path(__file__).resolve().parents[1]/"artifacts"
    expected = json.loads((root/"nominal.json").read_text())
    with np.load(root/"nominal.npz") as data:
        for key, name in (("ppo_commands", "ppo"), ("commands", "replay")):
            result, _, _ = rollout(replay, data[key])
            assert result["success"] and result["flags"] == 0
            np.testing.assert_allclose(result["gate_s"], expected[name]["gate_s"], atol=.001)


def test_free_time_archive():
    _, replay = nominal()
    root = Path(__file__).resolve().parents[1]/"artifacts"
    summary = json.loads((root/"free_time.json").read_text())
    with np.load(root/"free_time.npz") as data:
        result, trace, _ = rollout(replay, data["commands"])
        assert len(trace) == len(data["states"])
    assert result["success"] and result["flags"] == 0
    assert result["gate_s"][-1] < summary["seed"]["gate_s"][-1]
    np.testing.assert_allclose(result["gate_s"], summary["best"]["gate_s"], atol=.001)
    verified = [trial["replay"]["gate_s"][-1] for trial in summary["trials"]
                if trial["replay"]["success"]]
    assert min(verified) == summary["best"]["gate_s"][-1]
