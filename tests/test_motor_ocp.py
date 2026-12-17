"""Numerical parity and command replay in the learning environment."""
import numpy as np
from pathlib import Path
import json
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("casadi")
import jax.numpy as jnp
from motor_ppo.optimal_control import nominal, rollout, scaled, transition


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
