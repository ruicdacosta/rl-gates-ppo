import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from pathlib import Path
from motor_il.recovery import setup, perturb
from motor_il.rpm_train import aligned_phase
from motor_il.rpm_pipeline import eligible
from motor_ppo.ppo import initialize
from motor_ppo.robustness import RobustEnvironment
from motor_ppo.optimal_control import rollout


def test_architecture_and_speed_inputs():
    env, _, _ = setup(protect=True)
    key = jax.random.PRNGKey(1)
    state = env.reset(key, 2)
    actual = state.replace(physical=state.physical.at[:, 13].multiply(.92))
    a, b = env.observe(state), env.observe(actual)
    assert a.shape == (2,32)
    np.testing.assert_array_equal(a[:,:28],b[:,:28])
    assert np.all(a[:,28]>b[:,28])
    net = initialize(env.settings,key)
    assert net.params["actor_0"]["kernel"].shape == (32,128)
    assert net.params["actor_2"]["kernel"].shape == (128,128)
    robust = RobustEnvironment(env.settings,env.config,strength=0.)
    assert robust.reset(key,2).history.shape == (2,2,32)


def test_phase_and_disturbances():
    env, _, expert = setup()
    ticks = jnp.arange(0,len(expert[0]),10)
    x = expert[0][ticks].at[:,13:].multiply(20000)
    state = env.reset(jax.random.PRNGKey(2),len(ticks)).replace(physical=x, gate=expert[3][ticks])
    selected = aligned_phase(state, ticks+2, expert)
    np.testing.assert_array_equal(expert[3][selected],state.gate)
    noise = jax.random.normal(jax.random.PRNGKey(3),(len(x),16))
    out = perturb(x,noise,jnp.array([.03,.15,3.,.3,.03]))
    np.testing.assert_allclose(np.linalg.norm(out[:,6:10],axis=1),1.,atol=2e-6)
    assert not eligible(dict(episodes=100,completed=97,mean_s=4.))
    assert eligible(dict(episodes=100,completed=98,mean_s=4.))


def test_selected_network_flies_without_reference():
    from motor_ppo.optimal_control import nominal
    from motor_ppo.environment import MotorEnvironment
    _, replay = nominal()
    env = MotorEnvironment(dict(replay.settings, observe_rpm=True, actor_width=128,
                                protect_motor_transient=True), replay.config)
    report, _, tape = rollout(env,checkpoint=Path("artifacts/rpm_imitation.msgpack"))
    check, _, _ = rollout(replay,tape)
    assert report["success"] and check["success"]
    assert report["gate_s"][-1] == pytest.approx(4.070534,abs=.002)
    np.testing.assert_allclose(report["gate_s"],check["gate_s"],atol=1e-5)
