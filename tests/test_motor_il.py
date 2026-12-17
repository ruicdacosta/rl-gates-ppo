"""Motor-level expert controls and quintic smoothness, independent of IL fit loss."""
import json
from pathlib import Path
import numpy as np
import pytest
jax=pytest.importorskip('jax')
import jax.numpy as jnp
from configuration import load_config
from motor_ppo.environment import MotorEnvironment,load_settings
from motor_il.expert import reference,teacher_command,to_latent


def environment():
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    settings.update(task='race',reset_velocity_std=0.,reset_attitude_std_rad=0.,race_random_start_probability=0.,terminate_on_missed_gate=False)
    return MotorEnvironment(settings,config)


def test_quintic_motor_reference_is_c4_and_starts_with_hover_derivatives():

    from trajectories import Trajectory
    env=environment();ref=reference(env,1.3,.75);curve=Trajectory.from_dict(ref)
    for order in range(1,5):assert np.max(np.abs(curve.segment(0,0.,order)))<2e-4
    for i in range(len(curve.durations)-1):
        for order in range(5):assert np.allclose(curve.segment(i,1.,order),curve.segment(i+1,0.,order),atol=2e-4,rtol=1e-5)


def test_expert_hover_and_four_motor_mapping():
    env=environment();state=env.reset(jax.random.PRNGKey(45),1)
    ref=np.zeros((1,1024,20),np.float32);ref[:,:,:3]=np.asarray(state.physical[:,:3])[:,None];ref[:,:,12]=1.
    command,_=teacher_command(env,state,jnp.asarray(ref),jnp.array([5.]),jnp.array([6.]),jnp.array([.06]))
    assert command.shape==(1,4) and np.allclose(command,env.hover,atol=1e-6)
    assert np.allclose(env.command(to_latent(env,command)),command,atol=1e-7)


def test_exported_four_motor_controls_replay_a_full_lap():
    path=Path('outputs/motor_imitation/motor_demonstration.npz')
    if not path.exists():path=Path('artifacts/motor_demonstration.npz')
    env=environment();data=np.load(path);controls=data['commanded_thrust_N'];expected=data['state']
    assert controls.shape[1]==4 and np.all(controls>=0) and np.all(controls<=env.fmax)
    assert np.max(np.ptp(controls,axis=1))>.001
    assert np.all(controls.sum(axis=1)<=env.q['collective_thrust_max']+1e-6)
    @jax.jit
    def replay(commands):
        state=env.reset(jax.random.PRNGKey(3102),1)
        def step(state,u):
            state,info=env.advance(state,to_latent(env,u[None]));return state,(state.physical,info['crash'],info['success'])
        return jax.lax.scan(step,state,commands)
    final,(states,crashed,passed)=jax.device_get(replay(jnp.asarray(controls)))
    assert not np.any(crashed) and bool(passed[-1,0]) and int(final.gate[0])==7
    assert np.max(np.abs(states[:,0,:3]-expected[1:,:3]))<1e-3
