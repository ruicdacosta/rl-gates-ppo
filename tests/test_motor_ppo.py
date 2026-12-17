"""Run using .venv-rl: independent motor physics, task events and PPO correctness."""
import copy
import json
import numpy as np
import pytest
jax = pytest.importorskip("jax", reason="Motor PPO checks use the separate .venv-rl environment")
import jax.numpy as jnp
from flax import serialization
from motor_ppo.environment import MotorEnvironment, load_settings
from motor_ppo.ppo import gae, initialize, build_update


@pytest.fixture(scope="module")
def env():
    settings, config = load_settings()
    settings.update(reset_position_std=0., reset_velocity_std=0., reset_attitude_std_rad=0.)
    return MotorEnvironment(settings, config)


def test_hover_and_independent_motor_torques(env):
    state = env.reset(jax.random.PRNGKey(1), 4)
    f = jnp.full((4, 4), env.hover)
    assert np.allclose(env.derivative(state.physical, f), 0., atol=2e-6)
    delta = .001
    # Explicit r x F, then rotor reaction torque; independent of the stored mixer.
    positions = np.array([[1,-1],[-1,1],[1,1],[-1,-1]])*env.q["rotor_xy_offset"]
    yaw_sign = [-1,-1,1,1]
    for i in range(4):
        altered = state.physical.at[:, 13+i].set(jnp.sqrt((env.hover+delta)/env.kf)*60/(2*jnp.pi))
        derivative = np.asarray(env.derivative(altered, f))
        expected = np.array([positions[i,1]*delta, -positions[i,0]*delta, yaw_sign[i]*env.q["moment_coefficient"]*delta])/env.q["inertia_diagonal"]
        assert np.allclose(derivative[:,10:13], expected, atol=1e-5)
    x = state.physical
    for _ in range(50): x=env.integrate(x, f)
    assert np.allclose(x, state.physical, atol=1e-6)


def test_motor_lag_rk4_and_limits(env):
    x=env.reset(jax.random.PRNGKey(2),1).physical
    command=jnp.full((1,4), env.hover+.01)
    y=env.integrate(x,command)
    target=float(jnp.sqrt(command[0,0]/env.kf)*60/(2*jnp.pi))
    expected=target+(float(x[0,13])-target)*np.exp(-env.h/env.q["motor_time_constant_up"])
    assert float(y[0,13])==pytest.approx(expected,rel=1e-6)
    assert float(y[0,13])<target
    f=np.array(env.command(jnp.array([[-100.,100.,100.,100.],[100.,100.,100.,100.]])))
    assert f.min()>=0 and f.max()<=env.fmax
    assert np.all(f.sum(axis=1)<=env.q['collective_thrust_max']+1e-7)


def test_reset_observation_and_episode_boundaries(env):
    state=env.reset(jax.random.PRNGKey(3),4)
    assert env.observe(state).shape==(4,28)
    assert np.allclose(state.physical,env.reset(jax.random.PRNGKey(3),4).physical)
    state=state.replace(physical=state.physical.at[0,2].set(.01))
    next_state,obs,info=env.step(state,jnp.zeros((4,4)),jax.random.PRNGKey(4))
    assert bool(info['terminated'][0]) and bool(info['crash'][0])
    assert int(next_state.steps[0])==0 and int(next_state.steps[1])==1
    assert np.isfinite(obs).all()
    assert float(info['terminal_observation'][0,12])!=float(obs[0,12]) or not np.allclose(info['terminal_observation'][0],obs[0])


def test_gate_direction_and_post_finish(env):
    settings=copy.deepcopy(env.settings);settings['task']='race'
    racing=MotorEnvironment(settings,env.config)
    s=racing.reset(jax.random.PRNGKey(4),1)
    gate=racing.environment.gates[0]
    x=s.physical.at[0,:3].set(gate.c-.01*gate.normal).at[0,3:6].set(2*gate.normal)
    s=s.replace(physical=x)
    after,info=racing.advance(s,jnp.zeros((1,4)))
    assert int(after.gate[0])==1
    assert float(info['gate_crossing_times'][0,0])==pytest.approx(.005,abs=1e-5)
    assert np.all(np.asarray(info['gate_crossing_times'])[0,1:]==-1.)
    assert info['physics_positions'].shape==(racing.substeps,1,3)
    assert np.allclose(info['physics_positions'][-1],after.physical[:,:3])
    reverse=s.replace(physical=x.at[0,:3].set(gate.c+.01*gate.normal).at[0,3:6].set(-2*gate.normal))
    after,_=racing.advance(reverse,jnp.zeros((1,4)))
    assert int(after.gate[0])==0
    gate=racing.environment.gates[-1]
    s=s.replace(physical=x.at[0,:3].set(gate.c-.01*gate.normal).at[0,3:6].set(2*gate.normal),gate=jnp.array([6]))
    after,info=racing.advance(s,jnp.zeros((1,4)))
    assert int(after.gate[0])==7 and not bool(info['success'][0])
    for _ in range(7): after,info=racing.advance(after,jnp.zeros((1,4)))
    assert bool(info['success'][0])


def test_gae_timeout_bootstrap_and_reset_cut():
    r=jnp.array([[1.],[2.]])
    v=jnp.array([[2.],[3.]])
    nv=jnp.array([[5.],[0.]])
    adv,target=gae(r,v,nv,jnp.array([[False],[True]]),jnp.ones((2,1),dtype=bool),.9,.95)
    assert np.allclose(adv,[[3.5],[-1.]])
    assert np.allclose(target,[[5.5],[2.]])


def test_real_ppo_update_and_checkpoint(env):
    settings=dict(env.settings,num_envs=4,rollout_steps=8,num_minibatches=2,epochs=1)
    key=jax.random.PRNGKey(5)
    train=initialize(settings,key);state=env.reset(key,4);obs=env.observe(state)
    updated,state,obs,key,metrics=build_update(env,settings)(train,state,obs,key)
    assert int(updated.step)==2
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(updated.params))
    assert any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(train.params),jax.tree.leaves(updated.params)))
    assert all(np.isfinite(v) for v in jax.device_get(metrics).values())
    payload=dict(train=updated,state=state,obs=obs,key=key,update=jnp.array(1))
    restored=serialization.from_bytes(payload,serialization.to_bytes(payload))
    assert np.array_equal(restored['state'].physical,state.physical)
    assert np.array_equal(restored['key'],key)


def test_racing_curriculum_and_conservative_broadphase(env):
    settings=dict(env.settings,task='race',race_random_start_probability=.8)
    racing=MotorEnvironment(settings,env.config)
    state=racing.reset(jax.random.PRNGKey(18),128)
    assert len(np.unique(state.gate))==7
    assert float(racing.clearance(state.physical[:,:3]).min())>0
    indices,bound=racing.broadphase(state.physical)
    # Every perturbed point is inside the conservative travel bound.
    offset=jax.random.normal(jax.random.PRNGKey(19),(128,3))*.0005
    points=state.physical[:,:3]+offset
    approximate=racing.candidate_clearance(points,indices,bound)
    exact=racing.clearance(points)
    assert np.all(np.asarray(approximate)<=np.asarray(exact)+1e-5)
    from motor_ppo.evaluation import evaluate
    with pytest.raises(ValueError,match='disable random-gate'):
        evaluate(racing,None,1,1)
    official=MotorEnvironment(dict(settings,race_random_start_probability=0.),env.config)
    starts=official.reset(jax.random.PRNGKey(20),16)
    assert np.all(np.asarray(starts.gate)==0)
    assert np.allclose(starts.physical[:,:3],env.config['environment']['initial_position'])


def test_training_missed_gate_reset_is_not_a_lap(env):
    settings=dict(env.settings,task='race',terminate_on_missed_gate=True)
    racing=MotorEnvironment(settings,env.config)
    state=racing.reset(jax.random.PRNGKey(21),1)
    gate=racing.environment.gates[0]
    start=gate.to_world([-.01,.6,0.])
    x=state.physical.at[0,:3].set(start).at[0,3:6].set(2*gate.normal)
    after,info=racing.advance(state.replace(physical=x),jnp.zeros((1,4)))
    assert bool(info['invalid_gate_crossing'][0]) and bool(info['done'][0])
    assert not bool(info['success'][0]) and int(after.gate[0])==0
    # Evaluation allows a missed opening to be recovered; it never counts it.
    official=MotorEnvironment(dict(settings,terminate_on_missed_gate=False),env.config)
    after,info=official.advance(state.replace(physical=x),jnp.zeros((1,4)))
    assert not bool(info['done'][0]) and int(after.gate[0])==0


@pytest.mark.parametrize('shaped,route',[(False,'centre'),(True,'centre'),(True,'aperture'),(True,'left'),(True,'right'),(True,'corner_cut')])
def test_successful_speed_return_is_constant_minus_lap_time(env,shaped,route):
    settings,_=load_settings('config/ppo_after_imitation.yaml')
    settings.update(reset_velocity_std=0.,reset_attitude_std_rad=0.,potential_shaping=shaped,potential_route=route)
    speed=MotorEnvironment(settings,env.config)
    state=speed.reset(jax.random.PRNGKey(31),1)
    gate=speed.environment.gates[-1]
    physical=state.physical.at[0,:3].set(gate.c-.01*gate.normal).at[0,3:6].set(2*gate.normal)
    state=state.replace(physical=physical,gate=jnp.array([6]),steps=jnp.array([100]))
    initial_potential=float(speed.course_potential(state)[0]) if shaped else 0.
    reward=0.
    for _ in range(10):
        state,info=speed.advance(state,jnp.zeros((1,4)))
        reward+=float(info['reward'][0])
        if bool(info['success'][0]):break
    assert bool(info['success'][0])
    # Prefix contains six gate bonuses and one elapsed second.
    assert reward+6.-1.==pytest.approx(27.-float(state.lap_time[0])-initial_potential,abs=2e-5)
    state=speed.reset(jax.random.PRNGKey(32),1).replace(steps=jnp.array([speed.horizon-1]))
    initial_potential=float(speed.course_potential(state)[0]) if shaped else 0.
    _,info=speed.advance(state,jnp.zeros((1,4)))
    assert bool(info['terminated'][0]) and not bool(info['truncated'][0])
    assert float(info['reward'][0])==pytest.approx(-40.01-initial_potential,abs=2e-5)
    # Crossing the timing plane cannot be exploited by stopping inside the frame.
    physical=state.physical.at[0,:3].set(gate.c+.01*gate.normal).at[0,3:6].set(0.)
    state=state.replace(physical=physical,gate=jnp.array([7]),steps=jnp.array([100]),lap_time=jnp.array([1.]))
    _,info=speed.advance(state,jnp.zeros((1,4)))
    assert bool(info['terminated'][0]) and not bool(info['success'][0])


def test_speed_reliability_gate_and_actor_rollback(env):
    from motor_ppo.objectives import admissible_speed,restore_best_actor,actor_parameter,assert_reference_compatibility
    assert not admissible_speed({'eval_success_rate':.9375,'eval_lap_s':5.},1.)
    assert admissible_speed({'eval_success_rate':1.,'eval_lap_s':9.},1.)
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    reference={'model':copy.deepcopy(config),'ppo':dict(settings)}
    assert_reference_compatibility(settings,config,reference)
    reference['model']['quadrotor']['mass']*=2
    with pytest.raises(ValueError,match='quadrotor'):
        assert_reference_compatibility(settings,config,reference)
    train=initialize(settings,jax.random.PRNGKey(33))
    changed=jax.tree.map(lambda x:x+1.,train.params)
    recovered=restore_best_actor(train.replace(params=changed),train.params)
    for name in train.params:
        expected=train.params[name] if actor_parameter(name) else changed[name]
        assert all(np.array_equal(a,b) for a,b in zip(jax.tree.leaves(recovered.params[name]),jax.tree.leaves(expected)))


@pytest.mark.parametrize('action_noise_scale',[1.,.125])
def test_critic_warmup_keeps_the_actor_fixed(env,action_noise_scale):
    from motor_ppo.objectives import actor_parameter
    settings=dict(env.settings,num_envs=4,rollout_steps=8,num_minibatches=2,epochs=1,critic_warmup_updates=1,freeze_log_std=True,value_clip_epsilon=None,action_noise_scale=action_noise_scale)
    key=jax.random.PRNGKey(34);train=initialize(settings,key);state=env.reset(key,4);obs=env.observe(state)
    step=build_update(env,settings)
    warmed,state,obs,key,metrics=step(train,state,obs,key,1)
    assert abs(float(metrics['approximate_kl']))<1e-6
    for name in train.params:
        if actor_parameter(name):
            assert all(np.array_equal(a,b) for a,b in zip(jax.tree.leaves(train.params[name]),jax.tree.leaves(warmed.params[name])))
    updated,*_=step(warmed,state,obs,key,2)
    assert np.array_equal(updated.params['log_std'],train.params['log_std'])
    assert any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(warmed.params['action_mean']),jax.tree.leaves(updated.params['action_mean'])))




