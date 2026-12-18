"""Physics parity, randomization persistence, PPO boundaries and selection."""
import jax
import jax.numpy as jnp
import numpy as np
from motor_ppo.environment import MotorEnvironment,load_settings
from motor_ppo.robustness import RobustEnvironment
from motor_ppo.robust_train import selection_score,source_ready,read_source_status
from motor_ppo.ppo import initialize,build_update


def test_delay_predictor_uses_only_old_packet_and_issued_command():
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    settings.update(observe_rpm=True, predict_delay=True, protect_motor_transient=True)
    env=RobustEnvironment(settings,config,strength=0.,nominal_fraction=0.)
    s=env.reset(jax.random.PRNGKey(37),3).replace(delay=jnp.array([1,1,0]))
    np.testing.assert_allclose(env.observe(s),MotorEnvironment._observe(env,s),atol=2e-6)
    after,info=env.advance(s,jnp.full((3,4),.15))
    expected=MotorEnvironment._observe(env,after)
    np.testing.assert_allclose(env.observe(after),expected,atol=2e-5)
    np.testing.assert_allclose(info['terminal_observation'],expected,atol=2e-5)
    # Corrupt all current simulator-only information and the unseen newest packet.
    hidden=after.replace(physical=after.physical+10, gate=after.gate+2,
                         factors=after.factors*.75,history=after.history.at[:2,0].set(0.))
    np.testing.assert_array_equal(env.observe(hidden),env.observe(after))
    # A crossing during the missing tick should switch to the next target.
    normal=env.frames[0,:,0]
    x=s.physical.at[:,:3].set(env.centres[0]-.004*normal)
    x=x.at[:,3:6].set(normal)
    _,gate=env.predict_tick(x,jnp.zeros(3,jnp.int32),s.previous*env.fmax)
    np.testing.assert_array_equal(gate,jnp.ones(3,jnp.int32))


def test_nominal_physics_observation_and_events_match():
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    env=MotorEnvironment(settings,config)
    robust=RobustEnvironment(settings,config,strength=0.,nominal_fraction=0.)
    key=jax.random.PRNGKey(1)
    a=env.reset(jax.random.split(key,5)[0],4);b=robust.reset(key,4)
    np.testing.assert_allclose(a.physical,b.physical,atol=1e-7)
    np.testing.assert_allclose(env.observe(a),robust.observe(b),atol=1e-6)
    action=jnp.ones((4,4))*.01
    aa,ai=env.advance(a,action);bb,bi=robust.advance(b,action)
    np.testing.assert_allclose(aa.physical,bb.physical,atol=2e-6)
    for k in ['reward','done','crash','actual_thrust']:
        np.testing.assert_allclose(ai[k],bi[k],atol=2e-6)


def test_randomization_bounds_repeatability_delay_and_reset():
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    env=RobustEnvironment(settings,config)
    key=jax.random.PRNGKey(2);s=env.reset(key,128)
    np.testing.assert_array_equal(s.factors,env.reset(key,128).factors)
    factors=np.asarray(s.factors);nominal=~np.asarray(s.randomized)
    assert 15<nominal.sum()<50
    np.testing.assert_allclose(factors[nominal],1.)
    assert factors[:,0].min()>=.9 and factors[:,0].max()<=1.1
    assert np.all(np.abs(factors[:,1:4]/factors[:,:1]-1)<=.05+1e-6)
    assert np.all((factors[:,8:]>=.85)&(factors[:,8:]<=1.15))
    assert np.all(np.asarray(s.delay)[nominal]==0)
    a,info=env.advance(s,jnp.zeros((128,4)))
    np.testing.assert_array_equal(a.factors,s.factors)
    np.testing.assert_allclose(a.history[:,1],s.history[:,0])
    delayed=np.asarray(a.delay)==1
    np.testing.assert_allclose(env.observe(a)[delayed],s.history[delayed,0])
    assert not np.array_equal(a.history[:,0],a.history[:,1])
    np.testing.assert_allclose(info['terminal_observation'],env.observe(a))
    # Forced failed episodes must reset every robustness field along with physics.
    s=s.replace(physical=s.physical.at[:,2].set(-1.))
    after,obs,info=env.step(s,jnp.zeros((128,4)),jax.random.PRNGKey(8))
    assert np.all(info['done']) and np.all(after.steps==0)
    assert np.all(np.asarray(info['failure_flags'])&1)
    assert not np.array_equal(s.factors,after.factors)


def test_small_profile_has_no_added_delay():
    import yaml
    from pathlib import Path
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    settings['robustness_randomization']=yaml.safe_load(Path('config/ppo_robustness.yaml').read_text())['randomization']
    env=RobustEnvironment(settings,config,strength=1.,nominal_fraction=0.)
    s=env.reset(jax.random.PRNGKey(12),128)
    assert np.all(s.delay==0)
    assert np.all((s.factors[:,0]>=.99)&(s.factors[:,0]<=1.01))


def test_97_percent_gate_then_speed_and_source_completion():
    def r(success,lap):return dict(eval_success_rate=success,eval_lap_s=lap)
    assert selection_score(r(1.,5.2),r(.97,5.))>selection_score(r(1.,5.2),r(1.,5.1))
    assert selection_score(r(1.,5.2),r(.97,5.))>selection_score(r(1.,5.2),r(.96,4.))
    assert selection_score(r(.96,4.),r(1.,4.))[0]==0
    assert not source_ready(dict(status='training',update=5000,planned_updates=5000))
    assert not source_ready(dict(status='failed',update=5000,planned_updates=5000))
    assert source_ready(dict(status='complete',update=5000,planned_updates=5000))


def test_status_file_lock_retries_on_next_poll(tmp_path,monkeypatch):
    from pathlib import Path
    path=tmp_path/'status.json'
    path.write_text('{"status":"complete","update":5000,"planned_updates":5000}')
    original=Path.read_text
    attempts=[]
    def locked_once(self,*args,**kwargs):
        if not attempts:
            attempts.append(True)
            raise PermissionError('Simulated Windows replacement lock')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',locked_once)
    assert read_source_status(path)=={}
    assert source_ready(read_source_status(path))


def test_robust_ppo_update_is_finite():
    settings,config=load_settings('config/ppo_after_imitation.yaml')
    settings.update(num_envs=4,rollout_steps=4,num_minibatches=2,epochs=1)
    env=RobustEnvironment(settings,config,strength=.25)
    state=env.reset(jax.random.PRNGKey(5),4)
    train=initialize(settings,jax.random.PRNGKey(6))
    train,state,obs,key,report=build_update(env,settings)(train,state,env.observe(state),jax.random.PRNGKey(7),jnp.array(31))
    assert obs.shape==(4,28)
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(train.params))
    assert all(np.isfinite(v).all() for v in report.values())
