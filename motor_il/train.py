"""Behavior cloning and DAgger of a validated four-motor quintic expert."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime,timezone
import numpy as np
import yaml
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.ppo import initialize
from motor_ppo.evaluation import evaluate,mesh_check
from motor_ppo.train import write_json,atomic_bytes
from motor_il.expert import reference,pack_references,build_rollout,to_latent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates',type=int,default=8000)
    parser.add_argument('--output',type=Path,default=Path('outputs/motor_imitation'))
    args=parser.parse_args();root=args.output;root.mkdir(exist_ok=True)
    if (root/'best.msgpack').exists():raise FileExistsError('Refusing to overwrite an existing imitation experiment; choose a fresh --output')
    saved=yaml.safe_load(Path('artifacts/initial.yaml').read_text())
    settings=saved['ppo'];settings.update(phase='imitation',race_random_start_probability=0.,
                  terminate_on_missed_gate=False,num_envs=128,updates=args.updates,output=str(root),
                  learning_rate=.0001,max_grad_norm=1.,reference_checkpoint='artifacts/initial.msgpack',test_seed=2081)
    settings.pop('phase_start_update',None)
    (root/'configuration.yaml').write_text(yaml.safe_dump(saved,sort_keys=False))
    env=MotorEnvironment(settings,saved['model'])
    profile=json.loads((root/'expert_profile.json').read_text());ref=reference(env,profile['scale'],profile.get('blend',0.))
    write_json(root/'quintic_motor_reference.json',{k:v for k,v in ref.items() if k!='data'})
    run=dict(status='validating_expert',pid=os.getpid(),task='race',phase='imitation',num_envs=128,update=0,steps=0,
             planned_updates=args.updates,devices=[str(d) for d in jax.devices()],baseline_lap_s=5.862417489290237,
             model_notes='Behavior cloning + DAgger; same 17-state Crazyflow plant and four thrust commands. No PPO or inner controller in the learned policy.',
             baseline_frozen=True,imitation_expert_profile={k:v for k,v in profile.items() if k!='reference'})
    def status(phase):run.update(status=phase,updated_at=datetime.now(timezone.utc).isoformat());write_json(root/'status.json',run)
    status('validating_expert')
    def collector(n,zero=False):
        use_env=env if not zero else MotorEnvironment(dict(settings,reset_velocity_std=0.,reset_attitude_std_rad=0.),saved['model'])
        refs,durations=pack_references([ref]*n)
        return use_env,build_rollout(use_env,refs,durations,jnp.full(n,profile['kp']),jnp.full(n,profile['rate_tau']))
    _,validate_teacher=collector(16)
    final,_=jax.device_get(validate_teacher(jax.random.PRNGKey(3101)))
    if not np.all(final[2]):raise RuntimeError('Expert failed full-start validation; imitation training refused')
    teacher_report=dict(success_rate=float(final[2].mean()),episodes=16,seed=3101,
                        mean_lap_s=float(np.mean(final[0].lap_time)),minimum_clearance_m=float(final[3].min()))
    write_json(root/'expert_validation.json',teacher_report);print('Validated motor expert:',teacher_report,flush=True)
    # Export an actual dynamically executable four-input demonstration.
    nominal_env,nominal=collector(1,True);nominal_final,nominal_data=jax.device_get(nominal(jax.random.PRNGKey(3102)))
    if not nominal_final[2][0]:raise RuntimeError('Nominal expert failed')
    length=int(nominal_data[4][:,0].sum());states=np.vstack((nominal_data[2][:length,0],nominal_final[0].physical[0]))
    controls=nominal_data[1][:length,0];gates=np.r_[nominal_data[3][:length,0],nominal_final[0].gate[0]]
    np.savez_compressed(root/'motor_demonstration.npz',state=states,commanded_thrust_N=controls,
                        time_s=np.arange(length+1)*env.dt,gate=gates)
    with (root/'quintic_motor_controls.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['time_s','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s',
             'qx','qy','qz','qw','wx_rad_s','wy_rad_s','wz_rad_s','rpm_FR','rpm_BL','rpm_FL','rpm_BR',
             'command_FR_N','command_BL_N','command_FL_N','command_BR_N','delivered_FR_N','delivered_BL_N','delivered_FL_N','delivered_BR_N','gates_passed'])
        for i in range(length):writer.writerow([i*env.dt,*states[i],*controls[i],*nominal_data[5][i,0],int(gates[i])])
    @jax.jit
    def open_loop(commands):
        initial=nominal_env.reset(jax.random.PRNGKey(3102),1)
        def step(state,command):
            state,info=nominal_env.advance(state,to_latent(nominal_env,command[None]));return state,(state.physical,info['crash'],info['success'])
        return jax.lax.scan(step,initial,commands)
    replay_final,(replayed,crashed,passed)=jax.device_get(open_loop(jnp.asarray(controls)))
    maximum_replay_error=float(np.max(np.abs(replayed[:,0,:]-states[1:])))
    if np.any(crashed) or not np.any(passed) or maximum_replay_error>1e-2:
        raise RuntimeError('Exported four-motor control replay did not reproduce the valid demonstration')
    write_json(root/'motor_reference_audit.json',dict(teacher_validation=teacher_report,
          nominal_lap_s=float(replay_final.lap_time[0]),open_loop_replay_max_state_error=maximum_replay_error,
          degree=5,continuity=4,motor_order=['FR','BL','FL','BR'],control_units='N per motor',
          physics_dt_s=env.h,policy_dt_s=env.dt,model=saved['model'],
          interpretation='Retimed C4 quintic target with a validated four-motor trajectory. This is feasible, not a certified minimum-time optimum.'))
    key=jax.random.PRNGKey(3200);template=initialize(settings,key)
    raw=serialization.msgpack_restore(Path('artifacts/initial.msgpack').read_bytes())
    params=serialization.from_state_dict(template.params,raw['train']['params'])
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(settings['learning_rate']))
    train=template.replace(params=jax.tree.map(jnp.asarray,params),tx=optimizer,opt_state=optimizer.init(params))
    baseline=template.replace(params=train.params)
    base_report,base_rollout=evaluate(env,baseline,2026,16,representative_episode=0)
    write_json(root/'baseline_rollout.json',base_rollout);run['baseline_lap_s']=base_report['eval_lap_s']
    records=[];best_score=None;observations=np.empty((0,28),np.float32);targets=np.empty((0,4),np.float32)
    _,collect=collector(128);environment_transitions=0
    def gather(round_number,beta):
        nonlocal observations,targets,environment_transitions,key
        status('collecting_demonstrations');key,collect_key=jax.random.split(key)
        final,data=jax.device_get(collect(collect_key,train.params,beta))
        mask=data[4].copy()
        if round_number==0:mask&=final[2][None,:]  # BC demonstrations must be complete valid laps.
        obs=data[0][mask];labels=data[1][mask]
        if not len(obs):raise RuntimeError('No valid imitation demonstrations')
        observations=np.concatenate((observations,obs),axis=0)[-250000:];targets=np.concatenate((targets,labels),axis=0)[-250000:]
        np.savez_compressed(root/'imitation_dataset.npz',observation=observations,expert_thrust_N=targets)
        environment_transitions+=int(data[4].sum())
        print('DAgger round',round_number,'beta',beta,'samples',len(obs),'full laps',int(final[2].sum()),'/128',flush=True)
        run.update(dataset_samples=len(observations),environment_transitions=environment_transitions,dagger_round=round_number)
    @jax.jit
    def learn(train,obs,commands):
        target_latent=to_latent(env,commands)
        def loss(params):
            mean,_,_=train.apply_fn({'params':params},obs);predicted=env.command(mean)
            mse=jnp.mean(((predicted-commands)/env.hover)**2)
            objective=mse+.001*jnp.mean((mean-target_latent)**2)
            return objective,jnp.sqrt(jnp.mean((predicted-commands)**2))*1000
        (loss_value,rmse),gradient=jax.value_and_grad(loss,has_aux=True)(train.params)
        return train.apply_gradients(grads=gradient),loss_value,rmse
    def save_checkpoint(name,step):atomic_bytes(root/name,serialization.to_bytes(dict(train=train,update=jnp.array(step),key=key)))
    def validate(step,loss_value,rmse):
        nonlocal best_score
        status('evaluating');report,rollout=evaluate(env,train,2026,16,representative_episode=0)
        rollout.update(checkpoint_steps=step*4096,checkpoint_update=step)
        score=(report['eval_success_rate'],report['eval_mean_gates'],-report['eval_lap_s'] if report['eval_lap_s'] is not None else -1e6)
        record=dict(report,update=step,steps=step*4096,imitation_loss=float(loss_value) if step else None,motor_rmse_mN=float(rmse) if step else None,
                    dataset_samples=len(observations),environment_transitions=environment_transitions)
        records.append(record);write_json(root/'metrics.json',records);write_json(root/'latest_rollout.json',rollout)
        save_checkpoint('latest.msgpack',step)
        if best_score is None or score>best_score:
            best_score=score;save_checkpoint('best.msgpack',step);write_json(root/'best_rollout.json',rollout)
            write_json(root/'best.json',dict(update=step,steps=step*4096,report=report,selected_origin='imitation' if step else 'baseline_initialization'))
        best=json.loads((root/'best.json').read_text())['report']
        run.update(latest_validation=report,best_lap_s=best['eval_lap_s'],latest_motor_rmse_mN=float(rmse),
                   lap_improvement_percent=100*(run['baseline_lap_s']-best['eval_lap_s'])/run['baseline_lap_s'] if best['eval_lap_s'] else 0.)
        print('IL update',step,'motor RMSE',float(rmse),'mN; full laps',report['eval_success_rate'],'lap',report['eval_lap_s'],flush=True)
    write_json(root/'comparison.json',dict(baseline='artifacts/initial.msgpack',label='Frozen baseline vs imitation policy',reference_degree=5))
    validate(0,0.,0.)
    gather(0,1.);round_size=max(1,args.updates//4)
    try:
        for step in range(1,args.updates+1):
            if step>1 and (step-1)%round_size==0:gather((step-1)//round_size,max(0.,1-(step-1)/args.updates))
            key,batch_key=jax.random.split(key);indices=np.asarray(jax.random.randint(batch_key,(4096,),0,len(observations)))
            train,loss_value,rmse=learn(train,jnp.asarray(observations[indices]),jnp.asarray(targets[indices]))
            run.update(update=step,steps=step*4096)
            if step%250==0 or step==args.updates:validate(step,loss_value,rmse)
            status('training')
        selected=serialization.msgpack_restore((root/'best.msgpack').read_bytes())
        policy=train.replace(params=serialization.from_state_dict(train.params,selected['train']['params']))
        status('testing');test,rollout=evaluate(env,policy,2081,100,representative_episode=0)
        base_test,_=evaluate(env,baseline,2081,100,representative_episode=0)
        write_json(root/'test_report.json',test);write_json(root/'test_rollout.json',rollout);write_json(root/'baseline_test_report.json',base_test)
        write_json(root/'mesh_diagnostic.json',mesh_check(env,rollout));run['independent_test']=test
        status('complete' if test['eval_success_rate']==1. else 'budget_exhausted')
    except KeyboardInterrupt:status('interrupted')


if __name__=='__main__':main()
