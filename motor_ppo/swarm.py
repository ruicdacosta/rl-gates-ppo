"""Export 128 independent, synchronized episodes for the browser swarm viewer.

This is a checkpoint replay, not a stream of the optimizer's asynchronous worlds.
Only the baseline and newest selected-policy exports are kept.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from datetime import datetime, timezone
import numpy as np
import yaml
import jax
import jax.numpy as jnp
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.ppo import initialize


def build_rollout(env, episodes=128, noise=1., stride=4):
    if env.horizon%stride:raise ValueError('Replay stride must divide the episode horizon')
    @jax.jit
    def rollout(params,key):
        state=env.reset(key,episodes)
        initial=state
        status=jnp.zeros(episodes,dtype=jnp.int32)
        def step(carry,tick):
            state,status=carry
            def advance(state):
                mean,log_std,_=template.apply_fn({'params':params},env.observe(state))
                latent=mean+noise*env.settings.get('action_noise_scale',1.)*jnp.exp(log_std)*jax.random.normal(jax.random.fold_in(key,tick+1),mean.shape)
                after,info=env.advance(state,latent)
                return after,info['done'],info['success']
            after,done,success=jax.lax.cond(jnp.any(status==0),advance,
                lambda state:(state,jnp.zeros(episodes,bool),jnp.zeros(episodes,bool)),state)
            after=jax.tree.map(lambda a,b:jnp.where((status==0).reshape((-1,)+(1,)*(a.ndim-1)),a,b),after,state)
            status=jnp.where((status==0)&done,jnp.where(success,1,2),status)
            return (after,status),(after.physical,after.gate,status)
        (_,final_status),(physical,gate,status)=jax.lax.scan(step,(state,status),jnp.arange(env.horizon))
        physical=jnp.concatenate((initial.physical[None],physical),axis=0)[::stride]
        gate=jnp.concatenate((initial.gate[None],gate),axis=0)[::stride]
        status=jnp.concatenate((jnp.zeros((1,episodes),dtype=jnp.int32),status),axis=0)[::stride]
        return physical,gate,status,final_status
    template=initialize(env.settings,jax.random.PRNGKey(0))
    return rollout,template


def export(env,run,rollout,template,checkpoint,seed,filename,noise,episodes,stride,shift=0.):
    contents=checkpoint.read_bytes()  # A single atomic snapshot, even during training.
    raw=serialization.msgpack_restore(contents)
    params=serialization.from_state_dict(template.params,raw['train']['params'])
    params=jax.tree.map(jnp.asarray,params)
    if shift:params['log_std']=params['log_std']+shift
    physical,gates,status,final_status=jax.device_get(rollout(params,jax.random.PRNGKey(seed)))
    finished=np.flatnonzero(np.all(status!=0,axis=1))
    end=int(finished[0])+1 if len(finished) else len(status)
    physical,gates,status=physical[:end],gates[:end],status[:end]
    data=dict(format_version=1,generated_at=datetime.now(timezone.utc).isoformat(),
              description='Frozen-checkpoint replay of independent full-start episodes; not live optimizer states',
              episodes=episodes,seed=seed,action_noise_scale=noise,frame_dt=env.dt*stride,
              checkpoint_update=int(raw['update']),checkpoint_sha256=hashlib.sha256(contents).hexdigest(),
              position=np.round(physical[:,:,:3],4).tolist(),quaternion=np.round(physical[:,:,6:10],5).tolist(),
              speed=np.round(np.linalg.norm(physical[:,:,3:6],axis=-1),3).tolist(),
              gates=gates.tolist(),status=status.tolist(),status_codes={'flying':0,'completed':1,'failed':2},
              success_rate=float(np.mean(final_status==1)),
              scene=dict(gates=[dict(id=g.id,centre=g.c.tolist(),rotation=g.R.tolist(),width=g.w,height=g.h)
                                for g in env.environment.gates]))
    path=run/filename; temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,separators=(',',':')));temporary.replace(path)
    print(f'{filename}: update {data["checkpoint_update"]}, {np.sum(final_status==1)}/{episodes} completed, {end} frames',flush=True)
    return data['checkpoint_update']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('outputs/ppo_after_imitation'))
    parser.add_argument('--episodes',type=int,default=128)
    parser.add_argument('--noise',type=float,default=1.,help='1 = actual training action noise; 0 = mean actions')
    parser.add_argument('--interval',type=float,default=120.)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    if args.episodes<1 or args.noise<0:parser.error('episodes must be positive and noise nonnegative')
    saved=yaml.safe_load((args.run/'configuration.yaml').read_text())
    settings=dict(saved['ppo'],race_random_start_probability=0.,terminate_on_missed_gate=False)
    env=MotorEnvironment(settings,saved['model'])
    stride=4;seed=2033
    rollout,template=build_rollout(env,args.episodes,args.noise,stride)
    reference=Path(__file__).resolve().parents[1]/settings['reference_checkpoint']
    export(env,args.run,rollout,template,reference,seed,'swarm_baseline.json',args.noise,args.episodes,stride,
           shift=0. if (reference.parent/'manifest.json').exists() else settings.get('log_std_shift',0.))
    last=-1
    while True:
        try:
            best=json.loads((args.run/'best.json').read_text())
            if best['update']!=last:
                last=export(env,args.run,rollout,template,args.run/'best.msgpack',seed,'swarm_best.json',
                            args.noise,args.episodes,stride)
            state=json.loads((args.run/'status.json').read_text())
            if not args.watch or state['status'] in ('complete','budget_exhausted','failed','interrupted'):break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(max(5.,args.interval))


if __name__=='__main__':main()
