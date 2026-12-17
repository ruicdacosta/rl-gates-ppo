"""Matched 100-episode three-policy replay, refreshed from validated checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from datetime import datetime,timezone
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.robustness import RobustEnvironment
from motor_ppo.ppo import initialize
from motor_ppo.train import write_json,atomic_bytes
from motor_ppo.robust_train import read_source_status


def read_checkpoint(path):
    for attempt in range(20):
        try:return path.read_bytes()
        except PermissionError:
            if attempt==19:raise
            time.sleep(.1)


def build_replay(env,episodes=100,stride=4):
    template=initialize(env.settings,jax.random.PRNGKey(0))
    @jax.jit
    def replay(params,key):
        state=env.reset(key,episodes)
        initial=state
        def step(carry,tick):
            state,status,crossings,reasons=carry
            def fly(state):
                mean,_,_=template.apply_fn({'params':params},env.observe(state))
                after,info=env.advance(state,mean)
                return after,info['done'],info['success'],info['gate_crossing_times'],info['failure_flags']
            after,done,success,events,flags=jax.lax.cond(jnp.any(status==0),fly,
                lambda s:(s,jnp.zeros(episodes,bool),jnp.zeros(episodes,bool),jnp.full((episodes,len(env.centres)),-1.),jnp.zeros(episodes,jnp.int32)),state)
            active=status==0
            after=jax.tree.map(lambda a,b:jnp.where(active.reshape((-1,)+(1,)*(a.ndim-1)),a,b),after,state)
            crossings=jnp.where(active[:,None]&(events>=0),events,crossings)
            reasons=jnp.where(active&done,flags,reasons)
            status=jnp.where(active&done,jnp.where(success,1,2),status)
            return (after,status,crossings,reasons),(after.physical,after.gate,status)
        (last,final,crossings,reasons),(physical,gates,status)=jax.lax.scan(step,
            (state,jnp.zeros(episodes,jnp.int32),jnp.full((episodes,len(env.centres)),-1.),jnp.zeros(episodes,jnp.int32)),jnp.arange(env.horizon))
        physical=jnp.concatenate((initial.physical[None],physical),axis=0)[::stride]
        gates=jnp.concatenate((initial.gate[None],gates),axis=0)[::stride]
        status=jnp.concatenate((jnp.zeros((1,episodes),jnp.int32),status),axis=0)[::stride]
        return physical,gates,status,final,crossings,reasons,last.lap_time
    return replay,template


def make_data(replay,template,contents,seed):
    raw=serialization.msgpack_restore(contents)
    params=serialization.from_state_dict(template.params,raw['train']['params'])
    physical,gates,status,final,crossings,reasons,laps=jax.device_get(replay(jax.tree.map(jnp.asarray,params),jax.random.PRNGKey(seed)))
    finished=np.flatnonzero(np.all(status!=0,axis=1));end=int(finished[0])+1 if len(finished) else len(status)
    successful=final==1
    return dict(checkpoint_update=int(raw['update']),checkpoint_sha256=hashlib.sha256(contents).hexdigest(),
                position=np.round(physical[:end,:,:3],4).tolist(),quaternion=np.round(physical[:end,:,6:10],5).tolist(),
                speed=np.round(np.linalg.norm(physical[:end,:,3:6],axis=-1),3).tolist(),
                gates=gates[:end].tolist(),status=status[:end].tolist(),
                gate_times_s=[[float(t) if t>=0 else None for t in row] for row in crossings],
                failure_flags=reasons.tolist(),final_status=final.tolist(),completed=int(successful.sum()),
                mean_lap_s=float(laps[successful].mean()) if successful.any() else None,
                lap_times_s=[float(t) if ok else None for t,ok in zip(laps,successful)])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('outputs/ppo_robustness'))
    parser.add_argument('--interval',type=float,default=120)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv);run=args.run
    frozen=json.loads((run/'frozen_policies.json').read_text())
    contents={label:Path(entry['path']).read_bytes() for label,entry in frozen.items()}
    for label,entry in frozen.items():
        if hashlib.sha256(contents[label]).hexdigest()!=entry['sha256']:raise ValueError('Frozen policy hash mismatch')
    configuration=None;episodes=100;stride=4
    while True:
        incoming=read_checkpoint(run/'configuration.yaml')
        if incoming!=configuration:
            configuration=incoming;snapshot=yaml.safe_load(incoming);settings=snapshot['ppo']
            environments={'randomized':RobustEnvironment(settings,snapshot['model'],strength=1.,nominal_fraction=0.),
                          'nominal':MotorEnvironment(settings,snapshot['model'])}
            seed=settings['evaluation_seed']
            functions={condition:build_replay(env,episodes,stride) for condition,env in environments.items()}
            baseline={};cache={};signatures={}
            for condition,(replay,template) in functions.items():
                baseline[condition]={}
                for label in ('imitation','nominal_ppo'):
                    write_json(run/'three_export_status.json',dict(status='exporting',condition=condition,policy=label,noise_multiplier=settings.get('noise_multiplier',1.)))
                    baseline[condition][label]=make_data(replay,template,contents[label],seed)
                    print(condition,label,baseline[condition][label]['completed'],'/100',flush=True)
        for choice,path in [('latest',run/'latest_policy.msgpack'),('best',run/'best.msgpack')]:
            checkpoint=read_checkpoint(path);sha=hashlib.sha256(checkpoint).hexdigest()
            if signatures.get(choice)==sha:continue
            for condition,(replay,template) in functions.items():
                key=(condition,sha)
                if key not in cache:cache[key]=make_data(replay,template,checkpoint,seed)
                policies={**baseline[condition],'robust_ppo':cache[key]}
                env=environments[condition]
                data=dict(generated_at=datetime.now(timezone.utc).isoformat(),episodes=episodes,seed=seed,
                          condition=condition,selection=choice,frame_dt=env.dt*stride,
                          noise_multiplier=settings.get('noise_multiplier',1.),
                          checkpoint_sha256=sha,randomization=settings['robustness_randomization'] if condition=='randomized' else {},
                          policies=policies,labels=dict(imitation='Frozen imitation',nominal_ppo='Performance PPO',robust_ppo='Robustness PPO'),
                          scene=dict(collision_radius_m=env.radius,gates=[dict(id=g.id,centre=g.c.tolist(),rotation=g.R.tolist(),width=g.w,height=g.h) for g in env.environment.gates],
                                     boxes=[dict(centre=b.c.tolist(),rotation=b.R.tolist(),half=b.half.tolist()) for b in env.environment.boxes]),
                          note='100 matched validation cases per policy; mean actions, same episode parameters and observation noise for each case. Not independent-test results or live optimizer states. Gate times use 1 ms checks and interpolated crossings.')
                atomic_bytes(run/('three_'+condition+'_'+choice+'.json'),json.dumps(data,separators=(',',':'),allow_nan=False).encode())
                print(condition,choice,'update',policies['robust_ppo']['checkpoint_update'],
                      [policies[label]['completed'] for label in ('imitation','nominal_ppo','robust_ppo')],flush=True)
            signatures[choice]=sha
        write_json(run/'three_export_status.json',dict(status='ready',updated_at=datetime.now(timezone.utc).isoformat()))
        keep=set(signatures.values());cache={key:value for key,value in cache.items() if key[1] in keep}
        status=read_source_status(run/'status.json')
        if args.once or status.get('status') in ('complete','budget_exhausted','failed','interrupted'):break
        time.sleep(max(5,args.interval))


if __name__=='__main__':main()
