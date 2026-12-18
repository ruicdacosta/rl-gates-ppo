"""Full-lap TVLQR distillation and parallel PPO, separate from the speed run."""
import argparse
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from flax import serialization

from motor_il.disturbances import DisturbedEnvironment
from motor_il.midflight_audit import build, expert_command, load_expert
from motor_il.robustness_audit import ReserveEnvironment
from motor_il.rpm_train import build_learn
from motor_ppo.environment import load_settings
from motor_ppo.ppo import initialize, build_update
from motor_ppo.train import atomic_bytes, write_json


ROOT = Path("outputs/disturbance")
IL = Path("artifacts/disturbance_imitation.msgpack")
PPO = Path("artifacts/disturbance_ppo.msgpack")


class Demonstrator(DisturbedEnvironment):
    def policy_command(self,s,latent):
        return latent


def setup():
    settings,config=load_settings("config/ppo_after_imitation.yaml")
    ranges=yaml.safe_load(Path("config/ppo_robustness.yaml").read_text())["randomization"]
    ranges["observation_delay_ms"]=[0,10]
    settings.update(observe_rpm=True,actor_width=128,predict_delay=True,protect_motor_transient=True,
                    robustness_randomization=ranges,terminate_on_missed_gate=False,
                    race_random_start_probability=0.,num_envs=128,rollout_steps=64,
                    critic_warmup_updates=8,learning_rate=3e-6,potential_reference_lap_s=4.083)
    return settings,config


def collect(env,expert,n=256):
    @jax.jit
    def run(key):
        s=env._reset(key,n)
        def step(carry,_):
            s,done,ok=carry
            u=expert_command(env,s,expert)
            after,info=env._advance(s,u)
            return (after,done|info["done"],ok|(~done & info["success"])),(
                env._observe(s),u,~done,info["disturbed"],s.gate)
        mask=jnp.zeros(n,bool)
        (_,_,ok),data=jax.lax.scan(step,(s,mask,mask),None,length=len(expert[0])+10)
        return ok,data
    return run


def demonstrations(settings,config):
    env=Demonstrator(settings,config,strength=1.,nominal_fraction=0.)
    run=collect(env,load_expert())
    batches=[]
    counts=[]
    for seed in range(73101,73105):
        ok,(obs,u,live,event,gate)=jax.device_get(run(jax.random.PRNGKey(seed)))
        # Upweight the 300 ms following an event. Preserve undisturbed examples.
        ticks=np.arange(len(obs))[:,None]
        recent=ticks-np.maximum.accumulate(np.where(event,ticks,-100),axis=0)<30
        valid=live & ok[None,:]
        batches.append((obs[valid],u[valid],recent[valid],gate[valid]))
        counts.append(dict(seed=seed,completed=int(ok.sum()),disturbed_successes=int((ok & (event & live).any(0)).sum())))
        print("expert",counts[-1],flush=True)
    x,y,recent,gate=[np.concatenate(a) for a in zip(*batches)]
    np.savez(ROOT/"examples.npz",x=x,y=y,recent=recent,gate=gate)
    write_json(ROOT/"examples.json",dict(batches=counts,samples=len(x),recent=int(recent.sum()),
                recent_by_gate=np.bincount(gate[recent],minlength=8).tolist()))


def restore(train,path):
    raw=serialization.msgpack_restore(path.read_bytes())
    return train.replace(params=jax.tree.map(jnp.asarray,serialization.from_state_dict(train.params,raw["train"]["params"])))


def save(train,path,iteration):
    atomic_bytes(path,serialization.to_bytes(dict(train=dict(params=train.params),update=iteration)))


def validator(settings,config,apply):
    env=ReserveEnvironment(settings,config,strength=1.,nominal_fraction=0.)
    run=build(env,apply,192)
    ids=jnp.arange(192)
    legs=jnp.where(ids<48,-1,1+ids%6)
    size=jnp.where(ids<120,.1,.2)
    def score(train,step):
        flags,ok,gate,lap,clear,hit=jax.device_get(run(train.params,jax.random.PRNGKey(73110),legs,size))
        clean=int(ok[:48].sum())
        record=dict(step=step,clean=clean,small=int(ok[48:120].sum()),large=int(ok[120:].sum()),
                    completed=int(ok.sum()),mean_s=float(lap[ok].mean()) if ok.any() else None)
        print("validation",record,flush=True)
        return (clean>=47,int(ok.sum()),clean,-(record["mean_s"] or 99)),record
    return score


def imitate(settings,config):
    env=ReserveEnvironment(settings,config,strength=1.,nominal_fraction=0.)
    train=restore(initialize(dict(settings,learning_rate=1.e-7),jax.random.PRNGKey(73111)),
                  Path("artifacts/rpm_imitation.msgpack"))
    learn=build_learn(env)
    validate=validator(settings,config,train.apply_fn)
    rng=np.random.default_rng(73112)
    with np.load(ROOT/"examples.npz") as data:
        x,y,recent=data["x"],data["y"],np.flatnonzero(data["recent"])
    records=[]
    best=None
    # Preserve the frozen actor on routine flight states. Teach the expert
    # correction only after a push, avoiding systematic time-tracking bias.
    @jax.jit
    def anchor(obs):
        return env.command(train.apply_fn({"params":train.params},obs)[0])
    frozen=np.concatenate([np.asarray(anchor(chunk)) for chunk in np.array_split(x,64)])
    routine=np.setdiff1d(np.arange(len(x)),recent)
    for step in (0,25,75,150,300):
        if step:
            count=step-records[-1]["step"]
            pushed=rng.choice(recent,(count,128))
            stable=rng.choice(routine,(count,384))
            train,loss=learn(train,np.concatenate((x[pushed],x[stable]),axis=1),
                             np.concatenate((y[pushed],frozen[stable]),axis=1))
            if not np.isfinite(np.asarray(loss)).all():
                raise ValueError("Nonfinite cloning loss")
        score,row=validate(train,step)
        records.append(row)
        if step and (best is None or score>best):
            best=score
            save(train,IL,step)
        write_json(ROOT/"imitation.json",records)


def fine_tune(settings, config):
    env=DisturbedEnvironment(settings,config,strength=1.,nominal_fraction=0.)
    train=restore(initialize(settings,jax.random.PRNGKey(73120)),IL)
    update=build_update(env,settings)
    validate=validator(settings,config,train.apply_fn)
    state=env.reset(jax.random.PRNGKey(73121),settings["num_envs"])
    obs=env.observe(state)
    key=jax.random.PRNGKey(73122)
    best=None
    records=[]
    metrics=[]
    level=.5
    for step in range(1,97):
        state=state.replace(level=jnp.full_like(state.level,level))
        train,state,obs,key,report=update(train,state,obs,key,jnp.array(step))
        row={k:float(v) for k,v in jax.device_get(report).items()}
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Nonfinite PPO diagnostics")
        metrics.append(dict(step=step,strength=level,**row))
        if step%8==0:
            print("PPO",step,"/ 96",level,flush=True)
            write_json(ROOT/"training.json",metrics)
        if step%24==0:
            score,result=validate(train,step)
            records.append(dict(strength=level,**result))
            if best is None or score>best:
                best=score
                save(train,PPO,step)
            if result["clean"]>=47 and result["small"]>=54:
                level=min(1.,level+.25)
            write_json(ROOT/"ppo.json",records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["all","il","ppo","reuse"],default="all")
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    settings,config=setup()
    if args.stage in ("all","il"):
        demonstrations(settings,config)
    if args.stage in ("all","il","reuse"):
        imitate(settings,config)
    if args.stage in ("all","ppo","reuse"):
        fine_tune(settings,config)
