"""Independent intention-to-treat comparison of single and multiple disturbances."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from motor_il.disturbances import Flight, schedule
from motor_il.disturbance_train import setup, Demonstrator, DisturbedEnvironment, IL, PPO
from motor_il.midflight_audit import load_expert, expert_command
from motor_il.robustness_audit import ReserveEnvironment
from motor_ppo.ppo import initialize
from motor_ppo.train import write_json


CASES = ("lateral", "vertical", "angular", "gust", "multiple")


def build_run(env, apply, batch=250):
    @jax.jit
    def run(params,key):
        reset,events,legs,sizes,durations,signs=jax.random.split(key,6)
        # All groups receive the same uncertainty distribution and fixed delay.
        s=ReserveEnvironment._reset(env,reset,batch)
        kind=jnp.arange(batch)%len(CASES)
        plan=schedule(events,jnp.full(batch,4))
        leg=jax.random.randint(legs,(batch,),0,6)
        single=plan.at[:,:,0].set(-100)
        lower=jnp.array([.05,.05,.1,.5,0.])[kind]
        width=jnp.array([.15,.1,.3,1.5,0.])[kind]
        amount=(lower+width*jax.random.uniform(sizes,(batch,)))*jax.random.rademacher(signs,(batch,))
        length=jnp.where(kind==3,jax.random.randint(durations,(batch,),5,21),1)
        # Start times and rotation axes have the same distribution as training.
        event=jnp.stack((jax.random.randint(jax.random.fold_in(events,80),(batch,),10,36),
                         kind,amount,length,plan[jnp.arange(batch),leg,4]),axis=1)
        single=single.at[jnp.arange(batch),leg].set(event)
        s=Flight(**vars(s.replace(delay=jnp.ones_like(s.delay))),
                 schedule=jnp.where((kind==4)[:,None,None],plan,single),
                 age=jnp.zeros(batch,jnp.int32),level=jnp.ones(batch))

        def step(carry):
            i,s,done,ok,count,lap=carry
            u=(expert_command(env,s,params) if apply is None else
               apply({"params":params},env._observe(s))[0])
            after,info=env._advance(s,u)
            fired=info["disturbed"] & ~done & (s.age==s.schedule[
                jnp.arange(batch),jnp.clip(s.gate-1,0,5),0])
            return (i+1,after,done|info["done"],ok|(~done & info["success"]),
                    count+fired,jnp.where(done,lap,info["lap_time"]))
        mask=jnp.zeros(batch,bool)
        return jax.lax.while_loop(lambda c: (c[0]<env.horizon)&~jnp.all(c[2]),step,
            (0,s,mask,mask,jnp.zeros(batch,jnp.int32),s.lap_time))[3:]
    return run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-ppo",action="store_true",help="Wait for the final PPO selection before loading its weights")
    parser.add_argument("--trained",action="store_true",help="Use local candidates in outputs/disturbance")
    args = parser.parse_args()
    if args.wait_ppo and not args.trained:
        parser.error("--wait-ppo requires --trained")
    settings,config=setup()
    actor=initialize(settings,jax.random.PRNGKey(0))
    neural=build_run(DisturbedEnvironment(settings,config,nominal_fraction=0.),actor.apply_fn)
    expert=build_run(Demonstrator(settings,config,nominal_fraction=0.),None)
    out=Path("outputs/rpm_audit/mixed")
    if args.trained:
        out=out/"trained"
    out.mkdir(exist_ok=True,parents=True)
    seeds=[912411,912412,912413,912414]
    for label,path in (("tvlqr",Path("artifacts/tvlqr.npz")),("original",Path("artifacts/rpm_imitation.msgpack")),
                       ("imitation",IL),("ppo",PPO)):
        if label=="ppo" and args.wait_ppo:
            metrics=Path("outputs/disturbance/ppo.json")
            for _ in range(120):
                if metrics.exists() and json.loads(metrics.read_text())[-1]["step"]==96:
                    break
                time.sleep(5)
            else:
                raise TimeoutError("PPO validation has not completed")
        if label in ("imitation","ppo") and not args.trained:
            path=Path("artifacts")/path.name
        weights=path.read_bytes()
        if label=="tvlqr":
            params,run=load_expert(),expert
        else:
            params=serialization.from_state_dict(actor.params,serialization.msgpack_restore(weights)["train"]["params"])
            run=neural
        results=[jax.device_get(run(params,jax.random.PRNGKey(seed))) for seed in seeds]
        ok,count,lap=[np.concatenate(values) for values in zip(*results)]
        report=dict(seeds=seeds,sha256=hashlib.sha256(weights).hexdigest(),cases={})
        for i,name in enumerate(CASES):
            group=np.arange(len(ok))%len(CASES)==i
            completed=group & ok
            report["cases"][name]=dict(assigned=int(group.sum()),completed=int(completed.sum()),
                exposed=int((group & (count>0)).sum()),multiple=int((group & (count>1)).sum()),
                mean_s=float(lap[completed].mean()) if completed.any() else None)
        write_json(out/(label+".json"),report)
        print(label,[r["completed"] for r in report["cases"].values()],flush=True)


if __name__=="__main__":
    main()
