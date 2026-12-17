"""Search full-motor quintic tracking demonstrations; reject every failed lap."""
import json
from pathlib import Path
import itertools
import numpy as np
import yaml
import jax
import jax.numpy as jnp
from motor_ppo.environment import MotorEnvironment
from motor_il.expert import reference,pack_references,build_rollout


def main():
    root=Path('outputs/motor_imitation');root.mkdir(parents=True,exist_ok=True)
    if (root/'best.msgpack').exists():raise FileExistsError('Refusing to change an expert reference belonging to a trained experiment')
    saved=yaml.safe_load(Path('artifacts/initial.yaml').read_text())
    settings=dict(saved['ppo'],race_random_start_probability=0.,terminate_on_missed_gate=False,
                  reset_velocity_std=0.,reset_attitude_std_rad=0.)
    env=MotorEnvironment(settings,saved['model'])
    profiles=[dict(scale=s,blend=b,kp=k,rate_tau=t) for s,b,k,t in itertools.product([1.2,1.3,1.4,1.5],[.5,.75],[6.,10.,14.],[.035,.06])]
    refs=[reference(env,p['scale'],p['blend']) for p in profiles];arrays,durations=pack_references(refs)
    run=build_rollout(env,arrays,durations,jnp.asarray([p['kp'] for p in profiles]),jnp.asarray([p['rate_tau'] for p in profiles]))
    final,data=jax.device_get(run(jax.random.PRNGKey(3001)))
    state,alive,success,clearance=final;obs,command,physical,gates,active,actual,error=data
    report=[]
    for i,p in enumerate(profiles):
        item=dict(p,success=bool(success[i]),lap_s=float(state.lap_time[i]) if success[i] else None,
                  gates=int(state.gate[i]),minimum_clearance_m=float(clearance[i]),
                  maximum_tracking_error_m=float(np.max(error[:,i][active[:,i]])),stop_time_s=float(state.steps[i]*env.dt),
                  final_speed=float(np.linalg.norm(state.physical[i,3:6])),final_rates=state.physical[i,10:13].tolist(),
                  final_thrust=float(np.sum(env.kf*(state.physical[i,13:17]*2*np.pi/60)**2)))
        report.append(item);print(item,flush=True)
    (root/'expert_search.json').write_text(json.dumps(report,indent=2))
    valid=[i for i in range(len(profiles)) if success[i]]
    if not valid:raise RuntimeError('No valid motor-level demonstration; search report saved. Imitation training must not run.')
    best=min(valid,key=lambda i:state.lap_time[i]);selected=dict(profiles[best],reference={k:v for k,v in refs[best].items() if k!='data'})
    (root/'expert_profile.json').write_text(json.dumps(selected,indent=2))
    print('Selected nominal motor expert',selected['scale'],float(state.lap_time[best]),flush=True)


if __name__=='__main__':main()
