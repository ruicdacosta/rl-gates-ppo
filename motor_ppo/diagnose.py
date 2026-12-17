"""Compare deterministic validation with the stochastic policy used by PPO."""
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
import jax
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.ppo import initialize
from motor_ppo.evaluation import evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('outputs/ppo_speed'))
    parser.add_argument('--episodes',type=int,default=32)
    args=parser.parse_args()
    saved=yaml.safe_load((args.run/'configuration.yaml').read_text())
    settings=dict(saved['ppo'],race_random_start_probability=0.,terminate_on_missed_gate=False)
    env=MotorEnvironment(settings,saved['model'])
    template=initialize(settings,jax.random.PRNGKey(0))
    reports={}
    for checkpoint,noise in [('best',0.),('best',1.),('best',.25),('latest',0.),('latest',1.)]:
        raw=serialization.msgpack_restore((args.run/f'{checkpoint}.msgpack').read_bytes())
        train=template.replace(params=serialization.from_state_dict(template.params,raw['train']['params']))
        label=f'{checkpoint}_noise_{noise:g}'
        report,_=evaluate(env,train,2031,args.episodes,action_noise_scale=noise)
        report.update(checkpoint_update=int(raw['update']),latent_std=np.exp(np.clip(np.array(train.params['log_std']),-5,1)).tolist())
        reports[label]=report
        path=args.run/'training_diagnostic.json';temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(reports,indent=2));temporary.replace(path)
        print(label,'success',report['eval_success_rate'],'lap',report['eval_lap_s'],
              'return',report['eval_mean_return'],'value bias',report['initial_value_return_bias'],flush=True)


if __name__=='__main__':main()
