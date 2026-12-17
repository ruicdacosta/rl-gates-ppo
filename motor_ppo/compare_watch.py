"""Export paired official-start evaluations of a frozen reference and trained NN."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from datetime import datetime,timezone
import yaml
import jax
import jax.numpy as jnp
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.ppo import initialize
from motor_ppo.evaluation import evaluate
from motor_ppo.train import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('outputs/motor_imitation'))
    parser.add_argument('--interval',type=float,default=120.)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args();saved=yaml.safe_load((args.run/'configuration.yaml').read_text())
    labels=json.loads((args.run/'comparison.json').read_text()) if (args.run/'comparison.json').exists() else {}
    settings=dict(saved['ppo'],race_random_start_probability=0.,terminate_on_missed_gate=False)
    env=MotorEnvironment(settings,saved['model']);template=initialize(settings,jax.random.PRNGKey(0))
    baseline_path=Path(saved['model']['project_root'])/settings['reference_checkpoint']
    manifest=baseline_path.parent/'manifest.json'
    if manifest.exists():
        frozen_sha=json.loads(manifest.read_text())['checkpoint_sha256']
    else:
        frozen_sha=json.loads((args.run/'speed_reference.json').read_text())['checkpoint_sha256']
    def replay(contents):
        raw=serialization.msgpack_restore(contents)
        params=serialization.from_state_dict(template.params,raw['train']['params'])
        train=template.replace(params=jax.tree.map(jnp.asarray,params))
        report,rollout=evaluate(env,train,2071,16,representative_episode=0)
        rollout.pop('physics_position_m',None)
        return report,rollout,int(raw['update'])
    contents=baseline_path.read_bytes()
    if hashlib.sha256(contents).hexdigest()!=frozen_sha:raise ValueError('Frozen baseline weights were modified')
    _,baseline,baseline_update=replay(contents)
    cache={frozen_sha:(baseline['report'],baseline,baseline_update)}
    signatures={}
    while True:
        for choice in ('best','latest'):
            contents=(args.run/(choice+'.msgpack')).read_bytes();sha=hashlib.sha256(contents).hexdigest()
            if signatures.get(choice)==sha:continue
            if sha not in cache:cache={frozen_sha:cache[frozen_sha],sha:replay(contents)}
            report,rollout,update=cache[sha]
            write_json(args.run/('paired_'+choice+'.json'),dict(generated_at=datetime.now(timezone.utc).isoformat(),
                 baseline=baseline,learner=rollout,scene=baseline['scene'],policy_dt=env.dt,
                 evaluation_seed=2071,evaluation_episodes=16,representative_episode=0,
                 baseline_checkpoint_update=baseline_update,learner_checkpoint_update=update,
                 baseline_checkpoint_sha256=frozen_sha,learner_checkpoint_sha256=sha,
                 selection=choice,baseline_label=labels.get('baseline_label','Frozen baseline'),
                          learner_label=labels.get('learner_label','Imitation policy'),
                          controls_url=labels.get('controls_url','quintic_motor_controls.csv'),
                 description='Both policies use the same full motor model, official starts, initial samples and fixed episode index. No expert assistance during learner evaluation.'))
            signatures[choice]=sha
            print('Paired',choice,'imitation update',update,'full-start success',report['eval_success_rate'],'mean lap',report['eval_lap_s'],flush=True)
        state=json.loads((args.run/'status.json').read_text()) if (args.run/'status.json').exists() else {'status':'preparing'}
        if args.once or state['status'] in ('complete','budget_exhausted','interrupted','failed'):break
        time.sleep(max(5.,args.interval))


if __name__=='__main__':main()
