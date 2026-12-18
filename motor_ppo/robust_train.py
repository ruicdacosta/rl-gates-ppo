"""Queued robustness PPO, preserving imitation and nominal PPO for paired tests.

python -m motor_ppo.robust_train --config config/ppo_robustness.yaml
Waits for the nominal run's successful completion, including its final tests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from datetime import datetime, timezone
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from flax import serialization
from motor_ppo.environment import MotorEnvironment
from motor_ppo.robustness import RobustEnvironment
from motor_ppo.ppo import initialize, build_update
from motor_ppo.evaluation import evaluate
from motor_ppo.train import atomic_bytes, write_json
from motor_ppo.curriculum import scaled_ranges,meets_target,next_level,can_promote


def selection_score(nominal, randomized, floor=.97):
    """Speed wins within the reliability-eligible set; never hide failures."""
    success=min(nominal['eval_success_rate'],randomized['eval_success_rate'])
    lap=randomized['eval_lap_s']
    eligible=success>=floor and lap is not None and nominal['eval_lap_s'] is not None
    return (int(eligible), -lap if eligible else success,
            -nominal['eval_lap_s'] if nominal['eval_lap_s'] is not None else -float('inf'))


def source_ready(status):
    return status.get('status')=='complete' and status.get('update',0)>=status.get('planned_updates',1)


def read_source_status(path):
    # Windows readers can briefly lose access while the trainer replaces JSON.
    # A missing snapshot means wait for the next poll, never a failed handoff.
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        return {}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('config/ppo_robustness.yaml'))
    parser.add_argument('--retune',action='store_true',help='Continue latest network and optimizer with changed ranges; reset worlds and validation history')
    parser.add_argument('--resume',action='store_true',help='Restore interrupted training with the same plan and worlds')
    args=parser.parse_args(argv)
    if args.resume and args.retune:
        parser.error('Choose either --resume or --retune')
    plan=yaml.safe_load(args.config.read_text())
    adaptive=plan.get('adaptive_curriculum')
    if adaptive and (plan['evaluation_episodes']!=100 or not 0<plan['minimum_validation_success']<=1.):
        raise ValueError('Adaptive noise increases require 100-case validation and a success floor in (0,1]')
    if not adaptive:
        endpoints=[stage['until'] for stage in plan['stages']]
        if endpoints!=sorted(set(endpoints)) or endpoints[-1]!=plan['updates']:
            raise ValueError('Stage boundaries must increase and end at the update budget')
    source=Path(plan['source_run']); output=Path(plan['output'])
    output.mkdir(exist_ok=True,parents=True)
    if args.resume and json.loads((output/'robustness_plan.json').read_text())!=plan:
        raise ValueError('Resume requires the unchanged training plan')
    continuation=serialization.msgpack_restore((output/'latest.msgpack').read_bytes()) if args.retune or args.resume else None
    if (output/'latest.msgpack').exists() and continuation is None:
        raise RuntimeError('Existing robustness training found; refusing to overwrite it')
    run=dict(status='waiting',pid=os.getpid(),update=0,planned_updates=plan['updates'],
             source_run=str(source),num_envs=plan.get('num_envs',128),phase='robustness',steps=0,
             randomization=plan['randomization'],nominal_fraction=plan['nominal_fraction'],
             selection_rule=f"Both nominal and randomized validation >={plan['minimum_validation_success']:.0%}; then minimize randomized mean successful-lap time",
             note='Waiting for nominal PPO to finish and complete its independent tests.')
    def status(phase,**values):
        run.update(values,status=phase,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',run)
    status('waiting')
    try:
        while True:
            previous=read_source_status(source/'status.json')
            if source_ready(previous):break
            if previous.get('status') in ('failed','interrupted','budget_exhausted'):
                raise RuntimeError('Nominal run did not finish successfully; robustness was not started')
            status('waiting',source_update=previous.get('update'),source_target=previous.get('planned_updates'))
            time.sleep(15)
        snapshot=yaml.safe_load((source/'configuration.yaml').read_text())
        settings=dict(snapshot['ppo'])
        settings['num_envs']=plan.get('num_envs',settings['num_envs'])
        for key in ('seed','updates','learning_rate','critic_warmup_updates','evaluation_interval','evaluation_episodes','evaluation_seed','test_episodes','test_seed'):
            settings[key]=plan[key]
        settings.update(phase='robustness',output=str(output),actor_only_warm_start=False,
                        minimum_validation_success=plan['minimum_validation_success'],
                        robustness_randomization=plan['randomization'])
        config=snapshot['model']
        write_json(output/'robustness_plan.json',plan)
        if not adaptive:
            atomic_bytes(output/'configuration.yaml',yaml.safe_dump(dict(ppo=settings,model=config),sort_keys=False).encode())
        frozen={}
        for label,path in [('imitation',Path(settings['reference_checkpoint'])),('nominal_ppo',source/'best.msgpack')]:
            contents=path.read_bytes()
            destination=output/('frozen_'+label+'.msgpack')
            atomic_bytes(destination,contents)
            frozen[label]=dict(path=str(destination),source=str(path),sha256=hashlib.sha256(contents).hexdigest())
        write_json(output/'frozen_policies.json',frozen)
        template=initialize(settings,jax.random.PRNGKey(settings['seed']))
        def load_policy(path):
            raw=serialization.msgpack_restore(Path(path).read_bytes())
            params=serialization.from_state_dict(template.params,raw['train']['params'])
            return template.replace(params=jax.tree.map(jnp.asarray,params)),int(raw['update'])
        original,_=load_policy(frozen['nominal_ppo']['path'])
        # Both networks are transferred; Adam is fresh for the new distribution.
        train=original if continuation is None else serialization.from_state_dict(template,continuation['train'])
        start_update=0 if continuation is None else int(continuation['update'])
        previous_envs=len(continuation['obs']) if continuation is not None else settings['num_envs']
        prior_steps=int(continuation.get('total_steps',start_update*previous_envs*settings['rollout_steps'])) if continuation is not None else 0
        def transition_count(update):
            return prior_steps+(update-start_update)*settings['num_envs']*settings['rollout_steps']
        run.update(update=start_update,steps=prior_steps)
        level=float(continuation.get('noise_multiplier',1.)) if continuation is not None else 1.
        level_start=int(continuation.get('level_start_update',start_update)) if continuation is not None else start_update
        if adaptive:
            settings['robustness_randomization']=scaled_ranges(plan['randomization'],level)
            settings['noise_multiplier']=level
            atomic_bytes(output/'configuration.yaml',yaml.safe_dump(dict(ppo=settings,model=config),sort_keys=False).encode())
        nominal=MotorEnvironment(settings,config)
        randomized=RobustEnvironment(settings,config,strength=1.,nominal_fraction=0.)
        run.update(num_envs=settings['num_envs'],frozen_policies=frozen,
                   noise_multiplier=level,randomization=settings['robustness_randomization'],
                   adaptive_curriculum=adaptive,
                   promotion_target=round(plan['minimum_validation_success']*100),
                   note=f"25% nominal episodes. Noise increases only after {round(plan['minimum_validation_success']*100)}/100 nominal and randomized validation plus a fresh confirmation at the same target; at least 200 updates at each level." if adaptive else '25% nominal training episodes; gradual physical, start and observation randomization. Validation always tests the full target range.')
        records=json.loads((output/'metrics.json').read_text()) if continuation is not None and (output/'metrics.json').exists() else []
        best_score=None; best_rollout=None;pending_level=None;curriculum_complete=False
        if continuation is not None and (output/'best.json').exists():
            saved_best=json.loads((output/'best.json').read_text())
            if saved_best.get('noise_multiplier')==level and (args.resume or previous_envs!=settings['num_envs']):
                best_score=selection_score(saved_best['nominal_report'],saved_best['report'],plan['minimum_validation_success'])
        key=jax.random.PRNGKey(settings['seed']+1) if continuation is None else jnp.asarray(continuation['key'])
        state=obs=None
        def validate(iteration):
            nonlocal best_score,best_rollout,pending_level,curriculum_complete
            status('evaluating',update=iteration)
            nr,nroll=evaluate(nominal,train,plan['evaluation_seed'],plan['evaluation_episodes'],representative_episode=0)
            rr,rroll=evaluate(randomized,train,plan['evaluation_seed'],plan['evaluation_episodes'],representative_episode=0)
            score=selection_score(nr,rr,plan['minimum_validation_success'])
            payload=dict(train=train,update=jnp.array(iteration),noise_multiplier=jnp.array(level))
            checkpoint=serialization.to_bytes(payload)
            rroll.update(checkpoint_steps=transition_count(iteration),checkpoint_update=iteration)
            write_json(output/'latest_rollout.json',rroll)
            atomic_bytes(output/'latest_policy.msgpack',checkpoint)
            if best_score is None or score>best_score:
                best_score=score; best_rollout=rroll
                atomic_bytes(output/'best.msgpack',checkpoint)
                write_json(output/'best_rollout.json',rroll)
                write_json(output/'best.json',dict(update=iteration,report=rr,nominal_report=nr,
                           noise_multiplier=level,
                           eligible=bool(score[0]),checkpoint_sha256=hashlib.sha256(checkpoint).hexdigest()))
                write_json(output/'paired_best.json',paired(rroll,iteration,checkpoint,'best'))
            write_json(output/'paired_latest.json',paired(rroll,iteration,checkpoint,'latest'))
            run.update(nominal_validation=nr,randomized_validation=rr,best_eligible=bool(best_score[0]),
                       selected=json.loads((output/'best.json').read_text()))
            if adaptive:
                confirmation=None
                if meets_target(nr,rr,plan['minimum_validation_success']) and iteration-level_start>=adaptive['minimum_updates_per_level']:
                    status('confirming',update=iteration)
                    seed=adaptive['confirmation_seed_base']+iteration
                    confirmation,_=evaluate(randomized,train,seed,100)
                    run['confirmation']=confirmation
                if can_promote(nr,rr,confirmation,iteration-level_start,adaptive['minimum_updates_per_level'],plan['minimum_validation_success']):
                    atomic_bytes(output/'mastered.msgpack',checkpoint)
                    write_json(output/'mastered.json',dict(update=iteration,noise_multiplier=level,
                               randomization=settings['robustness_randomization'],nominal=nr,randomized=rr,confirmation=confirmation))
                    pending_level=next_level(level,adaptive['levels'])
                    curriculum_complete=pending_level is None
                    run.setdefault('curriculum_history',[]).append(dict(update=iteration,mastered_multiplier=level,next_multiplier=pending_level))
            print(f'VALIDATION {iteration}: nominal {nr["eval_success_rate"]:.0%}, randomized {rr["eval_success_rate"]:.0%}, lap {rr["eval_lap_s"]}',flush=True)
            return dict(noise_multiplier=level,nominal_success=nr['eval_success_rate'],randomized_success=rr['eval_success_rate'],
                        nominal_lap_s=nr['eval_lap_s'],randomized_lap_s=rr['eval_lap_s'])
        baseline_roll=None
        def paired(rollout,iteration,checkpoint,choice):
            return dict(generated_at=datetime.now(timezone.utc).isoformat(),baseline=baseline_roll,
                        learner=rollout,scene=rollout['scene'],policy_dt=nominal.dt,
                        evaluation_seed=plan['evaluation_seed'],evaluation_episodes=plan['evaluation_episodes'],
                        representative_episode=0,learner_checkpoint_update=iteration,
                        learner_checkpoint_sha256=hashlib.sha256(checkpoint).hexdigest(),
                        baseline_label='Frozen performance PPO',learner_label='Robustness PPO',selection=choice,
                        controls_url='http://127.0.0.1:8766/quintic_motor_controls.csv')
        def refresh_baselines():
            nonlocal baseline_roll
            status('evaluating_baselines')
            baseline_reports={}
            for label,entry in frozen.items():
                policy,_=load_policy(entry['path'])
                nr,_=evaluate(nominal,policy,plan['evaluation_seed'],plan['evaluation_episodes'])
                rr,roll=evaluate(randomized,policy,plan['evaluation_seed'],plan['evaluation_episodes'],representative_episode=0)
                baseline_reports[label]=dict(nominal=nr,randomized=rr)
                if label=='nominal_ppo':baseline_roll=roll
            write_json(output/'baseline_validation.json',baseline_reports)
            run['baselines']=baseline_reports
        refresh_baselines()
        initial=validate(start_update)
        if not args.resume or not records or records[-1]['update']!=start_update:
            records.append(dict(update=start_update,**initial));write_json(output/'metrics.json',records)
        iteration=start_update
        stages=[dict(until=plan['updates'],strength=1.)] if adaptive else plan['stages']
        for stage in stages:
            if iteration>=stage['until']:continue
            env=RobustEnvironment(settings,config,strength=stage['strength'],nominal_fraction=plan['nominal_fraction'])
            update_fn=build_update(env,settings)
            reset_key=jax.random.PRNGKey(0)
            if not args.resume or iteration!=start_update:
                key,reset_key=jax.random.split(key)
            state=env.reset(reset_key,settings['num_envs']);obs=env.observe(state)
            if args.resume and iteration==start_update:
                state=jax.tree.map(jnp.asarray,serialization.from_state_dict(state,continuation['state']))
                obs=jnp.asarray(continuation['obs'])
            while iteration<stage['until'] and not curriculum_complete:
                if pending_level is not None:
                    level=pending_level;pending_level=None;level_start=iteration
                    settings['robustness_randomization']=scaled_ranges(plan['randomization'],level)
                    settings['noise_multiplier']=level
                    atomic_bytes(output/'configuration.yaml',yaml.safe_dump(dict(ppo=settings,model=config),sort_keys=False).encode())
                    run.update(noise_multiplier=level,randomization=settings['robustness_randomization'],confirmation=None)
                    randomized=RobustEnvironment(settings,config,strength=1.,nominal_fraction=0.)
                    env=RobustEnvironment(settings,config,strength=1.,nominal_fraction=plan['nominal_fraction'])
                    update_fn=build_update(env,settings)
                    key,reset_key=jax.random.split(key);state=env.reset(reset_key,settings['num_envs']);obs=env.observe(state)
                    best_score=None
                    refresh_baselines()
                    transition=validate(iteration)
                    records.append(dict(update=iteration,**transition));write_json(output/'metrics.json',records)
                iteration+=1
                status('training',update=iteration,strength=stage['strength'])
                start=time.monotonic()
                train,state,obs,key,report=update_fn(train,state,obs,key,jnp.array(iteration))
                host=jax.device_get(report)
                if not all(np.isfinite(v).all() for v in jax.tree.leaves(train.params)):
                    raise RuntimeError('Nonfinite robustness PPO parameters')
                record={k:float(v) for k,v in host.items()}
                record.update(update=iteration,steps=transition_count(iteration),num_envs=settings['num_envs'],
                              strength=stage['strength'],noise_multiplier=level,seconds=time.monotonic()-start)
                if iteration%plan['evaluation_interval']==0 or iteration==stage['until']:
                    record.update(validate(iteration))
                atomic_bytes(output/'latest.msgpack',serialization.to_bytes(dict(train=train,state=state,obs=obs,key=key,update=jnp.array(iteration),
                             total_steps=record['steps'],noise_multiplier=jnp.array(level),level_start_update=jnp.array(level_start))))
                records.append(record);write_json(output/'metrics.json',records)
                status('training',update=iteration,steps=record['steps'],latest_training=record)
                if iteration%10==0:print(f'UPDATE {iteration}/{plan["updates"]}, strength {stage["strength"]}',flush=True)
        # Freeze selection before using unseen test seeds. All three see identical cases.
        status('testing')
        policies={label:load_policy(entry['path'])[0] for label,entry in frozen.items()}
        policies['robust_ppo']=load_policy(output/'best.msgpack')[0]
        tests={}
        for label,policy in policies.items():
            nr,_=evaluate(nominal,policy,plan['test_seed'],plan['test_episodes'])
            rr,_=evaluate(randomized,policy,plan['test_seed'],plan['test_episodes'])
            tests[label]=dict(nominal=nr,randomized=rr)
            write_json(output/'three_policy_test.json',dict(seed=plan['test_seed'],episodes=plan['test_episodes'],
                       noise_multiplier=level,randomization=settings['robustness_randomization'],
                       selection_frozen=True,policies=tests))
        for label,entry in frozen.items():
            if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:
                raise RuntimeError('Frozen policy was modified')
        status('complete' if best_score[0] else 'budget_exhausted',independent_tests=tests,curriculum_complete=curriculum_complete)
    except Exception:
        status('failed',error=traceback.format_exc())
        raise


if __name__=='__main__':main()
