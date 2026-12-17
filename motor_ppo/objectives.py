"""Reliability-gated speed selection and paired held-out comparisons."""
import numpy as np
import jax


def actor_parameter(name):
    return name.startswith('actor_') or name in ('action_mean','log_std')


def restore_best_actor(train, reference_params):
    """Keep the newly fitted critic; restore actor and clear stale Adam moments."""
    params={name:reference_params[name] if actor_parameter(name) else value for name,value in train.params.items()}
    return train.replace(params=params,opt_state=train.tx.init(params))


def admissible_speed(report, floor):
    return report['eval_success_rate']>=floor and report['eval_lap_s'] is not None


def assert_reference_compatibility(settings,model,reference):
    for section in ('quadrotor','environment'):
        if model[section]!=reference['model'][section]:
            raise ValueError(f'Speed baseline has different {section}')
    for name in ('safety_margin','velocity_limit','tilt_limit_deg','post_finish_max_time','min_crossing_speed','post_finish_extra_clearance'):
        if model['optimization'][name]!=reference['model']['optimization'][name]:
            raise ValueError(f'Speed baseline has different constraint {name}')
    for name in ('policy_dt','physics_dt','reset_velocity_std','reset_attitude_std_rad','race_seconds'):
        if settings[name]!=reference['ppo'][name]:
            raise ValueError(f'Speed baseline has different evaluation setting {name}')


def paired_comparison(baseline,candidate):
    a=np.array([np.nan if x is None else x for x in baseline['episode_lap_times_s']])
    b=np.array([np.nan if x is None else x for x in candidate['episode_lap_times_s']])
    both=np.isfinite(a)&np.isfinite(b)
    delta=a[both]-b[both]
    result=dict(baseline_success_rate=baseline['eval_success_rate'],candidate_success_rate=candidate['eval_success_rate'],
                baseline_mean_lap_s=baseline['eval_lap_s'],candidate_mean_lap_s=candidate['eval_lap_s'],
                paired_successful_episodes=int(both.sum()),test_seed=candidate['evaluation_seed'],
                note='Paired lap differences include only episodes successful for both; success rates are separate. The interval describes initial-condition variation, not independent training seeds.')
    if len(delta):
        rng=np.random.default_rng(42)
        means=rng.choice(delta,size=(5000,len(delta)),replace=True).mean(axis=1)
        result.update(mean_paired_time_saved_s=float(delta.mean()),
                      paired_time_saved_95_percent_interval_s=np.quantile(means,[.025,.975]).tolist(),
                      mean_paired_improvement_percent=float(100*delta.mean()/a[both].mean()))
    return result
