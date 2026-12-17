"""Frozen-seed deterministic evaluation; JSON rollouts and independent mesh checks."""
import numpy as np
import jax
import jax.numpy as jnp
from geometry import point_triangle_distance


def evaluate(env, train, seed, episodes, *, action_noise_scale=0., representative_episode=None):
    if env.task == "race" and env.settings.get("race_random_start_probability", 0.) != 0:
        raise ValueError("Full-lap evaluation must disable random-gate training resets")
    key = jax.random.PRNGKey(seed)
    state = env.reset(key, episodes)
    initial_values=np.asarray(train.apply_fn({'params':train.params},env.observe(state))[2])
    alive = np.ones(episodes, dtype=bool)
    successful = np.zeros(episodes, dtype=bool)
    returns = np.zeros(episodes)
    lengths = np.zeros(episodes, dtype=int)
    gates = np.zeros(episodes, dtype=int)
    laps = np.full(episodes, np.nan)
    failure_flags = np.zeros(episodes,dtype=int)
    min_clearance = np.full(episodes, np.inf)
    error_sums = np.zeros(episodes)
    traces, commands, delivered, gate_trace = [np.asarray(state.physical)], [], [], [np.asarray(state.gate)]
    physics_positions=[]
    @jax.jit
    def act(obs, action_key):
        mean,log_std,_=train.apply_fn({"params": train.params}, obs)
        return mean+action_noise_scale*jnp.exp(log_std)*jax.random.normal(action_key,mean.shape)
    for tick in range(env.horizon):
        previous = state
        latent = act(env.observe(state),jax.random.fold_in(key,tick+1))
        next_state, info = env.advance(state, latent)
        host = jax.device_get(info)
        state = jax.tree.map(lambda a, b: jnp.where(jnp.asarray(alive).reshape((-1,)+(1,)*(a.ndim-1)), a, b), next_state, previous)
        returns[alive] += host["reward"][alive]
        lengths[alive] += 1
        gates[alive] = host["gates"][alive]
        error_sums[alive] += host["error"][alive]**2
        min_clearance[alive] = np.minimum(min_clearance[alive], host["clearance"][alive])
        ended = alive & host["done"]
        failure_flags[ended]=host['failure_flags'][ended]
        successful[ended] = host["success"][ended]
        laps[ended & host["success"]] = host["lap_time"][ended & host["success"]]
        traces.append(np.asarray(state.physical)); commands.append(host["command"]); delivered.append(host["actual_thrust"])
        gate_trace.append(np.asarray(state.gate))
        if env.task=='race':physics_positions.append(host['physics_positions'])
        alive &= ~host["done"]
        if not alive.any():
            break
    traces = np.stack(traces)
    # Training checks conservative OBBs each physics step. mesh_check additionally
    # checks selected policy-tick samples, not every rollout or continuous time.
    rmse = np.sqrt(error_sums/np.maximum(lengths, 1))
    candidates = np.flatnonzero(successful)
    pool = candidates if len(candidates) else np.arange(episodes)
    if env.task == "race" and not len(candidates):
        pool = np.flatnonzero(gates == gates.max())
    index = int(pool[np.argsort(rmse[pool])[len(pool)//2]])
    if representative_episode is not None:
        if not 0<=representative_episode<episodes:raise ValueError('Invalid representative episode')
        index=int(representative_episode)
    length = int(lengths[index])
    physical = traces[:length+1, index]
    report = dict(evaluation_seed=seed, evaluation_episodes=episodes, eval_success_rate=float(successful.mean()),
                  eval_mean_return=float(returns.mean()), eval_position_rmse_m=float(rmse.mean()),
                  eval_mean_gates=float(gates.mean()), eval_min_clearance_m=float(min_clearance.min()),
                  eval_max_gates=int(gates.max()),
                  eval_gate_completion_rates=[float(np.mean(gates >= i)) for i in range(1,8)],
                  eval_mean_duration_s=float(lengths.mean()*env.dt),
                  eval_lap_s=float(np.nanmean(laps)) if np.isfinite(laps).any() and env.task == "race" else None)
    report.update(episode_successes=successful.tolist(),episode_returns=returns.tolist(),
                  episode_lap_times_s=[float(value) if np.isfinite(value) and env.task=='race' else None for value in laps])
    reasons={1:'Collision with obstacle or ground',2:'Nonfinite physical state',4:'Tilt limit exceeded',
             8:'Body-rate limit exceeded',16:'Delivered collective thrust limit exceeded',32:'Speed limit exceeded',
             64:'Too far from current goal',128:'Backward motion after final gate',256:'Missed gate',
             512:'Final-frame clearance timeout',1024:'Episode timeout'}
    episode_reasons=[[] if successful[i] else [text for flag,text in reasons.items() if failure_flags[i]&flag]
                     for i in range(episodes)]
    report['episode_failure_reasons']=episode_reasons
    report['failure_counts']={text:sum(text in row for row in episode_reasons) for text in reasons.values()}
    report.update(action_noise_scale=action_noise_scale,initial_value_mean=float(initial_values.mean()),
                  initial_value_return_bias=float((initial_values-returns).mean()),
                  initial_value_return_rmse=float(np.sqrt(np.mean((initial_values-returns)**2))))
    rollout = dict(task=env.task, policy_dt=env.dt, physics_dt=env.h, representative_episode=index,
                   representative_success=bool(successful[index]),
                   selection=("Fixed episode index shared by baseline and learner for a paired visualization" if representative_episode is not None else "Median target-distance RMS among completed laps; otherwise among episodes reaching the most gates" if env.task == "race"
                              else "Median position RMSE among successes, or all episodes if none succeed"),
                   report=report, time_s=(np.arange(length+1)*env.dt).tolist(), state=physical.tolist(),
                   gates_passed=np.asarray(gate_trace)[:length+1,index].tolist(),
                   commanded_thrust_N=np.asarray(commands)[:length, index].tolist(),
                   actual_thrust_N=np.asarray(delivered)[:length, index].tolist(),
                   target=np.asarray(env.target).tolist(), motor_labels=["M0 FR", "M1 BL", "M2 FL", "M3 BR"],
                   scene={"collision_radius_m":env.radius,"gates":[dict(id=g.id, centre=g.c.tolist(), rotation=g.R.tolist(), width=g.w, height=g.h)
                                    for g in env.environment.gates] if env.task == "race" else [],
                          "boxes":[dict(centre=b.c.tolist(), rotation=b.R.tolist(), half=b.half.tolist())
                                   for b in env.environment.boxes] if env.task == "race" else []})
    if env.task=='race':
        # Preserve every checked physics position for the selected episode, not
        # just the coarser policy clock used by the interactive replay.
        dense=np.asarray(physics_positions)[:length,:,index,:].reshape(-1,3)
        rollout['physics_position_m']=np.vstack((physical[0,:3],dense)).tolist()
    rollout['failure_reasons']=episode_reasons[index]
    return report, rollout


def mesh_check(env, rollout):
    """Diagnostic check independent of the batched OBB collision implementation.

    Samples the selected rollout at every physics step when that trace is present.
    This is still a sampled check, not a continuous-time certificate.
    """
    if env.task != "race":
        return {"scope": "Hover arena has only a ground plane"}
    dense=rollout.get('physics_position_m')
    points = np.asarray(dense) if dense is not None else np.asarray(rollout["state"])[:, :3]
    clearance = point_triangle_distance(points, env.environment.triangles)-env.radius
    return {"minimum_mesh_clearance_m": float(clearance.min()), "sample_dt_s": env.h if dense is not None else env.dt,
            "scope": "Selected rollout, sampled original-mesh check; no continuous-time guarantee"}
