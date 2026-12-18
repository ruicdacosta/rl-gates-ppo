"""End-to-end compiled PPO: parallel worlds, rollout scan, GAE and minibatches."""
import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.training.train_state import TrainState
import optax


class ActorCritic(nn.Module):
    initial_log_std: float = -2.
    actor_width: int = 64

    @nn.compact
    def __call__(self, obs):
        actor, critic = obs, obs
        for i in range(3):
            actor = nn.tanh(nn.Dense(self.actor_width, kernel_init=nn.initializers.orthogonal(np.sqrt(2)), name=f"actor_{i}")(actor))
            critic = nn.tanh(nn.Dense(128, kernel_init=nn.initializers.orthogonal(np.sqrt(2)), name=f"critic_{i}")(critic))
        mean = nn.Dense(4, kernel_init=nn.initializers.orthogonal(.01), name="action_mean")(actor)
        value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.), name="value")(critic)[..., 0]
        log_std = self.param("log_std", nn.initializers.constant(self.initial_log_std), (4,))
        return mean, jnp.clip(log_std, -5., 1.), value


def log_probability(latent, mean, log_std):
    # PPO stores the sampled latent Gaussian, before deterministic bounded motor mapping.
    # Its likelihood ratio is valid for this latent-action policy, including saturation.
    return jnp.sum(-.5*((latent-mean)*jnp.exp(-log_std))**2-log_std-.5*jnp.log(2*jnp.pi), axis=-1)


def gae(reward, value, next_value, terminated, done, gamma, lam):
    """Timeouts bootstrap V(terminal observation), but never connect reset episodes."""
    def backwards(adv, inputs):
        r, v, nv, terminal, boundary = inputs
        delta = r+gamma*(1-terminal)*nv-v
        adv = delta+gamma*lam*(1-boundary)*adv
        return adv, adv
    _, advantages = jax.lax.scan(backwards, jnp.zeros_like(value[0]),
                                 (reward, value, next_value, terminated, done), reverse=True)
    return advantages, advantages+value


def initialize(settings, key):
    network = ActorCritic(settings["initial_log_std"], settings.get("actor_width", 64))
    params = network.init(key, jnp.zeros((1, 32 if settings.get("observe_rpm") else 28)))["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(settings["max_grad_norm"]), optax.adam(settings["learning_rate"], eps=1e-5))
    return TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)


def build_update(env, settings):
    noise_scale=float(settings.get('action_noise_scale',1.))
    if noise_scale<=0:raise ValueError('PPO action_noise_scale must be positive')
    exploration_log_scale=np.log(noise_scale)
    batch_size = settings["num_envs"]*settings["rollout_steps"]
    if batch_size % settings["num_minibatches"]:
        raise ValueError("num_envs*rollout_steps must be divisible by num_minibatches")
    minibatch_size = batch_size//settings["num_minibatches"]

    @jax.jit
    def update(train, state, obs, key, iteration=0):
        def collect(carry, unused):
            state, obs, key = carry
            key, action_key, reset_key = jax.random.split(key, 3)
            mean, log_std, value = train.apply_fn({"params": train.params}, obs)
            log_std=log_std+exploration_log_scale
            latent = mean+jnp.exp(log_std)*jax.random.normal(action_key, mean.shape)
            logp = log_probability(latent, mean, log_std)
            state, next_obs, info = env.step(state, latent, reset_key)
            _, _, next_value = train.apply_fn({"params": train.params}, info["terminal_observation"])
            transition = dict(obs=obs, latent=latent, logp=logp, value=value, next_value=next_value,
                              reward=info["reward"], terminated=info["terminated"], done=info["done"])
            statistics = jnp.array([jnp.sum(info["done"]), jnp.sum(jnp.where(info["done"], info["episode_return"], 0)),
                                    jnp.sum(info["success"]), jnp.sum(info["crash"]), jnp.mean(info["saturation"]),
                                    jnp.sum(info["invalid_gate_crossing"] & info["done"])])
            return (state, next_obs, key), (transition, statistics)
        (state, obs, key), (data, statistics) = jax.lax.scan(collect, (state, obs, key), None, length=settings["rollout_steps"])
        advantages, targets = gae(data["reward"], data["value"], data["next_value"],
                                  data["terminated"], data["done"], settings["gamma"], settings["gae_lambda"])
        data["advantage"] = (advantages-advantages.mean())/(advantages.std()+1e-8)
        data["target"] = targets
        data = jax.tree.map(lambda x: x.reshape((batch_size,)+x.shape[2:]), data)

        def epoch(carry, unused):
            train, key = carry
            key, permutation_key = jax.random.split(key)
            permutation = jax.random.permutation(permutation_key, batch_size)
            minibatches = jax.tree.map(lambda x: x[permutation].reshape((settings["num_minibatches"], minibatch_size)+x.shape[1:]), data)
            def learn(train, batch):
                def loss(params):
                    mean, log_std, value = train.apply_fn({"params": params}, batch["obs"])
                    log_std=log_std+exploration_log_scale
                    logp = log_probability(batch["latent"], mean, log_std)
                    log_ratio = logp-batch["logp"]
                    ratio = jnp.exp(log_ratio)
                    clipped = jnp.clip(ratio, 1-settings["clip_epsilon"], 1+settings["clip_epsilon"])
                    actor_loss = -jnp.minimum(ratio*batch["advantage"], clipped*batch["advantage"]).mean()
                    value_clip=settings.get('value_clip_epsilon',settings['clip_epsilon'])
                    if value_clip is None:
                        value_loss=.5*jnp.mean((value-batch['target'])**2)
                    else:
                        clipped_value = batch["value"]+jnp.clip(value-batch["value"], -value_clip, value_clip)
                        value_loss = .5*jnp.maximum((value-batch["target"])**2, (clipped_value-batch["target"])**2).mean()
                    entropy = jnp.sum(log_std+.5*jnp.log(2*jnp.pi*jnp.e))  # latent Gaussian entropy
                    total = actor_loss+settings["value_coefficient"]*value_loss-settings["entropy_coefficient"]*entropy
                    metrics = jnp.array([actor_loss, value_loss, entropy, jnp.mean((ratio-1)-log_ratio),
                                         jnp.mean(jnp.abs(ratio-1) > settings["clip_epsilon"])])
                    return total, metrics
                (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(train.params)
                frozen=iteration<=settings.get('critic_warmup_updates',-1)
                grads={name:(values if name.startswith('critic_') or name=='value' else
                             jax.tree.map(lambda g:jnp.where(frozen,jnp.zeros_like(g),g),values))
                       for name,values in grads.items()}
                if settings.get('freeze_log_std',False):grads['log_std']=jnp.zeros_like(grads['log_std'])
                return train.apply_gradients(grads=grads), metrics
            train, metrics = jax.lax.scan(learn, train, minibatches)
            return (train, key), metrics
        (train, key), metrics = jax.lax.scan(epoch, (train, key), None, length=settings["epochs"])
        totals = statistics.sum(axis=0)
        completed = totals[0]
        report = dict(episodes=completed, episode_return=totals[1]/jnp.maximum(completed, 1),
                      train_missed_gate_rate=totals[5]/jnp.maximum(completed,1),
                      train_success_rate=totals[2]/jnp.maximum(completed, 1), train_crash_rate=totals[3]/jnp.maximum(completed, 1),
                      saturation_fraction=totals[4]/settings["rollout_steps"], actor_loss=metrics[..., 0].mean(),
                      value_loss=metrics[..., 1].mean(), entropy=metrics[..., 2].mean(),
                      approximate_kl=metrics[..., 3].mean(), clip_fraction=metrics[..., 4].mean())
        report.update(value_explained_variance=1-jnp.var(data['target']-data['value'])/jnp.maximum(jnp.var(data['target']),1e-8),
                      predicted_value_mean=jnp.mean(data['value']),target_value_mean=jnp.mean(data['target']),
                      latent_std_mean=noise_scale*jnp.mean(jnp.exp(jnp.clip(train.params['log_std'],-5.,1.))))
        return train, state, obs, key, report
    return update
