"""32-input behavior cloning, learner-state aggregation, and unassisted selection."""
import argparse
import time
import os
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from motor_il.recovery import ROOT, LEVELS, setup, teacher, valid_start, perturb
from motor_ppo.optimal_control import RPM_SCALE
from motor_ppo.ppo import initialize
from motor_ppo.train import atomic_bytes, write_json


def aligned_phase(state, expected, expert):
    """Relabel relative to a nearby point on the correct directed leg."""
    ref, _, _, gates = expert
    indices = jnp.clip(expected[:, None]+jnp.arange(-12, 13), 0, len(ref)-1)
    distance = jnp.sum((ref[indices, :3]-state.physical[:, None, :3])**2, axis=2)
    cost = distance+.0002*(indices-expected[:, None])**2
    cost += jnp.where(gates[indices] == state.gate[:, None], 0., 1e3)
    return indices[jnp.arange(len(indices)), jnp.argmin(cost, 1)]


def collector(env, physical, expert, apply, batch=256, length=56):
    ref, demand, _, gates = expert
    @jax.jit
    def collect(params, key, beta):
        ki, kn, kr, km = jax.random.split(key, 4)
        i = jax.random.randint(ki, (batch,), 0, len(ref)-length).at[:batch//8].set(0)
        x = ref[i].at[:, 13:].multiply(RPM_SCALE)
        z = jax.random.normal(kn, (batch, 16))
        x = perturb(x, z, jnp.asarray(LEVELS["small"])*.5)
        state = physical.reset(kr, batch)
        previous = jnp.where(i[:, None] == 0, state.previous, demand[i-1]**2)
        x = jnp.where((i==0)[:,None],state.physical,x)
        state = state.replace(physical=x, gate=gates[i], previous=previous, steps=i)
        valid = valid_start(physical, x, gates[i])
        def step(carry, k):
            s, active = carry
            obs = physical.observe(s)
            predicted = env.policy_command(s, apply({"params":params}, obs)[0])
            phase = aligned_phase(s, i+k, expert)
            label = teacher(physical, s.physical, phase, expert)
            local = (gates[phase] == s.gate) & (jnp.linalg.norm(s.physical[:, :3]-ref[phase, :3], axis=1)<.13)
            use_teacher = jax.random.uniform(jax.random.fold_in(km,k), (batch,1)) < beta
            executed = jnp.where(use_teacher, label, predicted)
            after, info = physical.advance(s, executed)
            keep = active & local
            return (after, keep & ~info["done"]), (obs, label, s.gate, keep)
        return jax.lax.scan(step, (state, valid), jnp.arange(length))[1]
    return collect


def validator(env, apply, episodes=100):
    @jax.jit
    def simulate(params, key):
        state = env.reset(key, episodes)
        def step(carry, _):
            s, active = carry
            mean = apply({"params": params}, env.observe(s))[0]
            after, info = env.advance(s, mean)
            return (after, active & ~info["done"]), (active, info["success"], info["gates"],
                     info["lap_time"], info["failure_flags"], info["gate_crossing_times"])
        return jax.lax.scan(step, (state, jnp.ones(episodes,bool)), None, length=650)[1]
    def validate(params, seed):
        active, success, gates, lap, flags, times = jax.device_get(simulate(params, jax.random.PRNGKey(seed)))
        ok = active & success
        final = np.where(active, gates, 0).max(0)
        reasons = np.where(active, flags, 0).max(0)
        return dict(completed=int(ok.sum()), episodes=episodes, gates=float(final.mean()),
                    mean_s=float(lap[ok].mean()) if ok.any() else None,
                    duration=float(active.sum(0).mean()*env.dt),
                    reached=[int((final>=g).sum()) for g in range(1,8)],
                    failures={name:int(((reasons & f)>0).sum()) for f,name in
                              [(1,"collision"),(4,"tilt"),(8,"rates"),(16,"thrust"),(32,"speed")]},
                    cutoff=int((active[-1] & ~success[-1]).sum()))
    return validate


def sampler(obs, labels, gates):
    # Keep post-finish clearance in the G7 group.
    groups = [np.flatnonzero(np.minimum(gates,6)==i) for i in range(7)]
    groups = [g for g in groups if len(g)]
    def sample(rng, n):
        group = rng.integers(len(groups), size=n)
        indices = np.empty(n, int)
        for i, ids in enumerate(groups):
            mask = group==i
            indices[mask] = rng.choice(ids, size=mask.sum())
        return obs[indices], labels[indices]
    return sample


def build_learn(env):
    @jax.jit
    def learn(train, obs, target):
        def update(t, data):
            x, y = data
            def loss(params):
                mean = t.apply_fn({"params":params}, x)[0]
                error = (env.command(mean)-y)/env.hover
                return jnp.mean(error**2)+1e-5*jnp.mean(mean**2)
            value, grads = jax.value_and_grad(loss)(t.params)
            return t.apply_gradients(grads=grads), value
        return jax.lax.scan(update, train, (obs, target))
    return learn


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=16000)
    parser.add_argument("--bc", type=int, default=4000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--protect", action="store_true")
    args = parser.parse_args()
    if args.interval<=0 or args.interval%100 or args.bc%args.interval or args.updates%args.interval or not 0<args.bc<args.updates:
        parser.error("Use positive multiples of the evaluation interval and intervals divisible by 100")
    if args.smooth:
        ROOT = Path("outputs/rpm_smooth")
    source = ROOT
    if args.protect:
        ROOT = ROOT.with_name(ROOT.name+"_protected")
        ROOT.mkdir(exist_ok=True,parents=True)
    if (ROOT/"best.msgpack").exists():
        raise FileExistsError("Training output already exists")
    env, physical, expert = setup(args.smooth,args.protect)
    settings = dict(env.settings, phase="imitation", updates=args.updates, learning_rate=.001,
                    output=str(ROOT), reference_checkpoint="outputs/tvlqr/smooth.npz" if args.smooth else "artifacts/tvlqr.npz")
    (ROOT/"configuration.yaml").write_text(yaml.safe_dump(dict(ppo=settings,model=env.config)))
    train = initialize(settings, jax.random.PRNGKey(settings["seed"]))
    schedule = optax.cosine_decay_schedule(.001, args.updates, alpha=.03)
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adam(schedule))
    train = train.replace(tx=tx,opt_state=tx.init(train.params))
    rng = np.random.default_rng(9102)
    sources = []
    for name in ("imitation_dataset", *LEVELS):
        with np.load(source/f"{name}.npz") as data:
            gate = data["gate"] if "gate" in data else np.asarray(expert[3])[data["tick"]]
            sources.append(sampler(data["observation"], data["expert_thrust_N"], gate))
    learn = build_learn(env)
    collect = collector(env, physical, expert, train.apply_fn)
    validate = validator(env, train.apply_fn)
    best, records, pieces, total = None, [], [], 0
    start = time.monotonic()
    def status(phase, step):
        write_json(ROOT/"status.json", dict(status=phase, pid=os.getpid(), update=step,
                   target=args.updates, dagger=total, seconds=time.monotonic()-start,
                   latest=records[-1] if records else None))
    for step in range(0, args.updates, 100):
        status("cloning" if step<args.bc else "dagger", step)
        if step>=args.bc and step%args.interval==0:
            beta = max(0., .8*(1-(step-args.bc)/(args.updates-args.bc-args.interval or 1)))
            needed = int(np.ceil(300000/((args.updates-args.bc)//args.interval)))
            gathered = 0
            while gathered < needed:
                key = jax.random.PRNGKey(int(rng.integers(2**31)))
                obs, labels, gates, ok = jax.device_get(collect(train.params, key, jnp.asarray(beta,jnp.float32)))
                if not ok.any():
                    raise RuntimeError("No valid learner states")
                pieces.append((obs[ok], labels[ok], gates[ok]))
                gathered += int(ok.sum())
            total += gathered
            dagger = sampler(*(np.concatenate(v) for v in zip(*pieces)))
            print("DAgger", step, total, "beta", beta, flush=True)
        pools = sources + ([dagger,dagger] if pieces else [])
        size = 100*512
        sampled = [pool(rng, size//len(pools)+(i<size%len(pools))) for i,pool in enumerate(pools)]
        shuffle = rng.permutation(size)
        x,y = [np.concatenate(v)[shuffle].reshape(100,512,-1) for v in zip(*sampled)]
        train, losses = learn(train,x,y)
        loss = float(losses.mean())
        if not np.isfinite(loss):
            raise RuntimeError("Nonfinite cloning loss")
        n = step+100
        if n%args.interval==0 or n==100:
            report = validate(train.params, 9103)
            report.update(update=n,loss=loss,dagger=total)
            records.append(report)
            print(report, flush=True)
            score = (report["completed"],report["gates"],-report["mean_s"] if report["mean_s"] else report["duration"])
            payload = serialization.to_bytes(dict(train=train,update=jnp.array(n)))
            atomic_bytes(ROOT/"latest.msgpack",payload)
            if best is None or score>best:
                best = score
                atomic_bytes(ROOT/"best.msgpack",payload)
                write_json(ROOT/"best.json",report)
            write_json(ROOT/"metrics.json",records)
    obs, labels, gates = [np.concatenate(v) for v in zip(*pieces)]
    np.savez(ROOT/"dagger.npz", observation=obs, expert_thrust_N=labels, gate=gates)
    chosen = serialization.msgpack_restore((ROOT/"best.msgpack").read_bytes())
    report = validate(chosen["train"]["params"], 9104)
    write_json(ROOT/"test.json",report)
    status("complete", args.updates)


if __name__ == "__main__":
    try:
        main()
    except FileExistsError:
        raise
    except Exception as exc:
        if ROOT.exists():
            write_json(ROOT/"status.json",dict(status="failed",error=str(exc)))
        raise
