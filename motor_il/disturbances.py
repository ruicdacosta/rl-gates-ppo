"""Reproducible, unobserved between-gate disturbances for IL and PPO."""
import jax
import jax.numpy as jnp
from flax import struct
from motor_ppo.robustness import RobustState
from motor_il.robustness_audit import ReserveEnvironment


@struct.dataclass
class Flight(RobustState):
    schedule: jax.Array
    age: jax.Array
    level: jax.Array


def schedule(key, group):
    """One event per chosen leg. Groups 0/1 clean, 2 single, 3/4 multiple."""
    n = len(group)
    a,b,c = jax.random.split(key,3)
    # Weighted sampling without replacement, prioritizing G2-G4.
    score = jax.random.gumbel(a,(n,6))+jnp.log(jnp.array([1.,3.,3.,1.,1.,1.]))
    rank = jnp.argsort(jnp.argsort(-score,axis=1),axis=1)
    count = jnp.where(group < 2,0,jnp.where(group==2,1,jax.random.randint(b,(n,),2,4)))
    u = jax.random.uniform(c,(n,6,6))
    start = jnp.where(rank<count[:,None],10+jnp.floor(26*u[:,:,0]),-100)
    # Lateral, vertical, roll/pitch/yaw kick or a train of acceleration increments.
    kind = jnp.searchsorted(jnp.array([.55,.70,.85]),u[:,:,1])
    size = jnp.array([.05,.05,.10,.5])[kind]+jnp.array([.15,.10,.30,1.5])[kind]*u[:,:,2]
    sign = jnp.where(u[:,:,3]<.5,-1.,1.)
    duration = jnp.where(kind==3,5+jnp.floor(16*u[:,:,4]),1)
    return jnp.stack((start,kind,sign*size,duration,jnp.floor(3*u[:,:,5])),axis=-1)


def disturb(s, dt):
    row = s.schedule[jnp.arange(len(s.gate)),jnp.clip(s.gate-1,0,5)]
    start,kind,size,duration,axis = row.T
    active = (s.gate>=1)&(s.gate<=6)&(s.age>=start)&(s.age<start+duration)
    size = active*size*s.level
    v = s.physical[:,3:6]
    side = jnp.stack((-v[:,1],v[:,0],jnp.zeros(len(v))),axis=1)
    side /= jnp.maximum(jnp.linalg.norm(side,axis=1,keepdims=True),1e-6)
    dv = side*jnp.where(kind==3,size*dt,jnp.where(kind==0,size,0.))[:,None]
    dv = dv.at[:,2].set(jnp.where(kind==1,size,0.))
    dw = jax.nn.one_hot(axis.astype(jnp.int32),3)*jnp.where(kind==2,size,0.)[:,None]
    return s.replace(physical=s.physical.at[:,3:6].add(dv).at[:,10:13].add(dw)),active


class DisturbedEnvironment(ReserveEnvironment):
    def _reset(self,key,n):
        reset,category,events = jax.random.split(key,3)
        group = jnp.searchsorted(jnp.array([.20,.40,.70,.85]),jax.random.uniform(category,(n,)))
        # Generate the same base launch with and without uncertainty.
        import copy
        clean = copy.copy(self)
        clean.nominal_fraction = 1.
        a = super()._reset(reset,n)
        b = super(DisturbedEnvironment,clean)._reset(reset,n)
        uncertain = (group==1)|(group==4)
        base = jax.tree.map(lambda x,y: jnp.where(uncertain.reshape((n,)+(1,)*(x.ndim-1)),x,y),a,b)
        return Flight(**vars(base),schedule=schedule(events,group),age=jnp.zeros(n,jnp.int32),
                      level=jnp.ones(n))

    def _advance(self,s,latent):
        pushed,active = disturb(s,self.dt)
        after,info = super()._advance(pushed,latent)
        info["disturbed"] = active
        return after.replace(age=jnp.where(after.gate==s.gate,s.age+1,0)),info

    def _step(self,s,latent,key):
        after,obs,info = super()._step(s,latent,key)
        return after.replace(level=s.level),obs,info
