"""Smooth quintic Bezier references with four-motor geometric feedback control."""
from pathlib import Path
import json
import numpy as np
import jax
import jax.numpy as jnp
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
from dynamics import reconstruct_numeric
from motor_ppo.environment import rotation


def reference(env,scale=1.5,blend=0.):
    from trajectories import Trajectory
    path=Path('outputs/corrected_course_multistart/results/bezier5_solution.json')
    source=json.loads((path if path.exists() else Path('artifacts/bezier5_solution.json')).read_text())
    original=Trajectory.from_dict(source);lap=original.lap_time;end=lap+.25
    gate_times=original.crossing_times;centres=np.asarray(env.centres)
    offset=centres-np.asarray(source['control_points'])[:,:,-1]
    # Keep the original route between gates while moving crossings toward the
    # centre for tracking clearance; this adds no centre-passage requirement.
    s=np.linspace(0,end,2200);base=original.evaluate(np.minimum(s,lap));target=base['position'].copy()
    tail=s>lap;u=s[tail]-lap;last=original.evaluate(lap)
    target[tail]=last['position']+u[:,None]*last['velocity']+.5*u[:,None]**2*last['acceleration']
    boundaries=np.r_[0.,gate_times];deltas=np.vstack((np.zeros(3),offset))
    idx=np.minimum(np.searchsorted(gate_times,s,side='right'),6)
    fraction=np.clip((s-boundaries[idx])/(boundaries[idx+1]-boundaries[idx]),0,1)
    smooth=fraction**3*(10+fraction*(-15+6*fraction))
    correction=deltas[idx]*(1-smooth[:,None])+deltas[idx+1]*smooth[:,None]
    correction[tail]=offset[-1]
    target+=(1-blend)*correction
    knots=np.r_[np.repeat(0.,6),np.arange(.06,end,.06),np.repeat(end,6)]
    count=len(knots)-6;basis=BSpline(knots,np.eye(count),5);B=basis(s);D=basis(s,3)
    A=np.vstack([basis(0.)]+[basis(0.,order) for order in range(1,5)]+[basis(t) for t in gate_times]+[basis(end),basis(end,1)])
    values=np.vstack((env.config['environment']['initial_position'],np.zeros((4,3)),centres+blend*(-offset),
                      target[-1],last['velocity']+.25*last['acceleration']))
    norm=np.linalg.norm(A,axis=1);A/=norm[:,None];values/=norm[:,None]
    H=B.T@B+1e-7*D.T@D+1e-8*np.eye(count)
    matrix=np.block([[H,A.T],[A,np.zeros((len(A),len(A)))]])
    coefficients=np.linalg.solve(matrix,np.vstack((B.T@target,values)))[:count]
    spline=BSpline(knots,coefficients,5)
    breaks=np.unique(knots);controls=[]
    for a,b in zip(breaks[:-1],breaks[1:]):
        h=(b-a)*scale;p0,p1=spline(a),spline(b);v0,v1=spline(a,1)/scale,spline(b,1)/scale;a0,a1=spline(a,2)/scale**2,spline(b,2)/scale**2
        controls.append(np.array([p0,p0+h*v0/5,p0+2*h*v0/5+h*h*a0/20,p1-2*h*v1/5+h*h*a1/20,p1-h*v1/5,p1]).T)
    grid=np.linspace(0,end,1024);p=spline(grid);v=spline(grid,1)/scale;acc=spline(grid,2)/scale**2;jerk=spline(grid,3)/scale**3
    flat=reconstruct_numeric(acc,jerk,env.q);quat=Rotation.from_euler('xyz',flat['rpy']).as_quat()
    omega=flat['omega'];omega_dot=np.gradient(omega,grid*scale,axis=0,edge_order=2)
    reference_gate=np.searchsorted(gate_times,grid,side='right')
    data=np.c_[p,v,acc,quat,omega,omega_dot,reference_gate].astype(np.float32)
    return dict(degree=5,continuity=4,control_points=np.asarray(controls).tolist(),segment_durations=(np.diff(breaks)*scale).tolist(),
                gate_times=(gate_times*scale).tolist(),lap_reference_s=float(lap*scale),total_s=float(end*scale),
                scale=scale,blend=blend,data=data)


def pack_references(refs):
    return jnp.asarray(np.stack([r['data'] for r in refs])),jnp.asarray([r['total_s'] for r in refs])


def teacher_command(env,state,refs,durations,kp,rate_tau,attitude_gain=10.,compensation=1.):
    """Returns four independent thrust commands, including motor-lag compensation."""
    t=(state.steps+.5)*env.dt
    phase=jnp.clip(t/durations*(refs.shape[1]-1),0.,refs.shape[1]-1.001)
    distance=jnp.sum((refs[:,:,:3]-state.physical[:,None,:3])**2,axis=-1)
    distance+=jnp.where(refs[:,:,19]==state.gate[:,None],0.,1e6)
    nearest=jnp.argmin(distance,axis=1)
    # A lagging learner must not be told to skip an unpassed gate during DAgger.
    phase=jnp.minimum(phase,nearest+.15/durations*(refs.shape[1]-1))
    index=jnp.floor(phase).astype(jnp.int32);fraction=(phase-index)[:,None];rows=jnp.arange(len(index))
    target=refs[rows,index]*(1-fraction)+refs[rows,index+1]*fraction
    x=state.physical;R=rotation(x[:,6:10]);Rref=rotation(target[:,9:13])
    velocity_gain=2*jnp.sqrt(kp)*.9
    acc=target[:,6:9]+kp[:,None]*(target[:,:3]-x[:,:3])+velocity_gain[:,None]*(target[:,3:6]-x[:,3:6])
    A=acc+jnp.array([0.,0.,env.q['gravity']]);vertical=jnp.maximum(A[:,2],env.q['gravity']*.25)
    xy=A[:,:2];limit=vertical*jnp.tan(jnp.deg2rad(55.))
    xy*=jnp.minimum(1.,limit/jnp.maximum(jnp.linalg.norm(xy,axis=1),1e-8))[:,None]
    A=jnp.c_[xy,vertical];b3=A/jnp.linalg.norm(A,axis=1,keepdims=True)
    b2=jnp.cross(b3,jnp.array([1.,0.,0.]));b2/=jnp.maximum(jnp.linalg.norm(b2,axis=1,keepdims=True),1e-8)
    Rd=jnp.stack((jnp.cross(b2,b3),b2,b3),axis=-1)
    relative=jnp.einsum('nji,njk->nik',Rd,R);skew=.5*(relative-jnp.swapaxes(relative,1,2))
    error=jnp.stack((skew[:,2,1],skew[:,0,2],skew[:,1,0]),axis=-1)
    body_transform=jnp.einsum('nji,njk->nik',R,Rref)
    omega_ff=jnp.einsum('nij,nj->ni',body_transform,target[:,13:16])
    omega_cmd=jnp.clip(omega_ff-attitude_gain*error,-.9*jnp.array(env.q['body_rate_max']),.9*jnp.array(env.q['body_rate_max']))
    angular_acc=jnp.einsum('nij,nj->ni',body_transform,target[:,16:19])+(omega_cmd-x[:,10:13])/rate_tau[:,None]
    inertia=jnp.asarray(env.q['inertia_diagonal']);torque=inertia*angular_acc+jnp.cross(x[:,10:13],inertia*x[:,10:13])
    thrust=env.q['mass']*jnp.sum(A*R[:,:,2],axis=1)
    allocation=jnp.vstack((jnp.ones(4),env.q['rotor_xy_offset']*env.mixing[:2],env.q['moment_coefficient']*env.mixing[2]))
    desired=jnp.c_[thrust,torque]@jnp.linalg.inv(allocation).T
    collective_headroom=.9*env.q['collective_thrust_max']
    desired=jnp.clip(desired,0.,env.fmax);desired*=jnp.minimum(1.,collective_headroom/jnp.maximum(desired.sum(axis=1),1e-8))[:,None]
    rotor=x[:,13:17]*2*jnp.pi/60;goal=jnp.sqrt(desired/env.kf)
    tau=jnp.where(goal>=rotor,env.q['motor_time_constant_up'],env.q['motor_time_constant_down'])
    factor=1+compensation*(1/(1-jnp.exp(-env.dt/tau))-1)
    target_rotor=jnp.clip(rotor+factor*(goal-rotor),0.,env.q['maximum_rotor_speed'])
    command=env.kf*target_rotor**2
    command=jnp.clip(command,0.,env.fmax);command*=jnp.minimum(1.,collective_headroom/jnp.maximum(command.sum(axis=1),1e-8))[:,None]
    return command,target


def to_latent(env,command):
    delta=command-env.hover
    return jnp.arctanh(jnp.clip(delta/jnp.where(delta>=0,env.fmax-env.hover,env.hover),-.99999,.99999))


def build_rollout(env,refs,durations,kp,rate_tau,compensation=1.):
    from motor_ppo.ppo import ActorCritic
    n=len(durations)
    network=ActorCritic(env.settings['initial_log_std'])
    @jax.jit
    def run(key,actor_params=None,beta=1.):
        state=env.reset(key,n);alive=jnp.ones(n,bool);success=jnp.zeros(n,bool)
        use_teacher=jax.random.uniform(jax.random.fold_in(key,123),(n,))<beta
        def step(carry,unused):
            state,alive,success,minimum=carry
            obs=env.observe(state);command,target=teacher_command(env,state,refs,durations,kp,rate_tau,compensation=compensation)
            latent=to_latent(env,command)
            expert_command=env.command(latent)
            if actor_params is not None:
                learner=network.apply({'params':actor_params},obs)[0]
                latent=jnp.where(use_teacher[:,None],latent,learner)
            def advance(operand):
                after,info=env.advance(*operand)
                return after,info['done'],info['success'],info['clearance'],info['actual_thrust'],info['command']
            after,done,passed,clear,actual,executed=jax.lax.cond(jnp.any(alive),advance,
                lambda operand:(operand[0],jnp.zeros(n,bool),jnp.zeros(n,bool),jnp.full(n,jnp.inf),env.actual_thrust(operand[0].physical),env.command(operand[1])),(state,latent))
            after=jax.tree.map(lambda a,b:jnp.where(alive.reshape((-1,)+(1,)*(a.ndim-1)),a,b),after,state)
            success=jnp.where(alive&done,passed,success)
            minimum=jnp.where(alive,jnp.minimum(minimum,clear),minimum)
            data=(obs,expert_command,state.physical,state.gate,alive,env.actual_thrust(state.physical),jnp.linalg.norm(state.physical[:,:3]-target[:,:3],axis=1))
            return (after,alive&~done,success,minimum),data
        final,data=jax.lax.scan(step,(state,alive,success,jnp.full(n,jnp.inf)),None,length=env.horizon)
        return final,data
    return run
