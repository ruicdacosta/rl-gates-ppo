"""Pure batched motor dynamics, RK4, and racing/hover tasks.

Body FLU, world Z-up; quaternion xyzw; rotor state/commands RPM internally.
External actions are four independent thrust commands, never body-rate setpoints.
The audited SDF order is FR, BL, FL, BR; CCW motors have negative reaction yaw.
"""
from pathlib import Path
import yaml
import numpy as np
import jax
import jax.numpy as jnp
from flax import struct
from crazyflow.dynamics.first_principles.dynamics import dynamics
from configuration import load_config
from geometry import load_environment


def load_settings(path=None):
    root = Path(__file__).resolve().parents[1]
    settings = yaml.safe_load(Path(path or root/"config/ppo.yaml").read_text())
    return settings, load_config()


def rotation(q):
    """Body-to-world rotation, with explicit quaternion normalization."""
    q = q/jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = [q[..., i] for i in range(4)]
    return jnp.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                      2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                      2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3, 3))


@struct.dataclass
class State:
    physical: jax.Array  # p(3), v(3), q_xyzw(4), omega(3), motor_RPM(4)
    previous: jax.Array  # previous executed motor thrust / per-motor maximum
    gate: jax.Array
    steps: jax.Array
    returns: jax.Array
    lap_time: jax.Array


class MotorEnvironment:
    def __init__(self, settings, config=None):
        self.settings = dict(settings)
        self.config = config or load_config()
        q, o = self.config["quadrotor"], self.config["optimization"]
        self.q, self.o = q, o
        self.task = settings["task"]
        if self.task not in ("hover", "race"):
            raise ValueError("task must be hover or race")
        if settings.get("reward_objective")=="lap_time":
            if self.task!="race" or settings.get("gamma")!=1.:
                raise ValueError("The lap-time objective requires race and undiscounted gamma=1")
            if any(settings.get(k,0.)!=0 for k in ('progress_weight','body_rate_weight','motor_change_weight')):
                raise ValueError("Pure lap-time reward cannot include progress or regularization costs")
        self.dt, self.h = settings["policy_dt"], settings["physics_dt"]
        self.substeps = round(self.dt/self.h)
        if self.h <= 0 or self.substeps < 1 or not np.isclose(self.substeps*self.h, self.dt):
            raise ValueError("policy_dt must be a positive integer multiple of physics_dt")
        self.horizon = round(settings[f"{self.task}_seconds"]/self.dt)
        self.hover = q["mass"]*q["gravity"]/4
        self.fmax = q["individual_thrust_max"]
        self.kf = q["thrust_coefficient"]
        self.radius = q["collision_radius"]+o["safety_margin"]
        # Source SDF: FR(+x,-y), BL(-x,+y), FL(+x,+y), BR(-x,-y).
        self.mixing = jnp.array([[-1, 1, 1, -1], [-1, 1, -1, 1], [-1, -1, 1, 1]], dtype=jnp.float32)
        k_rpm = self.kf*(2*np.pi/60)**2
        inertia = jnp.diag(jnp.array(q["inertia_diagonal"], dtype=jnp.float32))
        params = dict(mass=q["mass"], L=q["rotor_xy_offset"], prop_inertia=0.,
                      gravity_vec=jnp.array([0., 0., -q["gravity"]]), J=inertia, J_inv=jnp.linalg.inv(inertia),
                      rpm2thrust=jnp.array([[0., 0., k_rpm]]),
                      rpm2torque=jnp.array([[0., 0., k_rpm*q["moment_coefficient"]]]),
                      mixing_matrix=self.mixing, drag_matrix=jnp.zeros((3, 3)),
                      rotor_dyn_coef=jnp.array([[1/q["motor_time_constant_up"], 0., 1/q["motor_time_constant_down"], 0.]]))
        self.physics_parameters = params
        def rhs_one(x, command):
            rpm = jnp.sqrt(jnp.maximum(command, 0)/self.kf)*60/(2*jnp.pi)
            dp, dq, dv, dw, dr = dynamics(x[:3], x[6:10], x[3:6], x[10:13], rpm, x[13:17], **params)
            return jnp.concatenate((dp, dv, dq, dw, dr))
        self.derivative = jax.jit(jax.vmap(rhs_one))
        def integrate(x, command):
            k1 = self.derivative(x, command)
            k2 = self.derivative(x+self.h*k1/2, command)
            k3 = self.derivative(x+self.h*k2/2, command)
            k4 = self.derivative(x+self.h*k3, command)
            y = x+self.h*(k1+2*k2+2*k3+k4)/6
            y = y.at[:, 6:10].set(y[:, 6:10]/jnp.maximum(jnp.linalg.norm(y[:, 6:10], axis=-1, keepdims=True), 1e-12))
            return y.at[:, 13:17].set(jnp.clip(y[:, 13:17], 0., q["maximum_rotor_speed"]*60/(2*jnp.pi)))
        self.integrate = jax.jit(integrate)
        self.environment = load_environment(self.config)
        gates = self.environment.gates
        self.centres = jnp.array([g.c for g in gates], dtype=jnp.float32)
        self.frames = jnp.array([g.R for g in gates], dtype=jnp.float32)
        self.openings = jnp.array([[g.w/2-self.radius, g.h/2-self.radius] for g in gates])
        self.exit_distance = self.radius+gates[-1].thickness/2+o["post_finish_extra_clearance"]
        if settings.get('potential_shaping',False):
            if settings.get('reward_objective')!='lap_time':
                raise ValueError('Course potential shaping requires the lap-time objective')
            centres=np.asarray(self.centres)
            mode=settings.get('potential_route','centre')
            points=centres.copy()
            if mode in ('left','right'):
                fraction=(-.65 if mode=='left' else .65)
                points+=np.asarray(self.frames)[:,:,1]*np.asarray(self.openings)[:,0,None]*fraction
            elif mode=='corner_cut':
                from scipy.optimize import minimize
                frames=np.asarray(self.frames);openings=np.asarray(self.openings)*.8
                start=np.asarray(self.config['environment']['initial_position'])
                def world(z):return centres+np.einsum('gij,gj->gi',frames[:,:,1:],z.reshape(-1,2))
                def length(z):return np.linalg.norm(np.diff(np.vstack((start,world(z))),axis=0),axis=-1).sum()
                solution=minimize(length,np.zeros(len(centres)*2),method='L-BFGS-B',bounds=[(-v,v) for v in openings.ravel()])
                if not solution.success:raise RuntimeError('Corner-cut guide optimization failed: '+solution.message)
                points=world(solution.x)
            elif mode not in ('centre','aperture'):
                raise ValueError('Unknown potential route '+mode)
            self.potential_points=jnp.array(points)
            legs=np.linalg.norm(np.diff(points,axis=0),axis=-1)
            self.remaining_legs=jnp.array(np.r_[np.cumsum(legs[::-1])[::-1],0.],dtype=jnp.float32)
            initial=np.asarray(self.config['environment']['initial_position'])
            initial_distance=np.linalg.norm(initial-points[0])
            if mode=='aperture':
                local=(initial-centres[0])@np.asarray(self.frames[0])
                excess=np.maximum(np.abs(local)-np.r_[0.,np.asarray(self.openings[0])],0.)
                initial_distance=np.linalg.norm(excess)
            length=float(initial_distance+legs.sum())
            self.potential_speed=length/settings['potential_reference_lap_s']
        self.target = jnp.array(settings["hover_target"], dtype=jnp.float32)
        if self.task == "race":
            self.box_centres = jnp.array([b.c for b in self.environment.boxes])
            self.box_rotations = jnp.array([b.R for b in self.environment.boxes])
            self.box_half = jnp.array([b.half for b in self.environment.boxes])
        self.reset = jax.jit(self._reset, static_argnums=(1,))
        self.observe = jax.jit(self._observe)
        self.advance = jax.jit(self._advance)
        self.step = jax.jit(self._step)

    def actual_thrust(self, x):
        return self.kf*(x[:, 13:17]*(2*jnp.pi/60))**2

    def integrate_state(self, x, command, state):
        return self.integrate(x, command)

    def delivered_thrust(self, x, state):
        return self.actual_thrust(x)

    def command(self, latent):
        # Hover-centred bounded actions retain access to [0, fmax] for each motor.
        a = jnp.tanh(latent)
        f = self.hover+a*jnp.where(a >= 0, self.fmax-self.hover, self.hover)
        # Common collective cap, with explicit saturation statistics.
        scale = jnp.minimum(1., self.q["collective_thrust_max"]/jnp.maximum(f.sum(-1, keepdims=True), 1e-8))
        return f*scale

    def _reset(self, key, n):
        keys = jax.random.split(key, 3 if self.task == "hover" else 8)
        centre = self.target if self.task == "hover" else jnp.array(self.config["environment"]["initial_position"])
        spread = self.settings["reset_position_std"] if self.task == "hover" else 0.
        p = centre+jax.random.normal(keys[0], (n, 3))*spread
        v = jax.random.normal(keys[1], (n, 3))*self.settings["reset_velocity_std"]
        gate = jnp.zeros(n, dtype=jnp.int32)
        if self.task == "race":
            # Training-only curriculum: sample approaches to every gate, while
            # retaining official-start episodes. Evaluation explicitly disables it.
            probability = self.settings.get("race_random_start_probability", 0.)
            use_gate = jax.random.uniform(keys[3], (n,)) < probability
            sampled = jax.random.randint(keys[4], (n,), 0, len(self.centres))
            normals = self.frames[sampled, :, 0]
            previous = jnp.maximum(sampled-1,0)
            anchor = self.centres[previous]+self.frames[previous,:,0]*(self.exit_distance+.04)
            anchor = jnp.where((sampled==0)[:,None],centre,anchor)
            fraction = .15+.65*jax.random.uniform(keys[5],(n,1))
            displacement = self.centres[sampled]-anchor
            approach = anchor+fraction*displacement
            p = jnp.where(use_gate[:, None], approach, p)
            initial_speed = .2+.5*jax.random.uniform(keys[6], (n, 1))
            direction = displacement/jnp.maximum(jnp.linalg.norm(displacement,axis=-1,keepdims=True),1e-6)
            v = jnp.where(use_gate[:, None], initial_speed*direction, v)
            gate = jnp.where(use_gate, sampled, gate)
        rv = jax.random.normal(keys[2], (n, 3))*self.settings["reset_attitude_std_rad"]
        angle = jnp.linalg.norm(rv, axis=-1, keepdims=True)
        quat = jnp.concatenate((rv*jnp.sinc(angle/(2*jnp.pi))/2, jnp.cos(angle/2)), axis=-1)
        rpm = jnp.full((n, 4), jnp.sqrt(self.hover/self.kf)*60/(2*jnp.pi))
        x = jnp.concatenate((p, v, quat, jnp.zeros((n, 3)), rpm), axis=-1)
        previous=jnp.full((n,4),self.hover/self.fmax)
        return State(x, previous, gate,
                     jnp.zeros(n, dtype=jnp.int32), jnp.zeros(n), jnp.zeros(n))

    def goals(self, state):
        n = len(state.gate)
        if self.task == "hover":
            return jnp.broadcast_to(self.target, (n, 2, 3)), jnp.broadcast_to(jnp.array([1., 0., 0.]), (n, 2, 3))
        ids = jnp.minimum(state.gate[:, None]+jnp.array([0, 1]), len(self.centres)-1)
        goals, normals = self.centres[ids], self.frames[ids, :, 0]
        # After the final plane, target the frame-exit clearance rather than turn back.
        goals = jnp.where((state.gate >= len(self.centres))[:, None, None],
                          goals+normals*(self.exit_distance+.2), goals)
        return goals, normals

    def _observe(self, state):
        x = state.physical
        R = rotation(x[:, 6:10])
        goals, normals = self.goals(state)
        vb = jnp.einsum('nji,nj->ni', R, x[:, 3:6])/3
        gp = jnp.einsum('nji,nkj->nki', R, goals-x[:, None, :3])/2
        gn = jnp.einsum('nji,nkj->nki', R, normals)
        obs = jnp.concatenate((vb, x[:, 10:13]/jnp.array(self.q["body_rate_max"]), R[:, :, :2].reshape(-1, 6),
                               gp.reshape(-1, 6), gn.reshape(-1, 6), 2*state.previous-1), axis=-1)
        if self.settings.get("observe_rpm", False):
            rpm_max = self.q["maximum_rotor_speed"]*60/(2*jnp.pi)
            obs = jnp.concatenate((obs, 2*x[:, 13:17]/rpm_max-1), axis=-1)
        return jnp.clip(jnp.nan_to_num(obs), -5., 5.)

    def course_potential(self, state):
        """Approximate remaining return; terminal potential is handled by advance.

        Complete-episode shaped return differs only by -Phi(initial state).
        Gate/finish bonuses are cancelled as they are collected, leaving local
        progress versus elapsed time. The nominal speed only scales this hint.
        """
        idx=jnp.minimum(state.gate,len(self.centres)-1)
        if self.settings.get('potential_route')=='aperture':
            local=jnp.einsum('ni,nij->nj',state.physical[:,:3]-self.centres[idx],self.frames[idx])
            half=jnp.concatenate((jnp.zeros((len(idx),1)),self.openings[idx]),axis=-1)
            approach=jnp.linalg.norm(jnp.maximum(jnp.abs(local)-half,0.),axis=-1)
        else:
            approach=jnp.linalg.norm(state.physical[:,:3]-self.potential_points[idx],axis=-1)
        distance=approach+self.remaining_legs[idx]
        remaining_time=jnp.where(state.gate<len(self.centres),distance/self.potential_speed,0.)
        return (self.settings['gate_reward']*(len(self.centres)-state.gate)
                +self.settings['finish_reward']-remaining_time)

    def clearance(self, p):
        ground = p[:, 2]-self.config["environment"]["ground_plane_z"]-self.radius
        if self.task == "hover":
            return ground
        local = jnp.einsum('nbi,bij->nbj', p[:, None, :]-self.box_centres, self.box_rotations)
        d = jnp.abs(local)-self.box_half
        signed = jnp.linalg.norm(jnp.maximum(d, 0), axis=-1)+jnp.minimum(jnp.max(d, axis=-1), 0)
        return jnp.minimum(ground, jnp.min(signed, axis=-1)-self.radius)

    def broadphase(self, physical):
        """Closest-box subset with a conservative bound on omitted boxes.

        Recompute once per policy action. All 1 ms checks remain active. The
        displacement bound uses initial speed plus the maximum possible force
        acceleration; overflow falls back to the full 44-box query.
        """
        p = physical[:, :3]
        local = jnp.einsum('nbi,bij->nbj', p[:,None,:]-self.box_centres, self.box_rotations)
        d = jnp.abs(local)-self.box_half
        signed = jnp.linalg.norm(jnp.maximum(d,0),axis=-1)+jnp.minimum(jnp.max(d,axis=-1),0)
        k = min(self.settings.get("collision_candidates",8),len(self.box_centres)-1)
        values, indices = jax.lax.top_k(-signed, k+1)
        max_acceleration = 4*(self.fmax+1e-5)/self.q["mass"]+self.q["gravity"]
        displacement = jnp.linalg.norm(physical[:,3:6],axis=-1)*self.dt+max_acceleration*self.dt**2+1e-4
        omitted_lower_bound = -values[:,-1]-displacement-self.radius
        return indices[:,:k], omitted_lower_bound

    def candidate_clearance(self, p, indices, omitted_lower_bound):
        def subset(points):
            local = jnp.einsum('nbi,nbij->nbj', points[:,None,:]-self.box_centres[indices],self.box_rotations[indices])
            d = jnp.abs(local)-self.box_half[indices]
            signed = jnp.linalg.norm(jnp.maximum(d,0),axis=-1)+jnp.minimum(jnp.max(d,axis=-1),0)
            ground = points[:,2]-self.config["environment"]["ground_plane_z"]-self.radius
            return jnp.minimum(jnp.minimum(ground,jnp.min(signed,axis=-1)-self.radius),omitted_lower_bound)
        return jax.lax.cond(jnp.any(omitted_lower_bound <= 0),self.clearance,subset,p)

    def policy_command(self, state, latent):
        command = self.command(latent)
        if self.settings.get("protect_motor_transient", False):
            from motor_il.tvlqr import limit_delivered
            if not self.settings.get("observe_rpm"):
                raise ValueError("Motor transient protection requires RPM observations")
            rpm = (self._observe(state)[:, -4:]+1)*self.q["maximum_rotor_speed"]*30/(2*jnp.pi)
            command, _ = limit_delivered(self, state.physical.at[:, 13:].set(rpm), command)
        return command

    def _advance(self, state, latent):
        command = self.policy_command(state, latent)
        old_goal = self.goals(state)[0][:, 0]
        before_distance = jnp.linalg.norm(state.physical[:, :3]-old_goal, axis=-1)
        if self.task == "race":
            candidates, omitted_bound = self.broadphase(state.physical)
        def substep(carry, tick):
            x, gate, crashed, lap, minimum = carry
            event_gate=jnp.full_like(gate,-1)
            event_time=jnp.full_like(lap,-1.)
            y = self.integrate_state(x, command, state)
            clear = self.candidate_clearance(y[:,:3],candidates,omitted_bound) if self.task == "race" else self.clearance(y[:,:3])
            R = rotation(y[:, 6:10])
            finite = jnp.all(jnp.isfinite(y), axis=-1)
            failed = (clear < -1e-5) | (~finite) | (R[:, 2, 2] < np.cos(np.deg2rad(self.o["tilt_limit_deg"])))
            failed |= jnp.any(jnp.abs(y[:, 10:13]) > jnp.array(self.q["body_rate_max"])+.001, axis=-1)
            failed |= self.delivered_thrust(y, state).sum(axis=-1) > self.q["collective_thrust_max"]+1e-5
            if self.o["velocity_limit"] is not None:
                failed |= jnp.linalg.norm(y[:, 3:6], axis=-1) > self.o["velocity_limit"]+.0001
            failed |= jnp.linalg.norm(y[:, :3]-old_goal, axis=-1) > (1.2 if self.task == "hover" else 10.)
            invalid = jnp.zeros_like(failed)
            if self.task == "race":
                # The lap clock stops at the last plane, but motion through the
                # finish frame must remain forward until the body clears it.
                failed |= (gate>=len(self.centres)) & ((y[:,3:6]@self.frames[-1,:,0]) < self.o['min_crossing_speed'])
                idx = jnp.minimum(gate, len(self.centres)-1)
                c, frame = self.centres[idx], self.frames[idx]
                a = jnp.einsum('ni,ni->n', x[:, :3]-c, frame[:, :, 0])
                b = jnp.einsum('ni,ni->n', y[:, :3]-c, frame[:, :, 0])
                alpha = jnp.clip(-a/jnp.maximum(b-a, 1e-9), 0., 1.)
                cross = x[:, :3]+alpha[:, None]*(y[:, :3]-x[:, :3])
                local = jnp.einsum('ni,nij->nj', cross-c, frame)
                inside = jnp.all(jnp.abs(local[:, 1:]) <= self.openings[idx], axis=-1)
                forward = (a <= 0) & (b > 0) & (gate < len(self.centres))
                invalid = forward & (~inside)
                if self.settings.get("terminate_on_missed_gate",False):
                    failed |= invalid  # Training curriculum; evaluation permits recovery.
                passed = forward & inside
                passed &= (gate < len(self.centres)) & (~crashed) & (~failed)
                event_gate=jnp.where(passed,gate,-1)
                event_time=jnp.where(passed,state.steps*self.dt+(tick+alpha)*self.h,-1.)
                lap = jnp.where(passed & (gate == len(self.centres)-1), state.steps*self.dt+(tick+alpha)*self.h, lap)
                gate += passed.astype(jnp.int32)
            flags = (clear < -1e-5).astype(jnp.int32)
            flags |= (~finite).astype(jnp.int32)*2
            flags |= (R[:,2,2]<np.cos(np.deg2rad(self.o['tilt_limit_deg']))).astype(jnp.int32)*4
            flags |= jnp.any(jnp.abs(y[:,10:13])>jnp.array(self.q['body_rate_max'])+.001,axis=-1).astype(jnp.int32)*8
            flags |= (self.delivered_thrust(y,state).sum(-1)>self.q['collective_thrust_max']+1e-5).astype(jnp.int32)*16
            if self.o['velocity_limit'] is not None:
                flags |= (jnp.linalg.norm(y[:,3:6],axis=-1)>self.o['velocity_limit']+.0001).astype(jnp.int32)*32
            flags |= (jnp.linalg.norm(y[:,:3]-old_goal,axis=-1)>(1.2 if self.task=='hover' else 10.)).astype(jnp.int32)*64
            if self.task=='race':
                flags |= ((gate>=len(self.centres))&((y[:,3:6]@self.frames[-1,:,0])<self.o['min_crossing_speed'])).astype(jnp.int32)*128
                if self.settings.get('terminate_on_missed_gate',False):flags |= invalid.astype(jnp.int32)*256
            return (y, gate, crashed | failed, lap, jnp.minimum(minimum, clear)), (invalid,y[:,:3],flags,event_gate,event_time)
        n = len(state.gate)
        (x, gate, crash, lap, clearance), (invalid_ticks,physics_positions,failure_ticks,event_gates,event_times) = jax.lax.scan(substep,
            (state.physical, state.gate, jnp.zeros(n, dtype=bool), state.lap_time, jnp.full(n, jnp.inf)), jnp.arange(self.substeps))
        steps = state.steps+1
        if self.task=='race':
            crash |= (gate>=len(self.centres)) & (steps*self.dt-lap>self.o['post_finish_max_time']+1e-5)
        failure_flags=jnp.bitwise_or.reduce(failure_ticks,axis=0)
        if self.task=='race':
            failure_flags |= ((gate>=len(self.centres)) & (steps*self.dt-lap>self.o['post_finish_max_time']+1e-5)).astype(jnp.int32)*512
        change = jnp.sum((command/self.fmax-state.previous)**2, axis=-1)
        error = jnp.linalg.norm(x[:, :3]-self.target, axis=-1)
        if self.task == "hover":
            reward = self.dt*(2.-4*error**2-.5*jnp.sum(x[:, 3:6]**2, axis=-1)-.02*jnp.sum(x[:, 10:13]**2, axis=-1)-.05*change)
            success = (steps >= self.horizon) & (error < .15) & (jnp.linalg.norm(x[:, 3:6], axis=-1) < .3) & (~crash)
        else:
            distance = jnp.linalg.norm(x[:, :3]-old_goal, axis=-1)
            error = distance  # Race diagnostics measure current-gate distance, not the hover target.
            charged_time=jnp.full(n,self.dt)
            if self.settings.get("reward_objective")=="lap_time":
                # Lap ends at the final plane; physical constraints remain active
                # until the sphere clears the frame. Charge fractional crossing time.
                charged_time=jnp.where(state.gate>=len(self.centres),0.,
                    jnp.where(gate>=len(self.centres),jnp.clip(lap-state.steps*self.dt,0.,self.dt),self.dt))
            reward = (self.settings.get('progress_weight',4.)*(before_distance-distance)
                      +self.settings.get('gate_reward',10.)*(gate-state.gate)
                      -self.settings.get('time_weight',.1)*charged_time
                      -self.dt*(self.settings.get('body_rate_weight',.01)*jnp.sum(x[:,10:13]**2,axis=-1)
                                +self.settings.get('motor_change_weight',.05)*change))
            signed = (x[:, :3]-self.centres[-1])@self.frames[-1, :, 0]
            success = (gate >= len(self.centres)) & (signed >= self.exit_distance) & (~crash)
        reward = jnp.nan_to_num(reward)+jnp.where(crash,-self.settings.get('failure_penalty',10.),0.)+jnp.where(success,self.settings.get('finish_reward',5.),0.)
        terminated = crash | success
        truncated = (steps >= self.horizon) & (~terminated)
        if self.settings.get('timeout_is_failure',False):
            reward-=jnp.where(truncated,self.settings.get('failure_penalty',10.),0.)
            terminated|=truncated
            truncated=jnp.zeros_like(truncated)
        done = terminated | truncated
        failure_flags |= ((steps>=self.horizon)&(~success)&(~crash)).astype(jnp.int32)*1024
        next_state = state.replace(physical=x, previous=command/self.fmax, gate=gate, steps=steps, returns=state.returns+reward, lap_time=lap)
        base_reward=reward
        if self.settings.get('potential_shaping',False):
            successor=jnp.where(terminated,0.,self.course_potential(next_state))
            reward=reward+self.settings['gamma']*successor-self.course_potential(state)
            next_state=next_state.replace(returns=state.returns+reward)
        info = dict(reward=reward, done=done, terminated=terminated, truncated=truncated, success=success, crash=crash,
                    failure_flags=failure_flags,
                    gate_crossing_times=jnp.max(jnp.where(event_gates[:,:,None]==jnp.arange(len(self.centres)),event_times[:,:,None],-1.),axis=0),
                    base_reward=base_reward,
                    invalid_gate_crossing=jnp.any(invalid_ticks,axis=0),
                    physics_positions=physics_positions,
                    episode_return=next_state.returns, episode_length=steps, gates=gate, lap_time=lap,
                    error=error, clearance=clearance, command=command, actual_thrust=self.delivered_thrust(x, state),
                    saturation=jnp.sum(command, axis=-1) >= self.q["collective_thrust_max"]-1e-6,
                    terminal_observation=self._observe(next_state))
        return next_state, info

    def _step(self, state, latent, key):
        next_state, info = self._advance(state, latent)
        fresh = self._reset(key, len(state.gate))
        next_state = jax.tree.map(lambda a, b: jnp.where(info["done"].reshape((-1,)+(1,)*(a.ndim-1)), b, a), next_state, fresh)
        return next_state, self._observe(next_state), info
