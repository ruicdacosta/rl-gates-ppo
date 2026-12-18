"""Per-episode physical uncertainty and noisy, delayed state observations.

Nominal MotorEnvironment remains the reference model. Four commands remain
nominal calibrated thrusts in N; uncertain thrust coefficients change delivery.
"""
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from crazyflow.dynamics.first_principles.dynamics import dynamics
from motor_ppo.environment import MotorEnvironment, State


@struct.dataclass
class RobustState(State):
    factors: jax.Array  # mass, inertia xyz, thrust x4, motor time constants up/down
    randomized: jax.Array
    noise_key: jax.Array
    delay: jax.Array
    history: jax.Array


class RobustEnvironment(MotorEnvironment):
    def __init__(self, settings, config=None, *, strength=1., nominal_fraction=.25):
        self.strength = float(strength)
        self.nominal_fraction = float(nominal_fraction)
        self.ranges = settings.get('robustness_randomization', {})
        if self.ranges.get('observation_delay_ms',[0,10]) not in ([0,10],[0,0]) or not np.isclose(settings['policy_dt'],.01):
            raise ValueError('This buffer supports no added delay or 0/10 ms at 100 Hz')
        if not 0 <= self.strength <= 1 or not 0 <= self.nominal_fraction <= 1:
            raise ValueError('Invalid randomization strength or nominal fraction')
        super().__init__(settings, config)
        self.random_integrate = jax.jit(jax.vmap(self._integrate_one))

    def _reset(self, key, n):
        base_key, selection, sample, noise, delay = jax.random.split(key, 5)
        base = super()._reset(base_key, n)
        active = jax.random.uniform(selection, (n,)) >= self.nominal_fraction
        u = jax.random.uniform(sample, (n, 19), minval=-1., maxval=1.)
        amplitude = self.strength * active[:, None]
        mass = 1 + self.ranges.get('mass_uniform_fraction',.10) * amplitude * u[:, :1]
        inertia = mass * (1 + self.ranges.get('inertia_extra_uniform_fraction',.05) * amplitude * u[:, 1:4])
        common_thrust = 1 + self.ranges.get('shared_thrust_uniform_fraction',.05) * amplitude * u[:, 4:5]
        thrust = common_thrust * (1 + self.ranges.get('motor_thrust_uniform_fraction',.02) * amplitude * u[:, 5:9])
        tau = 1 + self.ranges.get('motor_time_constants_uniform_fraction',.15) * amplitude * u[:, 9:11]
        factors = jnp.concatenate((mass, inertia, thrust, tau), axis=-1)
        physical = base.physical.at[:, :3].add(self.ranges.get('start_position_uniform_m',.02) * amplitude * u[:, 11:14])
        physical = physical.at[:, 3:6].add(self.ranges.get('start_velocity_extra_uniform_m_s',.10) * amplitude * u[:, 14:17])
        # Additional attitude perturbation: uniform rotation vector, each axis ±3°.
        rv = np.deg2rad(self.ranges.get('start_attitude_extra_uniform_deg',3.)) * amplitude * jax.random.uniform(jax.random.fold_in(sample, 1), (n,3), minval=-1., maxval=1.)
        angle = jnp.linalg.norm(rv, axis=-1, keepdims=True)
        dq = jnp.concatenate((rv*jnp.sinc(angle/(2*jnp.pi))/2,jnp.cos(angle/2)),axis=-1)
        q = physical[:,6:10]
        combined = jnp.concatenate((q[:,3:4]*dq[:,:3]+dq[:,3:4]*q[:,:3]+jnp.cross(q[:,:3],dq[:,:3]),
                                    q[:,3:4]*dq[:,3:4]-jnp.sum(q[:,:3]*dq[:,:3],axis=-1,keepdims=True)),axis=-1)
        physical = physical.at[:,6:10].set(combined)
        state = RobustState(**{name:getattr(base,name) for name in State.__dataclass_fields__},
                            factors=factors, randomized=active, noise_key=jax.random.split(noise,n),
                            delay=(active & (jax.random.uniform(delay,(n,)) < .5*self.strength)
                                   & (self.ranges.get('observation_delay_ms',[0,10])[-1]>0)).astype(jnp.int32),
                            history=jnp.zeros((n,2,32 if self.settings.get("observe_rpm") else 28)))
        state = state.replace(physical=physical)
        obs = self._measurement(state)
        return state.replace(history=jnp.repeat(obs[:,None,:],2,axis=1))

    def _measurement(self, state):
        keys = jax.vmap(jax.random.fold_in)(state.noise_key,state.steps)
        noise = jax.vmap(lambda k:jax.random.normal(k,(12,)))(keys)
        amplitude = self.strength*state.randomized[:,None]
        x = state.physical
        measured = x.at[:,:3].add(amplitude*self.ranges.get('measured_position_gaussian_std_m',.005)*noise[:,:3])
        measured = measured.at[:,3:6].add(amplitude*self.ranges.get('measured_velocity_gaussian_std_m_s',.03)*noise[:,3:6])
        measured = measured.at[:,10:13].add(amplitude*self.ranges.get('measured_body_rate_gaussian_std_rad_s',.02)*noise[:,6:9])
        rv = amplitude*np.deg2rad(self.ranges.get('measured_attitude_gaussian_std_deg',.5))*noise[:,9:12]
        angle=jnp.linalg.norm(rv,axis=-1,keepdims=True)
        dq=jnp.concatenate((rv*jnp.sinc(angle/(2*jnp.pi))/2,jnp.cos(angle/2)),axis=-1)
        q=x[:,6:10]
        combined=jnp.concatenate((q[:,3:4]*dq[:,:3]+dq[:,3:4]*q[:,:3]+jnp.cross(q[:,:3],dq[:,:3]),
                                  q[:,3:4]*dq[:,3:4]-jnp.sum(q[:,:3]*dq[:,:3],axis=-1,keepdims=True)),axis=-1)
        measured=measured.at[:,6:10].set(combined)
        return super()._observe(state.replace(physical=measured))

    def _observe(self, state):
        return state.history[jnp.arange(len(state.gate)),state.delay]

    def _advance(self, state, latent):
        next_state, info = super()._advance(state, latent)
        measured = self._measurement(next_state)
        next_state = next_state.replace(history=jnp.stack((measured,state.history[:,0]),axis=1))
        info['terminal_observation'] = self._observe(next_state)
        return next_state, info

    def _integrate_one(self, x, command, factors):
        p = dict(self.physics_parameters)
        p['mass'] = p['mass']*factors[0]
        p['J'] = jnp.diag(jnp.array(self.q['inertia_diagonal'])*factors[1:4])
        p['J_inv'] = jnp.diag(1/jnp.diag(p['J']))
        p['rpm2thrust'] = jnp.broadcast_to(p['rpm2thrust'],(4,3))*factors[4:8,None]
        p['rpm2torque'] = jnp.broadcast_to(p['rpm2torque'],(4,3))*factors[4:8,None]
        p['rotor_dyn_coef'] = p['rotor_dyn_coef']/jnp.array([[factors[8],1.,factors[9],1.]])
        rpm = jnp.sqrt(jnp.maximum(command,0)/self.kf)*60/(2*jnp.pi)
        def rhs(y):
            dp,dq,dv,dw,dr = dynamics(y[:3],y[6:10],y[3:6],y[10:13],rpm,y[13:17],**p)
            return jnp.concatenate((dp,dv,dq,dw,dr))
        k1=rhs(x); k2=rhs(x+self.h*k1/2); k3=rhs(x+self.h*k2/2); k4=rhs(x+self.h*k3)
        y=x+self.h*(k1+2*k2+2*k3+k4)/6
        y=y.at[6:10].set(y[6:10]/jnp.maximum(jnp.linalg.norm(y[6:10]),1e-12))
        return y.at[13:17].set(jnp.clip(y[13:17],0.,self.q['maximum_rotor_speed']*60/(2*jnp.pi)))

    def integrate_state(self, x, command, state):
        return self.random_integrate(x,command,state.factors)

    def delivered_thrust(self, x, state):
        return self.actual_thrust(x)*state.factors[:,4:8]

    def broadphase(self, physical):
        indices, bound = super().broadphase(physical)
        # Preserve the conservative bound at maximum thrust gain and minimum mass.
        maximum_gain=(1+self.ranges.get('shared_thrust_uniform_fraction',.05))*(1+self.ranges.get('motor_thrust_uniform_fraction',.02))
        minimum_mass=1-self.ranges.get('mass_uniform_fraction',.10)
        extra = 4*(self.fmax+1e-5)/self.q['mass']*(maximum_gain/minimum_mass-1)*self.dt**2
        return indices,bound-extra
