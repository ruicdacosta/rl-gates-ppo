from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from motor_il.disturbances import disturb, schedule


def test_event_counts_reproducibility_and_timing():
    group = jnp.repeat(jnp.arange(5), 128)
    events = schedule(jax.random.PRNGKey(824), group)
    np.testing.assert_array_equal(events, schedule(jax.random.PRNGKey(824), group))
    selected = events[:, :, 0] >= 0
    counts = np.asarray(selected.sum(1)).reshape(5, 128)
    assert (counts[:2] == 0).all() and (counts[2] == 1).all()
    assert (counts[3:] >= 2).all() and (counts[3:] <= 3).all()
    assert np.all((events[selected][:, 0] >= 10) & (events[selected][:, 0] <= 35))


def test_impulses_leave_history_untouched_and_respect_gate_and_duration():
    events = jnp.zeros((4, 6, 5)).at[:, 0].set(jnp.array([
        [10,0,.2,1,0], [10,1,-.1,1,0], [10,2,.4,1,1], [10,3,2.,5,0]]))
    x = jnp.zeros((4,17)).at[:,3].set(2.)
    s = SimpleNamespace(physical=x, schedule=events, gate=jnp.ones(4,jnp.int32),
                        age=jnp.full(4,10),level=jnp.ones(4))
    s.replace = lambda **kwargs: SimpleNamespace(**{**vars(s), **kwargs})
    after,active = disturb(s,.01)
    assert active.all()
    expected=x.at[0,4].set(.2).at[1,5].set(-.1).at[2,11].set(.4).at[3,4].set(.02)
    np.testing.assert_allclose(after.physical,expected)
    np.testing.assert_array_equal(disturb(s.replace(age=s.age+1),.01)[1],[False,False,False,True])
    assert not disturb(s.replace(age=s.age+5),.01)[1].any()
    assert not disturb(s.replace(gate=s.gate-1),.01)[1].any()
