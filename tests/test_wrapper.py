"""Tests for environment wrappers."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chex import dataclass

from jaxtor.env.wrapper import Scale, TanhEnv
from jaxtor.sampler import Mc, VecMc


@dataclass
class Echo:
    """Observe each received action and never end an episode."""

    @dataclass
    class Step:
        """Transition whose observation is the received action."""

        nobs: chex.Array
        rew: chex.Array
        term: chex.Array
        trun: chex.Array

    def init(self, key: jax.Array) -> jax.Array:
        """Start from a zero observation."""
        return jnp.zeros(2)

    def reset(self, key: jax.Array, state: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Observe zeros."""
        return jnp.zeros(2), jnp.zeros(2)

    def step(
        self, key: jax.Array, act: jax.Array, state: jax.Array
    ) -> tuple[Step, jax.Array]:
        """Observe the received action."""
        false = jnp.array(False)
        return self.Step(nobs=act, rew=jnp.sum(act), term=false, trun=false), act

    def obs(self, state: jax.Array) -> jax.Array:
        """Read the last received action."""
        return state


def test_scale_maps_unit_actions_to_bounds():
    """-1, 0, and 1 reach low, the midpoint, and high in every dimension."""
    env = Scale(env=Echo(), low=np.array([-2.0, 0.0]), high=np.array([2.0, 1.0]))
    key = jax.random.key(0)
    acts = jnp.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])

    step = jax.vmap(env.step, in_axes=(None, 0, None))
    transition, state = jax.jit(step)(key, acts, env.init(key))

    np.testing.assert_allclose(transition.nobs, [[-2, 0], [0, 0.5], [2, 1]])
    np.testing.assert_array_equal(jax.vmap(env.obs)(state), transition.nobs)


def test_mc_records_unscaled_actions():
    """Transitions keep the given actions while the environment sees bounds."""
    env = Scale(env=Echo(), low=-3.0, high=1.0)
    mc = VecMc(mc=Mc(env=env, max_eps_len=4))
    keys = jax.random.split(jax.random.key(0), 2)
    state = mc.init(keys, jax.vmap(env.init)(keys))
    act = jnp.array([[0.5, -1.0], [1.0, 0.0]])

    transition, _ = jax.jit(mc.sample)(act, state)

    np.testing.assert_array_equal(transition.act, act)
    np.testing.assert_allclose(transition.nobs, [[0.0, -3.0], [1.0, -1.0]])


@pytest.mark.backend
def test_scale_steps_a_gymnax_box_env_like_matching_torques():
    """Scaled unit actions step Pendulum exactly like the matching torques."""
    gymnax = pytest.importorskip("jaxtor.env.gymnax")
    raw = gymnax.make("Pendulum-v1")
    space = raw.env.action_space(raw.params)
    env = Scale(env=raw, low=space.low, high=space.high)
    key = jax.random.key(0)
    state = raw.init(key)

    for act in (-1.0, 0.25, 1.0):
        scaled, _ = env.step(key, jnp.array([act]), state)
        direct, _ = raw.step(key, jnp.array([2.0 * act]), state)
        np.testing.assert_allclose(scaled.nobs, direct.nobs)
        np.testing.assert_allclose(scaled.rew, direct.rew)


@pytest.mark.parametrize(
    "low, high",
    [(1.0, 1.0), (np.array([-1.0, 2.0]), np.array([1.0, 2.0]))],
)
def test_scale_rejects_empty_bounds(low, high):
    """Every lower bound must lie below its upper bound."""
    with pytest.raises(ValueError, match="low must be less than high"):
        Scale(env=Echo(), low=low, high=high)


def test_tanh_env_applies_plain_tanh():
    """The environment receives exactly ``tanh(act)`` in the action's dtype."""
    env = TanhEnv(env=Echo())
    key = jax.random.key(0)
    act = jnp.array([-30.0, 1e-9])

    transition, state = jax.jit(env.step)(key, act, env.init(key))

    np.testing.assert_array_equal(transition.nobs, jnp.tanh(act))
    assert transition.nobs.dtype == act.dtype
    np.testing.assert_array_equal(env.obs(state), transition.nobs)


def test_tanh_env_composes_with_scale():
    """Squashed actions approach the scaled bounds and zero reaches the midpoint."""
    env = TanhEnv(env=Scale(env=Echo(), low=np.array([-2.0, 0.0]), high=2.0))
    key = jax.random.key(0)
    acts = jnp.array([[-30.0, -30.0], [0.0, 0.0], [30.0, 30.0]])

    step = jax.vmap(env.step, in_axes=(None, 0, None))
    transition, _ = jax.jit(step)(key, acts, env.init(key))

    np.testing.assert_allclose(transition.nobs, [[-2, 0], [0, 1], [2, 2]], atol=1e-6)


def test_mc_records_unsquashed_actions():
    """Transitions keep the given actions while the environment sees ``tanh``."""
    env = TanhEnv(env=Echo())
    mc = VecMc(mc=Mc(env=env, max_eps_len=4))
    keys = jax.random.split(jax.random.key(0), 2)
    state = mc.init(keys, jax.vmap(env.init)(keys))
    act = jnp.array([[-5.0, 0.2], [0.0, 3.0]])

    transition, _ = jax.jit(mc.sample)(act, state)

    np.testing.assert_array_equal(transition.act, act)
    np.testing.assert_array_equal(transition.nobs, jnp.tanh(act))
