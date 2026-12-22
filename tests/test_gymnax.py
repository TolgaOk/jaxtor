"""Reset and sampler contracts for the Gymnax adapter."""

import chex
import jax
import jax.numpy as jnp
import pytest

from jaxtor.sampler import Mc, VecMc

gymnax = pytest.importorskip("jaxtor.env.gymnax")
ENVS = pytest.importorskip("gymnax").registered_envs

pytestmark = pytest.mark.backend

GYMNAX_BUGS = {
    "MemoryChain-bsuite": (
        AssertionError,
        "#23: step_env calls get_obs before updating state",
    ),
    "SimpleBandit-bsuite": (
        IndexError,
        "#23: positional EnvState puts rewards into the inherited time field",
    ),
    "UmbrellaChain-bsuite": (TypeError, "#23: get_obs(state, key, params) takes a key"),
    "MNISTBandit-bsuite": (NotImplementedError, "#23: get_obs is not implemented"),
}


def cases(failing):
    """Mark known Gymnax bugs as strict expected failures."""
    return [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                raises=GYMNAX_BUGS[name][0],
                reason=GYMNAX_BUGS[name][1],
                strict=True,
            ),
        )
        if name in failing
        else name
        for name in ENVS
    ]


def test_reset_replaces_dirty_state_and_matches_observation():
    """An explicit reset clears elapsed time and returns the stored observation."""
    env = gymnax.make("CartPole-v1")
    init_key, step_key, reset_key = jax.random.split(jax.random.key(0), 3)
    state = env.init(init_key)
    _, dirty = env.step(step_key, jnp.array(0), state)

    obs, reset = jax.jit(env.reset)(reset_key, dirty)

    assert dirty.env.time == 1
    assert reset.env.time == 0
    assert jnp.array_equal(obs, env.obs(reset))
    assert env.env.observation_space(env.params).contains(obs)
    assert env.env.state_space(env.params).contains(reset.env)


def test_step_matches_the_wrapped_gymnax_transition():
    """The adapter changes boundary semantics, not Gymnax transition data."""
    env = gymnax.make("CartPole-v1")
    init_key, step_key = jax.random.split(jax.random.key(4))
    state = env.init(init_key)
    action = jnp.array(1)
    obs, raw_state, rew, done, _ = env.env.step_env(
        step_key,
        state.env,
        action,
        env.params,
    )
    expected_trun = raw_state.time >= env.params.max_steps_in_episode
    expected_term = done & ~expected_trun

    transition, next_state = jax.jit(env.step)(step_key, action, state)

    assert jnp.allclose(transition.nobs, obs)
    assert jnp.allclose(transition.rew, rew)
    assert transition.term == expected_term
    assert transition.trun == expected_trun
    chex.assert_trees_all_close(next_state.env, raw_state)


def test_mc_boundary_retains_successor_and_carries_reset_observation():
    """A truncated transition and the following reset observation stay distinct."""
    env = gymnax.make("CartPole-v1", max_steps_in_episode=1)
    mc = Mc(max_eps_len=1, env=env)
    key = jax.random.key(1)
    state = mc.init(key, env.init(key))

    transition, state = jax.jit(mc.sample)(jnp.array(0), state)
    reset_obs = state.last_obs
    following, state = jax.jit(mc.sample)(jnp.array(0), state)

    assert transition.trun
    assert state.eps_idx == 0
    assert jnp.array_equal(reset_obs, following.obs)
    assert jnp.array_equal(state.last_obs, env.obs(state.env))


def test_vecmc_resets_every_boundary_lane_under_jit():
    """Vectorized Gymnax states reset independently without losing batch axes."""
    n_envs = 3
    env = gymnax.make("CartPole-v1", max_steps_in_episode=1)
    mc = VecMc(mc=Mc(max_eps_len=1, env=env))
    key = jax.random.key(2)
    keys = jax.random.split(key, n_envs)
    state = mc.init(keys, jax.vmap(env.init)(keys))

    transition, state = jax.jit(mc.sample)(
        jnp.zeros(n_envs, dtype=jnp.int32),
        state,
    )

    assert jnp.all(transition.trun)
    assert jnp.all(state.eps_idx == 0)
    assert jnp.array_equal(state.last_obs, jax.vmap(env.obs)(state.env))


@pytest.mark.parametrize("name", cases({"SimpleBandit-bsuite"}))
def test_every_environment_samples_through_mc(name):
    """Every registered environment yields transitions shaped like its spaces."""
    env = gymnax.make(name)
    mc = Mc(env=env, max_eps_len=8)
    space = env.env.action_space(env.params)
    init_key, env_key, act_key = jax.random.split(jax.random.key(0), 3)
    state = mc.init(init_key, env.init(env_key))
    sample = jax.jit(mc.sample)

    for key in jax.random.split(act_key, 3):
        transition, state = sample(space.sample(key), state)

    obs_shape = tuple(env.env.observation_space(env.params).shape)
    assert jnp.shape(transition.nobs) == obs_shape
    assert jnp.shape(state.last_obs) == obs_shape


@pytest.mark.parametrize("name", cases(GYMNAX_BUGS))
def test_step_returns_the_next_state_observation(name):
    """A step's nobs is the observation of the state it returns."""
    env = gymnax.make(name)
    init_key, act_key, step_key = jax.random.split(jax.random.key(0), 3)
    state = env.init(init_key)
    act = env.env.action_space(env.params).sample(act_key)

    transition, state = env.step(step_key, act, state)

    chex.assert_trees_all_close(transition.nobs, env.obs(state))
