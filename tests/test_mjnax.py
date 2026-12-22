"""Sampler tests for mjnax environments.

mjnax environments implement the ``Env`` protocol consumed by ``Mc``. Physics,
observation, reward, and termination parity belong to mjnax's own tests. Small
batches step C MuJoCo on CPU; the Warp test runs a large batch on a GPU.
"""

import chex
import jax
import jax.numpy as jnp
import jax.random as jrd
import pytest
from chex import dataclass

from jaxtor.sampler import Imc, Mc, Roll, VecMc

mjnax_env = pytest.importorskip("mjnax.env")
physics = pytest.importorskip("mjnax.env.physics")

pytestmark = pytest.mark.backend

N_ENVS = 4
N_ACT = 6
N_OBS = {"gymnasium/HalfCheetah-v5": 17, "playground/CheetahRun": 17}


@dataclass
class AgentState:
    key: chex.PRNGKey


class RandomAgent:
    """Agent sampling batched uniform actions."""

    State = AgentState

    def act(self, obs, state):
        key, act_key = jrd.split(state.key)
        act = jrd.uniform(act_key, (obs.shape[0], N_ACT), minval=-1.0, maxval=1.0)
        return act, AgentState(key=key)


def test_mc_truncation_carries_a_fresh_reset_observation():
    """A sampler limit keeps the true next observation and resets the env."""
    env = mjnax_env.make("gymnasium/HalfCheetah-v5", backend=physics.Mujoco)
    mc = Mc(max_eps_len=1, env=env)
    key = jrd.PRNGKey(0)
    state = mc.init(key, env.init(key))

    transition, state = jax.jit(mc.sample)(jnp.zeros(N_ACT), state)
    reset_obs = state.last_obs
    following, state = jax.jit(mc.sample)(jnp.zeros(N_ACT), state)

    assert transition.trun
    assert not transition.term
    assert state.eps_idx == 0
    assert not jnp.array_equal(transition.nobs, reset_obs)
    assert jnp.array_equal(reset_obs, following.obs)


@pytest.mark.parametrize("name", list(N_OBS))
def test_vec_mc_samples_batched_transitions(name):
    """VecMc maps init, reset, and step over a batch of environments."""
    env = mjnax_env.make(name, backend=physics.Mujoco)
    vec_mc = VecMc(mc=Mc(max_eps_len=2, env=env))
    keys = jrd.split(jrd.PRNGKey(1), N_ENVS)
    state = vec_mc.init(keys, jax.vmap(env.init)(keys))
    act = jnp.zeros((N_ENVS, N_ACT))

    sample = jax.jit(vec_mc.sample)
    first, state = sample(act, state)
    second, state = sample(act, state)
    third, state = sample(act, state)

    assert first.obs.shape == (N_ENVS, N_OBS[name])
    assert first.rew.shape == (N_ENVS,)
    assert not first.trun.any()
    assert second.trun.all()
    assert not jnp.array_equal(first.obs[0], first.obs[1])
    assert jnp.array_equal(state.last_obs, third.nobs)


def _roll(env, n_envs, seq_len, key):
    vec_mc = VecMc(mc=Mc(max_eps_len=1000, env=env))
    env_key, mc_key, agent_key = jrd.split(key, 3)
    env_keys = jrd.split(env_key, n_envs)
    mc_state = vec_mc.init(jrd.split(mc_key, n_envs), jax.vmap(env.init)(env_keys))
    imc = Imc(agent=RandomAgent(), mc=vec_mc)
    state = imc.init(mc=mc_state, agent=AgentState(key=agent_key))
    roll = Roll(imc=imc, seq_len=seq_len, seq_axis=1)
    return jax.jit(roll.sample)(state)


def test_roll_collects_cpu_sequences():
    """Imc, VecMc, and Roll collect a jitted sequence from C MuJoCo."""
    env = mjnax_env.make("playground/CheetahRun", backend=physics.Mujoco)
    seq, _ = _roll(env, N_ENVS, 8, jrd.PRNGKey(2))

    assert seq.obs.shape == (N_ENVS, 8, 17)
    assert seq.act.shape == (N_ENVS, 8, N_ACT)
    assert seq.rew.shape == (N_ENVS, 8)
    assert jnp.isfinite(seq.rew).all()


def test_roll_collects_warp_sequences():
    """Imc, VecMc, and Roll collect a large jitted batch on MuJoCo Warp.

    Playground tasks default to Warp with Playground's contact capacities.
    """
    pytest.importorskip("warp")
    if jax.default_backend() != "gpu":
        pytest.skip("MuJoCo Warp batches run on a GPU")
    env = mjnax_env.make("playground/CheetahRun")
    seq, _ = _roll(env, 256, 8, jrd.PRNGKey(3))

    assert seq.obs.shape == (256, 8, 17)
    assert seq.rew.shape == (256, 8)
    assert jnp.isfinite(seq.obs).all()
    assert jnp.isfinite(seq.rew).all()
