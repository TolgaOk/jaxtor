"""Exercise the SAC recipe's update and its learning on Pendulum."""

from __future__ import annotations

import inspect
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxtor.agent import combine, partition
from jaxtor.sampler import Roll

pytest.importorskip("equinox")
optax = pytest.importorskip("optax")
gymnasium = pytest.importorskip("jaxtor.env.gymnasium")
gymnax = pytest.importorskip("jaxtor.env.gymnax")
pytest.importorskip("tyro")

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "sac.py"


def assert_same(actual, expected, *, exact=False):
    """Compare numerical leaves, including typed PRNG keys."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        if exact or not jnp.issubdtype(a.dtype, jnp.inexact):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


class Pendulum:
    """Gymnax Pendulum behind the GymEnv attributes the recipe reads."""

    def __init__(self, env_id: str):
        self.env = gymnax.make(env_id)
        space = self.env.env.action_space(self.env.params)
        self.obs_shape = self.env.env.observation_space(self.env.params).shape
        self.act_shape = space.shape
        self.act_low = np.full(space.shape, space.low, dtype=np.float32)
        self.act_high = np.full(space.shape, space.high, dtype=np.float32)

    def init(self, key):
        """Initialize the pure environment."""
        return self.env.init(key)

    def reset(self, key, state):
        """Reset the pure environment."""
        return self.env.reset(key, state)

    def step(self, key, act, state):
        """Step the pure environment."""
        return self.env.step(key, act, state)

    def obs(self, state):
        """Read the current observation."""
        return self.env.obs(state)

    def close(self, state):
        """Release nothing; the environment holds no host resources."""


def closure(fn) -> dict:
    """Collect the free variables of ``fn`` and of the local functions it uses."""
    found: dict = {}
    todo = [fn]
    while todo:
        for name, value in inspect.getclosurevars(todo.pop()).nonlocals.items():
            if name not in found:
                found[name] = value
                if inspect.isfunction(value):
                    todo.append(value)
    return found


def capture(monkeypatch):
    """Record the compiled update and its closure without a public testing API."""
    compiled = {}
    jit = jax.jit

    def wrap(fn, *args, **kwargs):
        result = jit(fn, *args, **kwargs)
        if fn.__name__ == "update":
            compiled["update"] = result
            compiled["components"] = closure(fn)
        return result

    monkeypatch.setattr(jax, "jit", wrap)
    return compiled


def test_import_does_not_construct_an_experiment():
    """Importing definitions must not initialize an environment or any arrays."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import runpy
import sys
from unittest.mock import patch

with patch('jaxtor.env.gymnasium.make', side_effect=AssertionError('env init')), \
     patch('jax.random.key', side_effect=AssertionError('key init')):
    module = runpy.run_path(sys.argv[1])
assert 'train' in module
assert 'cfg' not in module
""",
            str(RECIPE),
        ],
        check=True,
        timeout=60,
    )


@pytest.fixture
def recipe(monkeypatch):
    """Fill the replay without learning, and capture the compiled update."""
    monkeypatch.setattr(gymnasium, "make", Pendulum)
    module = runpy.run_path(str(RECIPE))
    cfg = module["Config"](
        env_id="Pendulum-v1",
        n_steps=8,
        learning_starts=8,
        n_envs=2,
        n_eval_envs=2,
        seq_len=2,
        n_updates=2,
        capacity=32,
        batch_size=16,
        hidden_size=8,
        actor_lr=1e-3,
        critic_lr=2e-3,
        alpha_lr=5e-3,
        layer_norm=True,
        norm_obs=True,
        max_eps_len=200,
        eval_freq=4,
    )
    compiled = capture(monkeypatch)
    state = module["train"](cfg)
    return module, cfg, state, compiled["update"], compiled["components"]


def test_update_matches_independent_sac(recipe, monkeypatch):
    """Check soft targets, the update order, Polyak averaging, and all state."""
    module, cfg, state, update, c = recipe
    seq, sampled = c["roll"].sample(state.sample)
    seq = replace(
        seq,
        rew=jnp.array([[2.0, -3.0], [-1.0, 4.0]]),
        term=jnp.array([[False, True], [True, False]]),
        trun=jnp.array([[False, False], [False, True]]),
        nobs=seq.nobs + 0.7,
    )
    monkeypatch.setattr(Roll, "sample", lambda self, unused: (seq, sampled))
    agent, critic, norm, replay = c["agent"], c["critic"], c["norm"], c["replay"]
    actor_optim = optax.adam(cfg.actor_lr)
    critic_optim = optax.adam(cfg.critic_lr)
    alpha_optim = optax.adam(cfg.alpha_lr)
    target_entropy = -1.0

    def critics(feat, act, critic_state):
        """Evaluate both stacked critics on the same inputs."""
        q, _ = jax.vmap(critic.apply, in_axes=(None, None, 0))(feat, act, critic_state)
        return q

    @jax.jit
    def reference():
        stored = replay.add(seq, state.replay)
        key, batch_key, step_key = jax.random.split(state.key, 3)
        batch_keys = jax.random.split(batch_key, cfg.n_updates)
        step_keys = jax.random.split(step_key, cfg.n_updates)
        agent_state = sampled.agent
        critic_state, target_state = state.critic, state.target
        log_alpha = state.log_alpha
        actor_opt, critic_opt = state.actor_opt, state.critic_opt
        alpha_opt = state.alpha_opt
        metrics, terminal = [], []
        for i in range(cfg.n_updates):
            b = replay.sample(batch_keys[i], stored)
            next_key, act_key = jax.random.split(step_keys[i])
            alpha = jnp.exp(log_alpha)
            feat, _ = norm.apply(b.obs, agent_state.body.norm)
            nfeat, _ = norm.apply(b.nobs, agent_state.body.norm)
            successor, _ = agent.pi(b.nobs, agent_state)
            nact, nlogp = successor.sample_logp(next_key)
            soft = critics(nfeat, nact, target_state).min(axis=0) - alpha * nlogp
            y = b.rew + cfg.gamma * (1.0 - b.term) * soft

            critic_parts = partition(critic_state)

            def q_loss(params):
                q = critics(feat, b.act, combine(params, critic_parts.frozen))
                return 0.5 * jnp.sum(jnp.mean((q - y) ** 2, axis=1)), q

            (q_value, q), grads = jax.value_and_grad(q_loss, has_aux=True)(
                critic_parts.params
            )
            updates, critic_opt = critic_optim.update(
                grads, critic_opt, critic_parts.params
            )
            critic_state = combine(
                optax.apply_updates(critic_parts.params, updates),
                critic_parts.frozen,
            )
            agent_parts = partition(agent_state)

            def pi_loss(params):
                policy, _ = agent.pi(b.obs, combine(params, agent_parts.frozen))
                act, logp = policy.sample_logp(act_key)
                smaller = critics(feat, act, critic_state).min(axis=0)
                return jnp.mean(alpha * logp - smaller), logp

            (pi_value, logp), grads = jax.value_and_grad(pi_loss, has_aux=True)(
                agent_parts.params
            )
            updates, actor_opt = actor_optim.update(
                grads, actor_opt, agent_parts.params
            )
            agent_state = combine(
                optax.apply_updates(agent_parts.params, updates),
                agent_parts.frozen,
            )

            def a_loss(value):
                return -jnp.mean(jnp.exp(value) * (logp + target_entropy))

            updates, alpha_opt = alpha_optim.update(
                jax.grad(a_loss)(log_alpha), alpha_opt, log_alpha
            )
            log_alpha = optax.apply_updates(log_alpha, updates)
            target_state = jax.tree.map(
                lambda new, old: cfg.tau * new + (1.0 - cfg.tau) * old,
                critic_state,
                target_state,
            )
            metrics.append(
                dict(q_loss=q_value, pi_loss=pi_value, alpha=alpha, q=q.mean())
            )
            terminal.append(b.term.sum())

        agent_state = replace(
            agent_state, body=c["body"].update(seq.obs, agent_state.body)
        )
        expected = module["State"](
            sample=replace(sampled, agent=agent_state),
            critic=critic_state,
            target=target_state,
            log_alpha=log_alpha,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            alpha_opt=alpha_opt,
            replay=stored,
            episodes=c["episode_stats"].update(seq, state.episodes),
            eval_key=state.eval_key,
            key=key,
        )
        mean = jax.tree.map(lambda *steps: jnp.mean(jnp.stack(steps)), *metrics)
        return mean, expected, jnp.stack(terminal)

    expected_metrics, expected_state, terminal = reference()
    actual_metrics, actual_state = update(state)
    assert int(terminal.sum()) > 0
    assert_same(actual_metrics, expected_metrics)
    assert_same(actual_state, expected_state)
    assert not jnp.allclose(actual_state.log_alpha, state.log_alpha)
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(partition(state.sample.agent).params),
            jax.tree.leaves(partition(actual_state.sample.agent).params),
            strict=True,
        )
    )


def test_seed_replay_and_multiple_configs(capsys, monkeypatch):
    """One imported module can run independent configurations reproducibly."""
    monkeypatch.setattr(gymnasium, "make", Pendulum)
    module = runpy.run_path(str(RECIPE))
    cfg = module["Config"](
        env_id="Pendulum-v1",
        n_steps=16,
        learning_starts=8,
        n_envs=2,
        n_eval_envs=2,
        seq_len=2,
        capacity=32,
        batch_size=8,
        hidden_size=8,
        max_eps_len=200,
        eval_freq=4,
    )
    first = module["train"](cfg)
    output = capsys.readouterr().out
    other = module["train"](replace(cfg, seed=1))
    capsys.readouterr()
    replay = module["train"](cfg)
    assert capsys.readouterr().out == output
    assert output.count("step=") == 2
    assert_same(first, replay, exact=True)
    assert not np.array_equal(
        jax.random.key_data(first.key), jax.random.key_data(other.key)
    )


@pytest.mark.statistical
def test_pendulum_swings_up_within_10k_steps(capsys, monkeypatch):
    """Deterministic evaluation passes -200 within 10k environment steps."""
    monkeypatch.setattr(gymnasium, "make", Pendulum)
    module = runpy.run_path(str(RECIPE))
    cfg = module["Config"](
        env_id="Pendulum-v1",
        n_steps=10_000,
        learning_starts=1_000,
        n_eval_envs=50,
        max_eps_len=200,
        eval_freq=1_000,
    )

    module["train"](cfg)

    out = capsys.readouterr().out.splitlines()
    evals = [float(line.split("eval=")[1]) for line in out]
    assert len(evals) == 9
    assert max(evals) > -200
