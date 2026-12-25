"""Exercise the PQN recipe's update and its value on an unending probe."""

from __future__ import annotations

import inspect
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chex import dataclass

from jaxtor.agent import combine, partition
from jaxtor.sampler import Roll

pytest.importorskip("equinox")
optax = pytest.importorskip("optax")
pytest.importorskip("rlax")
gymnax = pytest.importorskip("jaxtor.env.gymnax")
pytest.importorskip("tyro")

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "pqn.py"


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


class Unending:
    """Pay a unit reward forever; only the sampler's time limit ends episodes.

    Correct truncation handling bootstraps every cut, so all action values
    reach ``rew / (1 - gamma)``. Treating cuts as terminal stops far lower.
    """

    @dataclass
    class Step:
        """Unit-reward transition that never terminates."""

        nobs: jax.Array
        rew: jax.Array
        term: jax.Array
        trun: jax.Array

    env = SimpleNamespace(
        observation_space=lambda params: SimpleNamespace(shape=(1,)),
        action_space=lambda params: SimpleNamespace(n=2),
    )
    params = None

    def init(self, key):
        """Return an empty state."""
        return jnp.zeros(())

    def reset(self, key, state):
        """Observe the constant zero feature."""
        return jnp.zeros(1), state

    def step(self, key, act, state):
        """Pay one and continue."""
        step = self.Step(
            nobs=jnp.zeros(1),
            rew=jnp.array(1.0),
            term=jnp.array(False),
            trun=jnp.array(False),
        )
        return step, state


def capture(monkeypatch):
    """Record the compiled update and its closure without a public testing API."""
    compiled = {}
    jit = jax.jit

    def wrap(fn, *args, **kwargs):
        result = jit(fn, *args, **kwargs)
        if fn.__name__ == "update":
            compiled["update"] = result
            compiled["components"] = inspect.getclosurevars(fn).nonlocals
        return result

    monkeypatch.setattr(jax, "jit", wrap)
    return compiled


def with_eps(sample, eps):
    """Replace the greedy policy's exploration probability."""
    agent = sample.agent
    return replace(sample, agent=replace(agent, policy=replace(agent.policy, eps=eps)))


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

with patch('jaxtor.env.gymnax.make', side_effect=AssertionError('environment init')), \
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
    """Capture the local compiled update without adding a public testing API."""
    module = runpy.run_path(str(RECIPE))
    cfg = module["Config"](
        n_iters=0,
        n_envs=2,
        n_eval_envs=2,
        seq_len=4,
        n_epochs=3,
        n_batches=2,
        hidden_size=8,
        max_eps_len=8,
        lr=0.05,
        max_grad_norm=0.1,
    )
    compiled = capture(monkeypatch)
    state = module["train"](cfg)
    return module, cfg, state, compiled["update"], compiled["components"]


def test_update_matches_independent_pqn(recipe, monkeypatch):
    """Check exploration, Q(λ) boundaries, and all committed state."""
    module, cfg, state, update, c = recipe
    state = replace(state, sample=with_eps(state.sample, jnp.array(0.5)))
    iteration = jnp.asarray(3)
    seq, sampled = c["roll"].sample(state.sample)
    seq = replace(
        seq,
        rew=jnp.array([[2.0, -3.0, 7.0, -1.0], [-2.0, 4.0, -5.0, 3.0]]),
        term=jnp.array([[False, True, False, False], [False, False, False, True]]),
        trun=jnp.array([[False, False, True, False], [False, True, False, False]]),
        nobs=seq.nobs + 0.7,
    )
    monkeypatch.setattr(
        Roll,
        "sample",
        lambda self, given: (seq, with_eps(sampled, given.agent.policy.eps)),
    )
    explored = with_eps(sampled, c["eps"](iteration))
    parts = partition(explored.agent)
    n_steps = cfg.n_iters * cfg.n_epochs * cfg.n_batches
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.radam(optax.linear_schedule(cfg.lr, 0.0, n_steps)),
    )

    @jax.jit
    def reference():
        rew = cfg.rew_scale * seq.rew
        successor, _ = c["agent"].pi(seq.nobs, explored.agent)
        nq = successor.q.max(axis=-1)
        tail = nq[:, -1]
        returns = []
        for t in reversed(range(cfg.seq_len)):
            discount = cfg.gamma * (~seq.term[:, t])
            trace = cfg.trace_lambda * (~(seq.term[:, t] | seq.trun[:, t]))
            tail = rew[:, t] + discount * ((1 - trace) * nq[:, t] + trace * tail)
            returns.append(tail)
        batch = module["Batch"](
            obs=seq.obs,
            act=seq.act,
            ret=jnp.stack(returns[::-1], axis=1),
        )

        def loss(params, b):
            greedy, _ = c["agent"].pi(b.obs, combine(params, parts.frozen))
            onehot = jax.nn.one_hot(b.act, greedy.q.shape[-1])
            q = jnp.sum(greedy.q * onehot, axis=-1)
            td = 0.5 * jnp.mean((q - b.ret) ** 2)
            return td, dict(loss=td, q=q.mean())

        def minibatch(carry, b):
            params, opt = carry
            (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, b)
            updates, opt = optimizer.update(grads, opt, params)
            return (optax.apply_updates(params, updates), opt), metrics

        def epoch(carry, key):
            return jax.lax.scan(minibatch, carry, c["batches"].shuffle(key, batch))

        key, shuffle_key = jax.random.split(state.key)
        (params, opt), metrics = jax.lax.scan(
            epoch,
            (parts.params, state.opt),
            jax.random.split(shuffle_key, cfg.n_epochs),
        )
        expected = module["State"](
            sample=replace(explored, agent=combine(params, parts.frozen)),
            eval=state.eval,
            opt=opt,
            episodes=c["episode_stats"].update(seq, state.episodes),
            key=key,
        )
        return jax.tree.map(jnp.mean, metrics), expected

    expected_metrics, expected_state = reference()
    actual_metrics, actual_state = update(state, iteration)
    assert float(actual_state.sample.agent.policy.eps) == cfg.eps_start
    assert_same(actual_metrics, expected_metrics)
    assert_same(actual_state, expected_state)
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(parts.params),
            jax.tree.leaves(partition(actual_state.sample.agent).params),
            strict=True,
        )
    )


def test_seed_replay_and_multiple_configs(capsys):
    """One imported module can run independent configurations reproducibly."""
    module = runpy.run_path(str(RECIPE))
    cfg = module["Config"](
        n_iters=2,
        n_envs=2,
        n_eval_envs=2,
        seq_len=4,
        n_epochs=1,
        n_batches=2,
        hidden_size=8,
        max_eps_len=8,
        eval_freq=1,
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
def test_unending_probe_reaches_the_bootstrapped_value(monkeypatch):
    """Cut-only episodes give Q = rew_scale / (1 - gamma), not the cut-off value."""
    monkeypatch.setattr(gymnax, "make", lambda env_id: Unending())
    module = runpy.run_path(str(RECIPE))
    cfg = module["Config"](
        n_iters=150,
        n_envs=4,
        n_eval_envs=1,
        seq_len=16,
        n_epochs=2,
        n_batches=2,
        hidden_size=16,
        lr=3e-3,
        gamma=0.9,
        max_eps_len=5,
        eval_freq=1_000,
    )
    compiled = capture(monkeypatch)
    state = module["train"](cfg)
    agent = compiled["components"]["agent"]

    greedy, _ = agent.pi(jnp.zeros((1, 1)), state.sample.agent)

    bootstrapped = cfg.rew_scale / (1 - cfg.gamma)
    remaining = np.arange(1, cfg.max_eps_len + 1)
    stopped = np.mean(cfg.rew_scale * (1 - cfg.gamma**remaining) / (1 - cfg.gamma))
    assert stopped < 0.3 * bootstrapped
    np.testing.assert_allclose(greedy.q, bootstrapped, rtol=0.1)
