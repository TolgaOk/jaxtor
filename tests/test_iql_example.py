"""Exercise the IQL example's dataset preparation, its update, and its weighting."""

from __future__ import annotations

import inspect
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chex import dataclass

from jaxtor.agent import combine, partition

pytest.importorskip("equinox")
optax = pytest.importorskip("optax")
data_api = pytest.importorskip("mjnax.data")
pytest.importorskip("tyro")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "iql.py"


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


@dataclass
class Step:
    """Outcome of one bandit step."""

    nobs: chex.Array
    rew: chex.Array
    term: chex.Array
    trun: chex.Array


class Bandit:
    """One-step task penalizing 100 times the squared distance to half the obs."""

    def init(self, key):
        """Draw an observation."""
        return jax.random.uniform(key, (1,), minval=-1.0, maxval=1.0)

    def reset(self, key, state):
        """Draw a fresh observation."""
        obs = self.init(key)
        return obs, obs

    def step(self, key, act, state):
        """Penalize the distance to half the observation, then terminate."""
        rew = -100.0 * jnp.sum((act - 0.5 * state) ** 2)
        out = Step(nobs=state, rew=rew, term=jnp.array(True), trun=jnp.array(False))
        return out, state


class Recorded:
    """Transitions recorded on the bandit, read like ``mjnax.data.Dataset``."""

    def __init__(self, data):
        self.data = data

    def make(self):
        """Build the environment of the transitions."""
        return Bandit()


def random_data(n: int, seed: int):
    """Random bandit-shaped transitions with terminations and time limits."""
    rng = np.random.default_rng(seed)
    return data_api.Transitions(
        obs=rng.uniform(-1, 1, (n, 1)).astype(np.float32),
        act=rng.uniform(-1.2, 1.2, (n, 1)).astype(np.float32),
        nobs=rng.uniform(-1, 1, (n, 1)).astype(np.float32),
        rew=rng.normal(size=n).astype(np.float32),
        term=np.arange(n) % 5 == 0,
        trun=np.arange(n) % 13 == 12,
    )


def episodes(rng, ends):
    """Concatenate random-walk episodes, each ending by ``term``, ``trun``, or not."""
    parts = []
    for length, end in ends:
        walk = rng.normal(size=(length + 1, 2)).cumsum(axis=0).astype(np.float32)
        last = np.arange(length) == length - 1
        parts.append(
            data_api.Transitions(
                obs=walk[:-1],
                act=rng.uniform(-1.2, 1.2, (length, 1)).astype(np.float32),
                nobs=walk[1:],
                rew=rng.normal(size=length).astype(np.float32),
                term=last & (end == "term"),
                trun=last & (end == "trun"),
            )
        )
    return jax.tree.map(lambda *xs: np.concatenate(xs), *parts)


def d4rl_reference(raw):
    """D4RL's ``qlearning_dataset``, then IQL's dataset and ``normalize``, as loops."""
    obs, nobs, act, rew, term = [], [], [], [], []
    for i in range(len(raw.rew) - 1):
        if raw.trun[i]:
            continue
        obs.append(raw.obs[i])
        nobs.append(raw.obs[i + 1])
        act.append(raw.act[i])
        rew.append(raw.rew[i])
        term.append(bool(raw.term[i]))
    obs, nobs, rew, term = map(np.array, (obs, nobs, rew, term))
    act = np.clip(np.array(act), -(1 - 1e-5), 1 - 1e-5)
    dones = np.zeros_like(rew)
    for i in range(len(dones) - 1):
        dones[i] = np.linalg.norm(obs[i + 1] - nobs[i]) > 1e-6 or term[i]
    dones[-1] = 1
    returns, total = [], 0.0
    for r, done in zip(rew, dones, strict=True):
        total += r
        if done:
            returns.append(total)
            total = 0.0
    rew = rew / (max(returns) - min(returns)) * 1000.0
    return obs, act, nobs, rew, term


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
    """Record the closure of the compiled update without a public testing API."""
    compiled = {}
    jit = jax.jit

    def wrap(fn, *args, **kwargs):
        if fn.__name__ == "update":
            compiled["components"] = closure(fn)
        return jit(fn, *args, **kwargs)

    monkeypatch.setattr(jax, "jit", wrap)
    return compiled


def returns(output: str) -> list[float]:
    """Read the evaluation returns printed by the example."""
    return [float(line.split("return=")[1].split()[0]) for line in output.splitlines()]


def test_import_does_not_construct_an_experiment():
    """Importing definitions must not load a dataset or initialize any arrays."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import runpy
import sys
from unittest.mock import patch

with patch('mjnax.data.load', side_effect=AssertionError('dataset load')), \
     patch('jax.random.key', side_effect=AssertionError('key init')):
    module = runpy.run_path(sys.argv[1])
assert 'train' in module
assert 'cfg' not in module
""",
            str(EXAMPLE),
        ],
        check=True,
        timeout=60,
    )


def test_dataset_follows_d4rl_and_iql_preparation():
    """Time limits drop, actions clip, and rewards scale over trajectory returns."""
    module = runpy.run_path(str(EXAMPLE))
    ends = [(5, "term"), (4, "trun"), (6, "none"), (3, "trun"), (7, "term"), (4, "")]
    raw = episodes(np.random.default_rng(0), ends)

    actual = module["q_learning"](raw)
    obs, act, nobs, rew, term = d4rl_reference(raw)

    assert len(actual.rew) == len(raw.rew) - 3
    np.testing.assert_array_equal(actual.obs, obs)
    np.testing.assert_array_equal(actual.act, act)
    np.testing.assert_array_equal(actual.nobs, nobs)
    np.testing.assert_array_equal(actual.term, term)
    np.testing.assert_allclose(actual.rew, rew, rtol=1e-5)
    assert actual.rew.dtype == np.float32
    assert np.abs(actual.act).max() < 1 < np.abs(raw.act).max()


@pytest.fixture
def recipe(monkeypatch):
    """Train briefly on random transitions, and capture the components."""
    raw = random_data(64, 0)
    monkeypatch.setattr(data_api, "load", lambda name: Recorded(raw))
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](
        dataset="d4rl/hopper-medium-v2",
        n_steps=40,
        batch_size=16,
        hidden_size=8,
        actor_lr=1e-3,
        value_lr=2e-3,
        critic_lr=5e-3,
        n_eval_envs=2,
        max_eps_len=5,
        eval_freq=20,
    )
    compiled = capture(monkeypatch)
    state = module["train"](cfg)
    c = compiled["components"]
    items = jax.tree.map(jnp.asarray, module["q_learning"](raw))
    return cfg, state, c, c["replay"].add(items, c["replay"].init(items))


def test_gradient_steps_match_independent_iql(recipe):
    """Check the expectile value, the advantage weights, the targets, and the order."""
    cfg, state, c, stored = recipe
    agent, value, critic, replay = (
        c[name] for name in ("agent", "value", "critic", "replay")
    )
    schedule = optax.cosine_decay_schedule(-cfg.actor_lr, cfg.n_steps)
    actor_optim = optax.chain(optax.scale_by_adam(), optax.scale_by_schedule(schedule))
    value_optim = optax.adam(cfg.value_lr)
    critic_optim = optax.adam(cfg.critic_lr)
    state = replace(state, actor_opt=actor_optim.init(partition(state.actor).params))
    terminal = []

    def critics(obs, act, critic_state):
        """Evaluate both stacked critics on the same inputs."""
        values, _ = jax.vmap(critic.apply, in_axes=(None, None, 0))(
            obs, act, critic_state
        )
        return values

    def adam(optim, loss, parts, opt):
        """Take one optimizer step on the trainable partition."""
        grads = jax.grad(lambda params: loss(combine(params, parts.frozen)))(
            parts.params
        )
        updates, opt = optim.update(grads, opt, parts.params)
        return combine(optax.apply_updates(parts.params, updates), parts.frozen), opt

    def reference(s):
        """IQL's update, written out with the example's networks."""
        key, batch_key = jax.random.split(s.key)
        b = replay.sample(batch_key, stored)
        terminal.append(int(b.term.sum()))
        tq = critics(b.obs, b.act, s.target).min(axis=0)

        def v_loss(value_state):
            v, _ = value.apply(b.obs, value_state)
            return jnp.mean(jnp.where(tq > v, 0.7, 0.3) * (tq - v) ** 2)

        value_state, value_opt = adam(
            value_optim, v_loss, partition(s.value), s.value_opt
        )
        v, _ = value.apply(b.obs, value_state)
        weight = jnp.minimum(jnp.exp(3.0 * (tq - v)), 100.0)

        def pi_loss(actor_state):
            policy, _ = agent.pi(b.obs, actor_state)
            return -jnp.mean(weight * policy.evaluate(b.act).logp)

        actor_state, actor_opt = adam(
            actor_optim, pi_loss, partition(s.actor), s.actor_opt
        )
        nv, _ = value.apply(b.nobs, value_state)
        y = b.rew + 0.99 * (1.0 - b.term) * nv

        def q_loss(critic_state):
            residual = critics(b.obs, b.act, critic_state) - y
            return jnp.mean(jnp.sum(residual**2, axis=0))

        critic_state, critic_opt = adam(
            critic_optim, q_loss, partition(s.critic), s.critic_opt
        )
        target = jax.tree.map(
            lambda p, t: 0.005 * p + 0.995 * t, critic_state, s.target
        )
        return replace(
            s,
            actor=actor_state,
            value=value_state,
            critic=critic_state,
            target=target,
            actor_opt=actor_opt,
            value_opt=value_opt,
            critic_opt=critic_opt,
            key=key,
        )

    step = jax.jit(lambda s: c["gradient_step"](s, stored)[0])
    actual = state
    for _ in range(2):
        expected = reference(actual)
        actual = step(actual)
        assert_same(actual, expected)

    assert sum(terminal) > 0
    assert not np.array_equal(
        actual.actor.policy.log_scale.params.value.value,
        state.actor.policy.log_scale.params.value.value,
    )


def test_seed_replay_and_dataset_check(capsys, monkeypatch):
    """Runs replay exactly, print one line per evaluation, and need D4RL data."""
    raw = random_data(64, 1)
    monkeypatch.setattr(data_api, "load", lambda name: Recorded(raw))
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](
        dataset="d4rl/hopper-medium-v2",
        n_steps=40,
        batch_size=8,
        hidden_size=8,
        n_eval_envs=2,
        max_eps_len=5,
        eval_freq=20,
    )
    first = module["train"](cfg)
    output = capsys.readouterr().out
    other = module["train"](replace(cfg, seed=1))
    capsys.readouterr()
    again = module["train"](cfg)

    assert capsys.readouterr().out == output
    assert output.count("step=") == 2
    assert_same(first, again, exact=True)
    assert not np.array_equal(
        jax.random.key_data(first.key), jax.random.key_data(other.key)
    )
    with pytest.raises(ValueError, match="D4RL"):
        module["train"](replace(cfg, dataset="minari/hopper-medium-v0"))


@pytest.mark.statistical
def test_advantage_weighting_beats_cloning_a_mixed_dataset(capsys, monkeypatch):
    """Half the dataset acts well and half with an offset; IQL acts like the half."""
    n = 4096
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (n, 1)).astype(np.float32)
    good = 0.5 * obs[:, 0] + 0.05 * rng.normal(size=n)
    offset = np.where(rng.random(n) < 0.5, 0.0, 0.8)
    act = np.clip(good + offset, -1, 1)[:, None].astype(np.float32)
    raw = data_api.Transitions(
        obs=obs,
        act=act,
        nobs=obs,
        rew=(-100.0 * (act[:, 0] - 0.5 * obs[:, 0]) ** 2).astype(np.float32),
        term=np.ones(n, bool),
        trun=np.zeros(n, bool),
    )
    monkeypatch.setattr(data_api, "load", lambda name: Recorded(raw))
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](
        dataset="d4rl/hopper-medium-v2",
        n_steps=5_000,
        hidden_size=64,
        n_eval_envs=100,
        max_eps_len=1,
        eval_freq=1_000,
    )

    module["train"](cfg)
    weighted = returns(capsys.readouterr().out)
    module["train"](replace(cfg, temperature=0.0))
    cloned = returns(capsys.readouterr().out)

    assert len(weighted) == len(cloned) == 5
    assert weighted[-1] > -1.0
    assert cloned[-1] < -10.0
