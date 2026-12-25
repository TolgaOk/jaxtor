"""Exercise the FPO example's update against an independent FPO calculation."""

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

optax = pytest.importorskip("optax")
pytest.importorskip("mjnax.env")
pytest.importorskip("tyro")

pytestmark = pytest.mark.backend

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fpo.py"
SMALL = dict(
    n_envs=2,
    n_eval_envs=2,
    unroll_length=2,
    batch_size=2,
    n_batches=2,
    n_epochs=3,
    episode_length=8,
    flow_steps=2,
    n_probes=3,
    lr=0.05,
)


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

with patch('mjnax.env.make', side_effect=AssertionError('environment init')), \
     patch('jax.random.key', side_effect=AssertionError('key init')):
    module = runpy.run_path(sys.argv[1])
assert 'train' in module
assert 'cfg' not in module
""",
            str(EXAMPLE),
        ],
        check=True,
        timeout=120,
    )


def test_observation_norm_restarts_its_variance_sum():
    """The normalizer keeps the count and mean but not the variance sum."""
    module = runpy.run_path(str(EXAMPLE))
    norm = module["ObservationNorm"]()
    first = np.arange(12.0).reshape(2, 3, 2)
    second = np.arange(12.0, 24.0).reshape(2, 3, 2) ** 1.5
    state = norm.update(second, norm.update(first, norm.init(2)))

    mean1 = first.reshape(-1, 2).mean(0)
    count = 12
    mean = mean1 + (second - mean1).reshape(-1, 2).sum(0) / count
    var_sum = ((second - mean1) * (second - mean)).reshape(-1, 2).sum(0)
    np.testing.assert_allclose(state.count, count)
    np.testing.assert_allclose(state.mean, mean, rtol=1e-6)
    np.testing.assert_allclose(state.std, np.sqrt(var_sum / count), rtol=1e-5)


@pytest.fixture
def recipe(monkeypatch):
    """Capture the local compiled update steps without adding a public testing API.

    Float64 keeps the comparison meaningful: Adam steps near-zero gradient
    entries by about ``lr`` in either direction, so float32 rounding of a
    differently ordered reference can flip them.
    """
    with jax.enable_x64(True):
        yield from _recipe(monkeypatch)


def _recipe(monkeypatch):
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](num_timesteps=0, **SMALL)
    compiled = {}
    jit = jax.jit

    def capture(fn, *args, **kwargs):
        result = jit(fn, *args, **kwargs)
        if fn.__name__ in ("collect", "learn"):
            compiled[fn.__name__] = result
            components = inspect.getclosurevars(inspect.unwrap(fn)).nonlocals
            compiled.setdefault("components", {}).update(components)
        return result

    monkeypatch.setattr(jax, "jit", capture)
    state = module["train"](cfg)
    collect, learn = compiled["collect"], compiled["learn"]

    def update(state):
        """Collect and learn as the example's loop does."""
        state, batch = collect(state)
        metrics, agent, opt, steps = learn(
            state.sample.agent, state.opt, state.key, state.steps, batch
        )
        sample = replace(state.sample, agent=agent)
        return metrics, replace(state, sample=sample, opt=opt, steps=steps)

    yield module, cfg, state, update, compiled["components"]


def first(tree):
    """Select the first vmapped seed."""
    return jax.tree.map(lambda x: x[0], tree)


def test_update_matches_independent_fpo(recipe, monkeypatch):
    """Check probes, CFM ratios, sequence targets, Adam steps, and statistics."""
    module, cfg, batched, update, c = recipe
    state = first(batched)
    seq, sampled = c["roll"].sample(state.sample)
    seq = replace(
        seq,
        act=seq.act * 3.0,
        rew=jnp.array([[2.0, -3.0], [7.0, -1.0], [-2.0, 4.0], [-5.0, 3.0]]),
        term=jnp.array([[False, True], [False, False], [False, False], [True, False]]),
        trun=jnp.array([[False, False], [True, False], [False, True], [False, False]]),
        nobs=seq.nobs + 0.7,
    )
    monkeypatch.setattr(Roll, "sample", lambda self, unused: (seq, sampled))
    gamma, lam, scale = 0.995, cfg.gae_lambda, cfg.reward_scale
    agent = c["agent"]

    def cfm(flow, act, eps, t):
        x = t * eps + (1 - t) * act[..., None, :]
        eps_hat = x + (1 - t) * flow.velocity(t, x)
        return jnp.mean((eps - eps_hat) ** 2, axis=-1)

    @jax.jit
    def reference():
        update_key, eps_key, t_key = jax.random.split(state.key, 3)
        grid = jnp.linspace(1.0, 0.0, cfg.flow_steps + 1)[:-1]
        shape = (cfg.collection_length, cfg.n_envs, cfg.n_probes)
        eps = jax.random.normal(eps_key, (*shape, seq.act.shape[-1]))
        t = grid[jax.random.randint(t_key, (*shape, 1), 0, cfg.flow_steps)]
        behavior, _ = agent.vpi(seq.obs, state.sample.agent)
        batch = module["Batch"](
            obs=seq.obs,
            nobs=seq.nobs,
            act=seq.act,
            rew=seq.rew,
            term=seq.term,
            trun=seq.trun,
            eps=eps,
            t=t,
            err=cfm(behavior.pi, seq.act, eps, t),
        )
        body = state.sample.agent.body
        obs = np.asarray(seq.obs).reshape(-1, seq.obs.shape[-1])
        count = body.count + obs.shape[0]
        mean = body.mean + (obs - body.mean).sum(0) / count
        var_sum = ((obs - body.mean) * (obs - mean)).sum(0)
        stats = replace(
            body,
            count=count,
            mean=mean,
            var_sum=var_sum,
            std=jnp.sqrt(jnp.clip(var_sum / count, 1e-12, 1e12)),
        )
        parts = partition(replace(sampled.agent, body=stats))
        sequences = jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape(-1, cfg.unroll_length, *x.shape[2:]),
            batch,
        )
        adam = optax.scale_by_adam()

        def loss(params, b):
            agent_state = combine(params, parts.frozen)
            vp, _ = agent.vpi(b.obs, agent_state)
            boot, _ = agent.v(b.nobs[-1], agent_state)
            mask = 1.0 - b.trun
            disc = gamma * (1.0 - b.term)
            gae, ret_next, v_next = jnp.zeros_like(boot), boot, boot
            ret, adv = [], []
            for i in reversed(range(cfg.unroll_length)):
                delta = scale * b.rew[i] + disc[i] * v_next - vp.v[i]
                gae = mask[i] * (delta + disc[i] * lam * gae)
                ret.insert(0, vp.v[i] + gae)
                v_next = vp.v[i]
            for i in range(cfg.unroll_length):
                ret_next = ret[i + 1] if i + 1 < cfg.unroll_length else boot
                adv.append(mask[i] * (scale * b.rew[i] + disc[i] * ret_next - vp.v[i]))
            ret = jax.lax.stop_gradient(jnp.stack(ret))
            adv = jax.lax.stop_gradient(jnp.stack(adv))
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = jnp.exp(b.err.mean(-1) - cfm(vp.pi, b.act, b.eps, b.t).mean(-1))
            clipped = jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)
            pg = -jnp.mean(jnp.minimum(ratio * adv, clipped * adv))
            vf = cfg.vf_coef * jnp.mean(((ret - vp.v) * mask) ** 2)
            outside = (ratio < 1 - cfg.clip_eps) | (ratio > 1 + cfg.clip_eps)
            return pg + vf, (dict(loss=pg + vf, pg=pg, vf=vf), outside.sum())

        params, opt, steps = parts.params, state.opt, state.steps
        metrics, outside = [], 0
        for _ in range(cfg.n_epochs):
            key = jax.random.fold_in(update_key, steps)
            shuffled = c["batches"].shuffle(key, sequences)
            for j in range(cfg.n_batches):
                b = jax.tree.map(lambda x: x[j].swapaxes(0, 1), shuffled)
                grads, (m, n) = jax.grad(loss, has_aux=True)(params, b)
                updates, opt = adam.update(grads, opt)
                updates = jax.tree.map(lambda u: -cfg.lr * u, updates)
                params = optax.apply_updates(params, updates)
                metrics.append(m)
                outside += n
                steps += 1
        expected = module["State"](
            sample=replace(sampled, agent=combine(params, parts.frozen)),
            opt=opt,
            key=update_key,
            steps=steps,
        )
        metrics = jax.tree.map(lambda *x: jnp.mean(jnp.stack(x)), *metrics)
        return metrics, expected, outside

    expected_metrics, expected_state, outside = reference()
    actual_metrics, actual_state = first(update(batched))
    assert int(outside) > 0
    assert_same(actual_metrics, expected_metrics)
    assert_same(actual_state, expected_state)


def test_vmapped_seeds_match_separate_runs(capsys):
    """Seeds trained together match the same seeds trained one at a time."""
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](num_timesteps=16, n_evals=2, **SMALL)
    with jax.enable_x64(True):
        both = module["train"](replace(cfg, n_seeds=2))
        seed0 = module["train"](cfg)
        seed1 = module["train"](replace(cfg, seed=1))
    capsys.readouterr()
    assert_same(first(both), first(seed0))
    assert_same(jax.tree.map(lambda x: x[1], both), first(seed1))


def test_seed_replay_and_multiple_configs(capsys):
    """One imported module can run independent configurations reproducibly."""
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](num_timesteps=16, n_evals=2, **SMALL)
    first = module["train"](cfg)
    output = capsys.readouterr().out
    other = module["train"](replace(cfg, seed=1))
    capsys.readouterr()
    replay = module["train"](cfg)
    assert capsys.readouterr().out == output
    assert output.count("eval=") == 2
    assert output.count("loss=") == 2
    assert_same(first, replay, exact=True)
    assert not np.array_equal(
        jax.random.key_data(first.key), jax.random.key_data(other.key)
    )
