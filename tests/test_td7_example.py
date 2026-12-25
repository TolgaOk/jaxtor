"""Exercise the TD7 example's update, its assessments, and learning on Pendulum."""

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

eqx = pytest.importorskip("equinox")
optax = pytest.importorskip("optax")
gymnasium = pytest.importorskip("jaxtor.env.gymnasium")
gymnax = pytest.importorskip("jaxtor.env.gymnax")
pytest.importorskip("tyro")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "td7.py"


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


def f32(x) -> jax.Array:
    """A strongly typed float32 scalar."""
    return jnp.asarray(x, jnp.float32)


def i32(x) -> jax.Array:
    """A strongly typed int32 scalar."""
    return jnp.asarray(x, jnp.int32)


class Pendulum:
    """Gymnax Pendulum behind the GymEnv attributes the example reads."""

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
    """Record the closure of the compiled update without a public testing API."""
    compiled = {}
    jit = jax.jit

    def wrap(fn, *args, **kwargs):
        if fn.__name__ == "update":
            compiled["components"] = closure(fn)
        return jit(fn, *args, **kwargs)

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
            str(EXAMPLE),
        ],
        check=True,
        timeout=60,
    )


@pytest.fixture
def recipe(monkeypatch):
    """Train briefly with frequent target copies, and capture the components."""
    monkeypatch.setattr(gymnasium, "make", Pendulum)
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](
        env_id="Pendulum-v1",
        n_steps=60,
        learning_starts=10,
        n_eval_envs=2,
        capacity=48,
        batch_size=16,
        hidden_size=8,
        embed_size=8,
        actor_lr=1e-3,
        critic_lr=2e-3,
        encoder_lr=5e-3,
        target_freq=2,
        max_eps_len=20,
        eval_freq=30,
    )
    compiled = capture(monkeypatch)
    state = module["train"](cfg)
    return cfg, state, compiled["components"]


def test_gradient_steps_match_independent_td7(recipe):
    """Check SALE, clipped LAP targets, the update order, and target copies."""
    cfg, state, c = recipe
    agent, f, g, critic, lap, body = (
        c[name] for name in ("agent", "f", "g", "critic", "lap", "body")
    )
    data = state.replay.replay.data
    stored = replace(
        state.replay.replay, data=replace(data, term=jnp.arange(48) % 3 == 0)
    )
    state = replace(state, replay=replace(state.replay, replay=stored))
    actor_optim = optax.adam(cfg.actor_lr)
    critic_optim = optax.adam(cfg.critic_lr)
    encoder_optim = optax.adam(cfg.encoder_lr)
    terminal = []

    def encode(obs, act, enc):
        """Return zs = f(s) and zsa = g(zs, a)."""
        zs, _ = f.apply(obs, enc.f)
        zsa, _ = g.apply(jnp.concatenate([zs, act], axis=-1), enc.g)
        return zs, zsa

    def critics(obs, act, zsa, zs, critic_state):
        """Evaluate both stacked critics on the same inputs."""
        x = jnp.concatenate([obs, act, zsa, zs], axis=-1)
        values, _ = jax.vmap(critic.apply, in_axes=(None, 0))(x, critic_state)
        return values

    def actions(obs, actor_state):
        """Return the deterministic actor's actions."""
        policy, _ = agent.pi(obs, actor_state)
        return policy.mode()

    def adam(optim, loss, parts, opt):
        """Take one optimizer step on the trainable partition."""
        grads = jax.grad(lambda params: loss(combine(params, parts.frozen)))(
            parts.params
        )
        updates, opt = optim.update(grads, opt, parts.params)
        return combine(optax.apply_updates(parts.params, updates), parts.frozen), opt

    def reference(s):
        """TD7's train(), written out with the example's networks."""
        updates = s.updates + 1
        key, batch_key, noise_key = jax.random.split(s.key, 3)
        out = lap.sample(batch_key, s.replay)
        b = out.data
        terminal.append(int(b.term.sum()))

        def enc_loss(enc):
            nzs, _ = f.apply(b.nobs, enc.f)
            _, zsa = encode(b.obs, b.act, enc)
            return jnp.mean((zsa - jax.lax.stop_gradient(nzs)) ** 2)

        encoder, encoder_opt = adam(
            encoder_optim, enc_loss, partition(s.encoder), s.encoder_opt
        )
        noise = jnp.clip(0.2 * jax.random.normal(noise_key, b.act.shape), -0.5, 0.5)
        nact = jnp.clip(actions(b.nobs, s.actor_target) + noise, -1.0, 1.0)
        nzs, nzsa = encode(b.nobs, nact, s.fixed_target)
        nq = critics(b.nobs, nact, nzsa, nzs, s.critic_target).min(axis=0)
        y = b.rew + 0.99 * (1.0 - b.term) * jnp.clip(nq, s.clip.lo, s.clip.hi)
        clip = replace(
            s.clip,
            seen_lo=jnp.minimum(s.clip.seen_lo, y.min()),
            seen_hi=jnp.maximum(s.clip.seen_hi, y.max()),
        )
        zs, zsa = encode(b.obs, b.act, s.fixed)

        def q_loss(critic_state):
            td = jnp.abs(critics(b.obs, b.act, zsa, zs, critic_state) - y)
            return jnp.mean(jnp.sum(jnp.where(td < 1.0, 0.5 * td**2, td), axis=0))

        critic_state, critic_opt = adam(
            critic_optim, q_loss, partition(s.critic), s.critic_opt
        )
        td = jnp.abs(critics(b.obs, b.act, zsa, zs, s.critic) - y)
        replay = lap.update(
            out.index, jnp.maximum(td.max(axis=0), 1.0) ** 0.4, s.replay
        )
        actor_state, actor_opt = s.explorer.actor, s.actor_opt
        if int(updates) % 2 == 0:

            def pi_loss(actor_state):
                act = actions(b.obs, actor_state)
                act_zsa, _ = g.apply(jnp.concatenate([zs, act], axis=-1), s.fixed.g)
                return -jnp.mean(critics(b.obs, act, act_zsa, zs, critic_state))

            actor_state, actor_opt = adam(
                actor_optim, pi_loss, partition(actor_state), actor_opt
            )
        actor_target, critic_target = s.actor_target, s.critic_target
        fixed, fixed_target = s.fixed, s.fixed_target
        if int(updates) % cfg.target_freq == 0:
            actor_target, critic_target = actor_state, critic_state
            fixed, fixed_target = encoder, s.fixed
            embed = eqx.tree_at(
                lambda net: net.embed,
                actor_state.body.params.value,
                encoder.f.params.value,
            )
            actor_state = replace(actor_state, body=body.init(embed))
            replay = replace(replay, max_prio=replay.prio.max())
            clip = replace(clip, lo=clip.seen_lo, hi=clip.seen_hi)
        return replace(
            s,
            explorer=replace(s.explorer, actor=actor_state),
            actor_target=actor_target,
            encoder=encoder,
            fixed=fixed,
            fixed_target=fixed_target,
            critic=critic_state,
            critic_target=critic_target,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            encoder_opt=encoder_opt,
            replay=replay,
            clip=clip,
            updates=updates,
            key=key,
        )

    step = jax.jit(c["gradient_step"])
    actual = state
    for _ in range(2):
        expected = reference(actual)
        actual = step(actual)
        assert_same(actual, expected)

    assert int(state.updates) == 40
    assert sum(terminal) > 0
    assert float(state.clip.lo) < float(state.clip.hi)
    assert_same(actual.fixed, actual.encoder, exact=True)
    assert_same(
        actual.explorer.actor.body.params.value.embed,
        actual.fixed.f.params.value,
        exact=True,
    )
    assert_same(
        actual.actor_target.body.params.value.embed,
        actual.fixed_target.f.params.value,
        exact=True,
    )


def test_assessments_follow_td7(recipe):
    """Assessments fail early, pass into checkpoints, and turn late at 750k."""
    cfg, state, c = recipe
    assess, learn = jax.jit(c["assess"]), jax.jit(c["learn"])
    ckpt = replace(
        state.ckpt,
        best=f32(-10),
        low=f32(1e8),
        eps=i32(0),
        pending=i32(0),
        max_eps=i32(2),
    )
    state = replace(state, ckpt=ckpt)
    acting = state.explorer.actor
    yes, no = jnp.array(True), jnp.array(False)

    ongoing, n_ongoing = assess(state, yes, f32(-5), i32(7))
    passed, n_passed = assess(ongoing, yes, f32(-8), i32(3))
    failed, n_failed = assess(state, yes, f32(-12), i32(4))
    running, n_running = assess(state, no, f32(-100), i32(9))
    late = learn(0, replace(state, updates=i32(cfg.early_updates)))
    early = learn(0, replace(state, updates=i32(cfg.early_updates + 1)))

    assert not np.array_equal(
        acting.policy.loc.params.value.layers[0].weight,
        ckpt.actor.policy.loc.params.value.layers[0].weight,
    )
    assert int(n_ongoing) == 0
    assert (int(ongoing.ckpt.eps), int(ongoing.ckpt.pending)) == (1, 7)
    assert float(ongoing.ckpt.low) == -5
    assert_same(ongoing.ckpt.actor, ckpt.actor, exact=True)
    assert int(n_passed) == 10
    assert float(passed.ckpt.best) == -8
    assert_same(passed.ckpt.actor, acting, exact=True)
    assert (int(passed.ckpt.eps), int(passed.ckpt.pending)) == (0, 0)
    assert float(passed.ckpt.low) == 1e8
    assert int(n_failed) == 4
    assert float(failed.ckpt.best) == -10
    assert_same(failed.ckpt.actor, ckpt.actor, exact=True)
    assert (int(failed.ckpt.eps), int(failed.ckpt.pending)) == (0, 0)
    assert int(n_running) == 0
    assert_same(running.ckpt, ckpt, exact=True)
    assert float(late.ckpt.best) == pytest.approx(-9.0)
    assert int(late.ckpt.max_eps) == cfg.late_eps
    assert int(late.updates) == cfg.early_updates + 1
    assert float(early.ckpt.best) == -10
    assert int(early.ckpt.max_eps) == 2


def test_seed_replay_and_both_update_schedules(capsys, monkeypatch):
    """Runs replay exactly; checkpoints update in episode bursts, else every step."""
    monkeypatch.setattr(gymnasium, "make", Pendulum)
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](
        env_id="Pendulum-v1",
        n_steps=100,
        learning_starts=10,
        n_eval_envs=2,
        capacity=64,
        batch_size=8,
        hidden_size=8,
        embed_size=8,
        target_freq=5,
        max_eps_len=20,
        eval_freq=50,
    )
    first = module["train"](cfg)
    output = capsys.readouterr().out
    other = module["train"](replace(cfg, seed=1))
    capsys.readouterr()
    replay = module["train"](cfg)
    assert capsys.readouterr().out == output
    plain = module["train"](replace(cfg, checkpoints=False))
    plain_output = capsys.readouterr().out

    assert output.count("step=") == 2
    assert "best=" in output and "best=" not in plain_output
    assert_same(first, replay, exact=True)
    assert not np.array_equal(
        jax.random.key_data(first.key), jax.random.key_data(other.key)
    )
    assert int(first.updates) == int(plain.updates) == 80


@pytest.mark.statistical
def test_pendulum_swings_up_within_6k_steps(capsys, monkeypatch):
    """Deterministic evaluation passes -200 within 6k environment steps."""
    monkeypatch.setattr(gymnasium, "make", Pendulum)
    module = runpy.run_path(str(EXAMPLE))
    cfg = module["Config"](
        env_id="Pendulum-v1",
        n_steps=6_000,
        learning_starts=1_000,
        n_eval_envs=50,
        hidden_size=64,
        embed_size=64,
        checkpoints=False,
        max_eps_len=200,
        eval_freq=1_000,
    )

    module["train"](cfg)

    out = capsys.readouterr().out.splitlines()
    evals = [float(line.split("eval=")[1]) for line in out]
    assert len(evals) == 6
    assert max(evals) > -200
