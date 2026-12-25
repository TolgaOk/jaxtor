"""Flow policies and their composition into actors."""

from dataclasses import replace
import subprocess
import sys
from typing import Any, assert_type

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxtor.agent import (
    Actor,
    ActorCritic,
    Flow,
    FlowPolicy,
    Module,
    Value,
    combine,
    partition,
)


@chex.dataclass
class Dense:
    """Callable pytree whose static and parameter partitions remain callable."""

    weight: Any

    def __call__(self, x: jax.Array) -> jax.Array:
        return x @ self.weight


class Body:
    """Translate features and count applications with explicit scalar state."""

    def apply(self, x: jax.Array, state: jax.Array) -> tuple[jax.Array, jax.Array]:
        return x + state, state + 1


def recipe() -> tuple[FlowPolicy, FlowPolicy.State]:
    net = Module[jax.Array](static=Dense(weight=None))
    head = FlowPolicy(net=net, actsize=2, steps=4, time_dim=4)
    weights = jnp.arange(16, dtype=jnp.float32).reshape(8, 2) / 32
    state = head.init(net.init(Dense(weight=weights)))
    return head, state


def test_velocity_features_and_read_only_binding():
    """Binding preserves parameters; velocity uses cosine then sine features."""
    head, state = recipe()
    t = jnp.array([[0.25], [0.75]])
    x = jnp.array([[1.0, -1.0], [0.0, 0.5]])
    feat = jnp.array([[0.1, -0.3], [0.2, 0.4]])
    flow, unchanged = head.apply(feat, state)
    assert unchanged is state
    phase = t * jnp.array([1.0, 2.0])
    features = jnp.concatenate((feat, x, jnp.cos(phase), jnp.sin(phase)), -1)
    assert isinstance(state.net.params.value, Dense)
    expected = features @ state.net.params.value.weight
    np.testing.assert_allclose(jax.jit(flow.velocity)(t, x), expected, rtol=1e-6)
    scaled, _ = replace(head, scale=0.25).apply(feat, state)
    np.testing.assert_allclose(scaled.velocity(t, x), 0.25 * expected, rtol=1e-6)
    assert not hasattr(flow, "mode")
    assert not hasattr(flow, "evaluate")
    assert not hasattr(flow, "denoising_loss")


@pytest.mark.parametrize("leading", [(), (3,), (2, 3)])
@pytest.mark.parametrize("probes", [(), (5,)])
@pytest.mark.parametrize("reverse", [False, True])
def test_euler_sampling_and_probe_axes(leading, probes, reverse):
    """Decode broadcasts feat over probes and integrates at left endpoints."""
    head, state = recipe()
    head = replace(head, reverse=reverse, steps=10 if reverse else 4)
    feat = jnp.full((*leading, 2), -0.3)
    flow, _ = jax.jit(head.apply)(feat, state)
    assert all(isinstance(x, jax.Array) for x in jax.tree.leaves(flow))
    noise = jnp.full((*leading, *probes, 2), 0.2)
    expanded = jnp.broadcast_to(
        feat.reshape((*leading, *((1,) * len(probes)), 2)), noise.shape
    )
    expected = noise
    assert isinstance(state.net.params.value, Dense)
    path = jnp.linspace(1.0, 0.0, head.steps + 1)
    for i in range(head.steps):
        time = path[i] if reverse else i / head.steps
        dt = path[i + 1] - path[i] if reverse else 1 / head.steps
        t = jnp.full((*noise.shape[:-1], 1), time)
        phase = t * jnp.array([1.0, 2.0])
        features = jnp.concatenate(
            (expanded, expected, jnp.cos(phase), jnp.sin(phase)), -1
        )
        expected = expected + dt * (features @ state.net.params.value.weight)
    action = jax.jit(lambda flow, noise: flow.decode(noise))(flow, noise)
    np.testing.assert_allclose(action, expected, rtol=1e-6, atol=1e-6)
    if leading:
        mapped = jax.vmap(
            lambda flow, noise: flow.decode(noise),
            in_axes=(
                # Only features are batched; the bound parameters are shared.
                replace(
                    flow, feat=0, predict=jax.tree.map(lambda _: None, flow.predict)
                ),
                0,
            ),
        )(flow, noise)
        np.testing.assert_allclose(action, mapped, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("kind", [Actor, ActorCritic])
def test_act_threads_body_and_key_but_not_velocity_parameters(kind):
    """Actors sample flows, keep velocity parameters, and reject mode requests."""
    head, state = recipe()
    state = head.init(head.net.init(Dense(weight=jnp.zeros((8, 2)))))
    value = Value(net=head.net)
    kwargs: dict[str, Any] = {} if kind is Actor else dict(value=value)
    agent = kind(body=Body(), policy=head, **kwargs)
    children: dict[str, Any] = (
        {}
        if kind is Actor
        else dict(value=value.init(head.net.init(Dense(weight=jnp.ones((2, 1))))))
    )
    state = agent.init(
        jax.random.key(7), body=jnp.asarray(0.0), policy=state, **children
    )
    obs = jnp.ones((64, 2))
    next_key, sample_key = jax.random.split(state.key)
    expected = jax.random.normal(sample_key, obs.shape)
    action, acted = jax.jit(agent.act)(obs, state)
    np.testing.assert_array_equal(action, expected)
    assert float(jnp.max(jnp.abs(action))) > 1
    np.testing.assert_array_equal(
        jax.random.key_data(acted.key), jax.random.key_data(next_key)
    )
    assert float(acted.body) == 1
    for before, after in zip(
        jax.tree.leaves(state.policy), jax.tree.leaves(acted.policy), strict=True
    ):
        np.testing.assert_array_equal(before, after)
    replay, _ = agent.act(obs, state)
    np.testing.assert_array_equal(action, replay)
    fresh, _ = agent.act(obs, acted)
    assert not np.array_equal(action, fresh)
    for act in [
        replace(agent, deterministic=True).act,
        jax.jit(replace(agent, deterministic=True).act),
    ]:
        with pytest.raises(TypeError, match=r"mode\(\)"):
            act(obs, state)


@pytest.mark.parametrize("reverse", [False, True])
def test_vpi_returns_a_dynamic_differentiable_flow(reverse):
    """A returned flow crosses jit boundaries without capturing trainable constants."""
    head, ps = recipe()
    head = replace(head, reverse=reverse)
    value = Value(net=head.net)
    agent = ActorCritic(body=Body(), policy=head, value=value)
    state = agent.init(
        jax.random.key(0),
        body=jnp.asarray(0.0),
        policy=ps,
        value=value.init(head.net.init(Dense(weight=jnp.ones((2, 1))))),
    )
    obs = jnp.array([[0.1, 0.3], [-0.2, 0.4]])
    assert_type(agent.vpi(obs, state)[0].pi, Flow)
    vp, applied = jax.jit(agent.vpi)(obs, state)
    assert float(applied.body) == 1
    np.testing.assert_allclose(vp.v, obs.sum(-1))
    key = jax.random.key(9)
    np.testing.assert_allclose(
        jax.jit(lambda f, k: f.sample(k))(vp.pi, key),
        vp.pi.sample(key),
        rtol=1e-6,
        atol=1e-6,
    )
    parts = partition(state)
    assert parts.params.body is None
    assert parts.params.key is None

    def loss(params):
        vp, _ = agent.vpi(obs, combine(params, parts.frozen))
        return jnp.sum(vp.pi.decode(jnp.ones_like(obs)) ** 2) + jnp.sum(vp.v**2)

    grads = jax.jit(jax.grad(loss))(parts.params)
    weights = ps.net.params.value.weight
    direction = jnp.sin(jnp.arange(weights.size).reshape(weights.shape))
    delta = 1e-3

    def shifted(sign):
        pi = head.init(head.net.init(Dense(weight=weights + sign * delta * direction)))
        return partition(replace(state, policy=pi)).params

    numerical = (loss(shifted(1)) - loss(shifted(-1))) / (2 * delta)
    analytic = jnp.sum(grads.policy.net.params.value.weight * direction)
    np.testing.assert_allclose(analytic, numerical, rtol=2e-3, atol=2e-3)
    for child in [grads.policy, grads.value]:
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(child))
        assert any(np.any(x != 0) for x in jax.tree.leaves(child))
    changed, _ = jax.jit(agent.vpi)(obs, replace(state, policy=shifted(1).policy))
    assert not np.array_equal(changed.pi.sample(key), vp.pi.sample(key))


@pytest.mark.parametrize(
    "override",
    [
        dict(actsize=0),
        dict(steps=0),
        dict(steps=True),
        dict(time_dim=3),
        dict(time_dim=0),
        dict(scale=0),
        dict(scale=float("nan")),
        dict(reverse=1),
    ],
)
def test_invalid_configuration(override):
    head, _ = recipe()
    with pytest.raises(ValueError):
        replace(head, **override)


def test_shape_dtype_and_network_contracts():
    head, state = recipe()
    flow, _ = head.apply(jnp.zeros(2), state)
    with pytest.raises(TypeError, match="Module"):
        replace(head, net=Body())
    with pytest.raises(AssertionError):
        flow.decode(jnp.zeros(3))
    with pytest.raises(AssertionError):
        flow.velocity(jnp.zeros(2), jnp.zeros(2))
    batched, _ = head.apply(jnp.zeros((2, 2)), state)
    with pytest.raises(AssertionError):
        batched.decode(jnp.zeros((3, 2)))
    with pytest.raises(ValueError, match="floating"):
        flow.decode(jnp.zeros(2, dtype=jnp.int32))
    with pytest.raises(ValueError, match="floating"):
        head.apply(jnp.zeros(2, dtype=jnp.int32), state)
    with pytest.raises(ValueError, match="feature axis"):
        head.apply(jnp.asarray(0.0), state)
    bad, _ = head.apply(
        jnp.zeros(2), head.init(head.net.init(Dense(weight=jnp.ones((8, 3)))))
    )
    with pytest.raises(AssertionError):
        bad.velocity(jnp.zeros(1), jnp.zeros(2))


def test_import_needs_only_core_dependencies():
    """Flow policies must not import network libraries or simulators."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class NoOptional:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'equinox','optax','rlax','mujoco','gymnasium','gymnax','scale','flowgrad'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoOptional())
from jaxtor.agent import Flow, FlowPolicy
assert not hasattr(Flow, 'mode')
assert not hasattr(Flow, 'evaluate')
""",
        ],
        check=True,
        timeout=60,
    )
