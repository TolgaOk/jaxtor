"""Tests for pure policy-object values."""

import jax
import jax.numpy as jnp
import pytest

from jaxtor.agent import Dirac, Greedy, Normal, Softmax, TanhNormal, Uniform


def test_normal_sample_can_be_evaluated():
    """A sampled action has the expected event and evaluation shapes."""
    dist = Normal(
        loc=jnp.array([[0.0, 1.0], [2.0, 3.0]]),
        log_scale=jnp.log(jnp.array([0.5, 2.0])),
    )

    act = jax.jit(lambda d, key: d.sample(key))(dist, jax.random.key(0))
    evaluation = dist.evaluate(act)

    assert act.shape == (2, 2)
    assert evaluation.logp.shape == (2,)
    assert evaluation.entropy.shape == (2,)
    assert jnp.all(jnp.isfinite(evaluation.logp))


def test_normal_mode_and_known_statistics():
    """A standard two-dimensional Normal has its analytic mode and entropy."""
    dist = Normal(loc=jnp.array([1.0, -1.0]), log_scale=jnp.zeros(2))

    mode = dist.mode()
    evaluation = dist.evaluate(mode)

    assert jnp.array_equal(mode, dist.loc)
    assert jnp.allclose(evaluation.logp, -jnp.log(2.0 * jnp.pi))
    assert jnp.allclose(evaluation.entropy, jnp.log(2.0 * jnp.pi) + 1.0)


def test_normal_supports_vmap_and_distribution_pytrees():
    """Distribution values map normally over independent random keys."""
    dist = Normal(
        loc=jnp.zeros((3, 2)),
        log_scale=jnp.zeros((3, 2)),
    )

    act = jax.jit(jax.vmap(lambda d, key: d.sample(key)))(
        dist,
        jax.random.split(jax.random.key(0), 3),
    )

    assert act.shape == (3, 2)
    assert jax.tree.structure(dist) == jax.tree.structure(
        jax.tree.map(lambda x: x, dist)
    )


def test_tanh_normal_samples_bounded_actions_with_their_density():
    """Samples stay in (-1, 1), and sample_logp agrees with logp."""
    dist = TanhNormal(
        loc=jnp.array([[0.0, 0.5], [-0.5, 0.2]]),
        log_scale=jnp.log(jnp.array([0.3, 0.6])),
    )
    keys = jax.random.split(jax.random.key(0), 3)

    act, logp = jax.jit(lambda d, key: d.sample_logp(key))(dist, keys[0])
    mapped = jax.jit(jax.vmap(lambda d, key: d.sample(key), in_axes=(None, 0)))(
        dist,
        keys,
    )

    assert act.shape == (2, 2)
    assert logp.shape == (2,)
    assert mapped.shape == (3, 2, 2)
    assert jnp.all(jnp.abs(mapped) < 1)
    assert jnp.allclose(act, dist.sample(keys[0]))
    assert jnp.allclose(dist.logp(act), logp, atol=1e-4)


def test_tanh_normal_density_integrates_to_one():
    """The change of variables makes the bounded density integrate to one."""
    dist = TanhNormal(loc=jnp.array([0.3]), log_scale=jnp.log(jnp.array([0.7])))
    act = jnp.linspace(-1.0, 1.0, 20_001)[1:-1, None]

    density = jnp.exp(dist.logp(act))

    assert jnp.isclose(jnp.trapezoid(density, act[:, 0]), 1.0, atol=1e-3)


def test_tanh_normal_mode_and_reparameterized_gradient():
    """The mode is tanh(loc), and samples differentiate through the location."""
    log_scale = jnp.full(2, -1.0)
    loc = jnp.array([0.5, -1.0])
    key = jax.random.key(1)

    act = TanhNormal(loc=loc, log_scale=log_scale).sample(key)
    grad = jax.grad(
        lambda x: jnp.sum(TanhNormal(loc=x, log_scale=log_scale).sample(key))
    )(loc)

    assert jnp.allclose(TanhNormal(loc=loc, log_scale=log_scale).mode(), jnp.tanh(loc))
    assert jnp.allclose(grad, 1.0 - act**2)


def test_softmax_sample_can_be_evaluated():
    """A sampled category has the expected batch and evaluation shapes."""
    dist = Softmax(logits=jnp.array([[0.0, 1.0, -1.0], [2.0, 0.0, 1.0]]))

    act = jax.jit(lambda d, key: d.sample(key))(dist, jax.random.key(1))
    evaluation = dist.evaluate(act)

    assert act.shape == (2,)
    assert evaluation.logp.shape == (2,)
    assert evaluation.entropy.shape == (2,)
    assert jnp.all(jnp.isfinite(evaluation.logp))


def test_softmax_mode_and_known_statistics():
    """Mode and uniform-distribution statistics match analytic values."""
    dist = Softmax(logits=jnp.zeros((2, 4)))

    mode = dist.mode()
    evaluation = dist.evaluate(mode)

    assert jnp.array_equal(mode, jnp.zeros(2, dtype=jnp.int32))
    assert jnp.allclose(evaluation.logp, -jnp.log(4.0))
    assert jnp.allclose(evaluation.entropy, jnp.log(4.0))


def test_softmax_masked_actions_have_finite_entropy():
    """Zero-probability actions keep entropy and its gradient finite."""
    logits = jnp.array([0.0, -jnp.inf])

    def entropy(logits: jax.Array) -> jax.Array:
        """Evaluate categorical entropy for gradient inspection."""
        return Softmax(logits=logits).evaluate(jnp.array(0)).entropy

    evaluation = Softmax(logits=logits).evaluate(jnp.array(0))
    gradient = jax.grad(entropy)(logits)

    assert evaluation.logp == 0
    assert evaluation.entropy == 0
    assert jnp.isfinite(evaluation.entropy)
    assert jnp.all(jnp.isfinite(gradient))
    assert jnp.array_equal(gradient, jnp.zeros(2))


def test_softmax_supports_vmap_and_distribution_pytrees():
    """Softmax distributions and outputs remain ordinary mapped pytrees."""
    dist = Softmax(logits=jnp.zeros((3, 4)))

    act = jax.jit(jax.vmap(lambda d, key: d.sample(key)))(
        dist,
        jax.random.split(jax.random.key(2), 3),
    )

    assert act.shape == (3,)


def test_greedy_mode_and_exploration_extremes():
    """Zero exploration acts greedily; full exploration reaches every action."""
    q = jnp.array([[0.0, 3.0, 1.0], [2.0, -1.0, 0.0]])
    keys = jax.random.split(jax.random.key(3), 256)

    def sample(eps: jax.Array) -> jax.Array:
        """Draw one batch of actions for every key."""
        dist = Greedy(q=q, eps=eps)
        return jax.vmap(dist.sample)(keys)

    greedy = jax.jit(sample)(jnp.array(0.0))
    uniform = jax.jit(sample)(jnp.array(1.0))
    lanes = jax.jit(sample)(jnp.array([0.0, 1.0]))

    assert jnp.array_equal(Greedy(q=q, eps=jnp.array(0.0)).mode(), jnp.array([1, 0]))
    assert greedy.shape == (256, 2)
    assert jnp.all(greedy == jnp.array([1, 0]))
    assert set(jnp.unique(uniform).tolist()) == {0, 1, 2}
    assert jnp.all(lanes[:, 0] == 1)
    assert set(jnp.unique(lanes[:, 1]).tolist()) == {0, 1, 2}


@pytest.mark.statistical
def test_greedy_explores_at_its_rate():
    """Non-greedy actions occur with probability eps (nact - 1) / nact."""
    dist = Greedy(q=jnp.array([0.0, 1.0, 0.5, -1.0]), eps=jnp.array(0.3))

    act = jax.jit(jax.vmap(dist.sample))(jax.random.split(jax.random.key(4), 20_000))

    assert abs(float(jnp.mean(act != 1)) - 0.3 * 3 / 4) < 0.015


def test_uniform_samples_fill_their_broadcast_bounds():
    """Samples stay in [low, high) and spread across the whole box."""
    low = jnp.array([-1.0, 0.0])
    dist = Uniform(low=low, high=jnp.array(2.0))

    act = jax.jit(jax.vmap(dist.sample))(jax.random.split(jax.random.key(5), 2048))

    assert act.shape == (2048, 2)
    assert jnp.all(act >= low) and jnp.all(act < 2.0)
    assert jnp.allclose(act.min(axis=0), low, atol=0.05)
    assert jnp.allclose(act.max(axis=0), 2.0, atol=0.05)
    assert jnp.allclose(act.mean(axis=0), jnp.array([0.5, 1.0]), atol=0.1)


def test_dirac_mode_is_its_action():
    """The mode is the stored action, also through jit and vmap."""
    loc = jnp.array([[0.5, -1.0], [0.0, 0.25]])
    dist = Dirac(loc=loc)

    mode = jax.jit(lambda d: d.mode())(dist)
    rows = jax.vmap(lambda d: d.mode())(dist)

    assert jnp.array_equal(mode, loc)
    assert jnp.array_equal(rows, loc)
