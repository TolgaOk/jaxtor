"""Tests for component-state composition and trainable partitions."""

from dataclasses import replace
from typing import Any

import chex
import jax
import jax.numpy as jnp
import pytest
from chex import dataclass

from jaxtor.agent import (
    Actor,
    ActorCritic,
    Dirac,
    DiracPolicy,
    Greedy,
    GreedyPolicy,
    Module,
    NormalPolicy,
    NormModel,
    Param,
    Quad,
    QuadPolicy,
    QsaValue,
    QValue,
    Softmax,
    SoftmaxPolicy,
    TanhNormal,
    TanhPolicy,
    Uniform,
    UniformPolicy,
    Value,
    combine,
    partition,
)
from jaxtor.util import ObsNorm, RunningStats


@dataclass
class Scale:
    """Small callable pytree used to exercise the module adapter."""

    value: Any

    def __call__(self, x: jax.Array) -> jax.Array:
        """Scale the input by the stored parameter."""
        return x * self.value


@dataclass
class Dense:
    """Small dense callable with independently partitioned parameters."""

    weight: Any
    bias: Any

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply one affine transformation."""
        return x @ self.weight + self.bias


@dataclass
class ScalarDense:
    """Small dense callable producing one scalar instead of a singleton axis."""

    weight: Any
    bias: Any

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply one scalar affine transformation."""
        return x @ self.weight + self.bias


@dataclass
class State:
    """Nested test state containing trainable and frozen array leaves."""

    module: Module.State[jax.Array]
    statistic: jax.Array
    key: jax.Array


@dataclass
class Calls:
    """Number of times one stateful transform was applied."""

    count: jax.Array


@dataclass
class Body:
    """Identity body exposing whether acting evaluated shared features."""

    def apply(self, x: jax.Array, state: Calls) -> tuple[jax.Array, Calls]:
        """Return the input and advance the application count."""
        return x, Calls(count=state.count + 1)


@dataclass
class CountedValue:
    """Value transform exposing whether acting evaluated an unused head."""

    def apply(self, x: jax.Array, state: Calls) -> tuple[jax.Array, Calls]:
        """Return one scalar per feature vector and advance the count."""
        return x[..., 0], Calls(count=state.count + 1)


@dataclass
class ActionValues:
    """Action-value transform exposing unnecessary acting computations."""

    def apply(self, x: jax.Array, state: Calls) -> tuple[jax.Array, Calls]:
        """Return two action values per feature vector and advance the count."""
        return jnp.stack((x[..., 0], -x[..., 0]), axis=-1), Calls(count=state.count + 1)


@dataclass
class Policy:
    """Softmax policy transform with an observable application count."""

    def apply(self, x: jax.Array, state: Calls) -> tuple[Softmax, Calls]:
        """Return a two-action policy and advance the count."""
        return Softmax(logits=jnp.stack((x[..., 0], -x[..., 0]), axis=-1)), Calls(
            count=state.count + 1
        )


class StructuredBody:
    """Map a dictionary observation to tuple-valued shared features."""

    def apply(
        self,
        obs: dict[str, jax.Array],
        state: None,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        """Produce two feature leaves without assuming one input array."""
        return (obs["left"] + obs["right"], obs["left"] - obs["right"]), state


class StructuredValue:
    """Produce values from tuple-valued features."""

    def apply(
        self,
        features: tuple[jax.Array, jax.Array],
        state: None,
    ) -> tuple[jax.Array, None]:
        """Use the first feature leaf as the value prediction."""
        return features[0], state


class StructuredPolicy:
    """Produce categorical policies from tuple-valued features."""

    def apply(
        self,
        features: tuple[jax.Array, jax.Array],
        state: None,
    ) -> tuple[Softmax, None]:
        """Use both feature leaves as categorical logits."""
        return Softmax(logits=jnp.stack(features, axis=-1)), state


def test_partition_selects_only_marked_parameters():
    """Partitioning preserves names while excluding statistics and keys."""
    module = Module(static=Scale(value=None), in_ndim=0)
    state = State(
        module=module.init(Scale(value=jnp.array(2.0))),
        statistic=jnp.array(3.0),
        key=jax.random.key(0),
    )

    split = partition(state)
    restored = combine(split.params, split.frozen)

    assert isinstance(split.params.module.params, Param)
    assert split.params.statistic is None
    assert split.params.key is None
    assert split.frozen.module.params is None
    assert split.frozen.statistic == state.statistic
    assert jax.tree.structure(restored) == jax.tree.structure(state)


def test_partition_supports_jit_and_grad():
    """Gradients traverse marked values without touching frozen state."""
    module = Module(static=Scale(value=None), in_ndim=0)
    state = State(
        module=module.init(Scale(value=jnp.array(2.0))),
        statistic=jnp.array(3.0),
        key=jax.random.key(0),
    )
    split = partition(state)

    def loss(params: Any) -> jax.Array:
        restored = combine(params, split.frozen)
        output, _ = module.apply(jnp.array(4.0), restored.module)
        return output + jax.lax.stop_gradient(restored.statistic)

    value, grads = jax.jit(jax.value_and_grad(loss))(split.params)

    assert value == 11.0
    assert grads.module.params.value.value == 4.0
    assert grads.statistic is None
    assert grads.key is None


def test_module_maps_arbitrary_leading_axes():
    """The adapter preserves every axis preceding one input vector."""
    module = Module(static=Dense(weight=None, bias=None))
    state = module.init(
        Dense(
            weight=jnp.arange(12, dtype=jnp.float32).reshape((3, 4)),
            bias=jnp.arange(4, dtype=jnp.float32),
        )
    )
    x = jnp.ones((2, 5, 3))

    output, next_state = jax.jit(module.apply)(x, state)

    assert output.shape == (2, 5, 4)
    assert jax.tree.structure(next_state) == jax.tree.structure(state)


def test_module_split_separates_array_parameters():
    """Array leaves become state; the component keeps the remaining structure."""
    dense = Dense(weight=jnp.ones((3, 4)), bias=jnp.arange(4, dtype=jnp.float32))

    module, state = Module.split(dense)
    output, _ = module.apply(jnp.ones((2, 3)), state)

    assert module.static == Dense(weight=None, bias=None)
    assert isinstance(state.params, Param)
    chex.assert_trees_all_equal(state.params.value, dense)
    chex.assert_trees_all_close(output, jax.vmap(dense)(jnp.ones((2, 3))))


def test_module_split_matches_equinox_partition():
    """Equinox modules split exactly as ``eqx.partition(fn, eqx.is_array)``."""
    eqx = pytest.importorskip("equinox")
    mlp = eqx.nn.MLP(3, 2, 4, depth=2, activation=jax.nn.silu, key=jax.random.key(0))
    params, static = eqx.partition(mlp, eqx.is_array)

    module, state = Module.split(mlp)
    output, _ = module.apply(jnp.ones((5, 3)), state)

    assert eqx.tree_equal(module.static, static)
    assert eqx.tree_equal(state.params.value, params)
    chex.assert_trees_all_close(output, jax.vmap(mlp)(jnp.ones((5, 3))))


def test_norm_model_owns_explicit_normalization_updates():
    """Normalization updates avoid exposing the composed state layout."""
    norm = ObsNorm(stats=RunningStats())
    model = Module(static=Scale(value=None), in_ndim=0)
    component = NormModel(norm=norm, model=model)
    state = component.init(
        norm=norm.init((2,)),
        model=model.init(Scale(value=jnp.array(2.0))),
    )
    observations = jnp.array([[1.0, 3.0], [3.0, 5.0]])

    before, applied = jax.jit(component.apply)(observations, state)
    updated = jax.jit(component.update)(observations, state)
    after, _ = jax.jit(component.apply)(observations, updated)

    assert jnp.allclose(before, observations * 2.0)
    assert jnp.array_equal(applied.norm.stats.mean, state.norm.stats.mean)
    chex.assert_trees_all_equal(updated.model, state.model)
    assert jnp.allclose(jnp.mean(after, axis=0), 0.0, atol=4e-4)


def test_actor_critic_composes_modules_and_preserves_leading_axes():
    """The joint V/π endpoint shares its body over arbitrary leading axes."""
    body = Module(static=Dense(weight=None, bias=None))
    value_net = Module(static=Dense(weight=None, bias=None))
    logits_net = Module(static=Dense(weight=None, bias=None))
    value = Value(net=value_net)
    policy = SoftmaxPolicy(logits=logits_net, nact=4)
    agent = ActorCritic(body=body, policy=policy, value=value)
    state = agent.init(
        jax.random.key(0),
        body=body.init(
            Dense(weight=jnp.ones((3, 2)), bias=jnp.zeros(2)),
        ),
        policy=policy.init(
            logits_net.init(
                Dense(weight=jnp.ones((2, 4)), bias=jnp.zeros(4)),
            )
        ),
        value=value.init(
            value_net.init(
                Dense(weight=jnp.ones((2, 1)), bias=jnp.zeros(1)),
            )
        ),
    )
    obs = jnp.ones((2, 5, 3))

    value_policy, applied_state = jax.jit(agent.vpi)(obs, state)
    act, acted_state = jax.jit(agent.act)(obs, state)

    assert value_policy.v.shape == (2, 5)
    assert value_policy.pi.logits.shape == (2, 5, 4)
    assert act.shape == (2, 5)
    assert jnp.array_equal(applied_state.key, state.key)
    assert not jnp.array_equal(acted_state.key, state.key)


def test_actor_exposes_only_policy_dependencies():
    """A policy-only agent evaluates and selects stochastic or modal actions."""
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    agent = Actor(body=Body(), policy=Policy())
    state = agent.init(jax.random.key(0), body=zero, policy=zero)
    obs = jnp.ones((2, 5, 3))

    policy, applied = jax.jit(agent.pi)(obs, state)
    act, acted = jax.jit(agent.act)(obs, state)
    mode, modal = jax.jit(Actor(body=Body(), policy=Policy(), deterministic=True).act)(
        obs, state
    )

    chex.assert_shape(policy.logits, (2, 5, 2))
    chex.assert_shape(act, (2, 5))
    assert jnp.array_equal(mode, jnp.zeros((2, 5), dtype=jnp.int32))
    assert applied.body.count == 1
    assert applied.policy.count == 1
    assert acted.body.count == 1
    assert acted.policy.count == 1
    assert not jnp.array_equal(acted.key, state.key)
    assert jnp.array_equal(modal.key, state.key)


def test_actor_requires_only_the_policy_method_it_uses():
    """Stochastic acting needs ``sample``; deterministic acting needs ``mode``."""

    @dataclass
    class ModeOnly:
        def mode(self):
            return jnp.zeros(2)

    @dataclass
    class SampleOnly:
        def sample(self, key):
            return jnp.ones(2)

    @dataclass
    class Head:
        dist: object

        def apply(self, features, state):
            return self.dist, state

    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    state = Actor(body=Body(), policy=Head(dist=None)).init(
        jax.random.key(0), body=zero, policy=None
    )
    obs = jnp.ones((2, 3))

    mode, _ = Actor(body=Body(), policy=Head(dist=ModeOnly()), deterministic=True).act(
        obs, state
    )
    sample, _ = Actor(body=Body(), policy=Head(dist=SampleOnly())).act(obs, state)

    assert jnp.array_equal(mode, jnp.zeros(2))
    assert jnp.array_equal(sample, jnp.ones(2))
    with pytest.raises(TypeError, match="mode"):
        Actor(body=Body(), policy=Head(dist=SampleOnly()), deterministic=True).act(
            obs, state
        )
    with pytest.raises(TypeError, match="sample"):
        Actor(body=Body(), policy=Head(dist=ModeOnly())).act(obs, state)


def test_q_heads_preserve_action_semantics_over_leading_axes():
    """Q(s, .) and Q(s, a) keep their distinct output-axis contracts."""
    features = jnp.arange(30, dtype=jnp.float32).reshape((2, 5, 3))
    actions = jnp.ones((2, 5, 2))
    q_net = Module(static=Dense(weight=None, bias=None))
    q = QValue(net=q_net, nact=4)
    q_state = q.init(
        q_net.init(
            Dense(weight=jnp.ones((3, 4)), bias=jnp.arange(4.0)),
        )
    )
    qsa_net = Module(static=ScalarDense(weight=None, bias=None))
    qsa = QsaValue(net=qsa_net)
    qsa_state = qsa.init(
        qsa_net.init(
            ScalarDense(weight=jnp.arange(5.0), bias=jnp.array(1.0)),
        )
    )

    all_actions, _ = jax.jit(q.apply)(features, q_state)
    selected, _ = jax.jit(qsa.apply)(features, actions, qsa_state)

    chex.assert_shape(all_actions, (2, 5, 4))
    chex.assert_shape(selected, (2, 5))
    expected = jnp.concatenate((features, actions), axis=-1) @ jnp.arange(5.0) + 1
    assert jnp.allclose(selected, expected)


def test_quad_policy_gives_q_v_and_the_greedy_action():
    """Quad follows its closed form, and a deterministic actor acts greedily."""
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    head = QuadPolicy(
        value=CountedValue(),
        loc=ActionValues(),
        p=ActionValues(),
        actsize=2,
        eps=0.25,
    )
    head_state = head.init(value=zero, loc=zero, p=zero)
    obs = jnp.arange(12, dtype=jnp.float32).reshape((2, 3, 2)) / 10
    query_act = jnp.zeros_like(obs)

    quad, _ = jax.jit(head.apply)(obs, head_state)
    actor = Actor(body=Body(), policy=head, deterministic=True)
    act, acted = jax.jit(actor.act)(
        obs, actor.init(jax.random.key(0), body=zero, policy=head_state)
    )

    assert isinstance(quad, Quad)
    chex.assert_shape(quad.q(query_act), (2, 3))
    chex.assert_shape(quad.v, (2, 3))
    mu = jnp.stack((obs[..., 0], -obs[..., 0]), axis=-1)
    diagonal = jax.nn.softplus(jnp.stack((obs[..., 0], -obs[..., 0]), axis=-1)) + 0.25
    p = jnp.einsum("...i,ij->...ij", diagonal, jnp.eye(2))
    delta = query_act - mu
    assert jnp.allclose(
        quad.q(query_act),
        quad.v - 0.5 * jnp.einsum("...i,...ij,...j->...", delta, p, delta),
    )
    assert jnp.allclose(quad.q(mu), quad.v)
    assert jnp.all(quad.prec > 0)
    chex.assert_trees_all_close(quad.mode(), mu)
    chex.assert_trees_all_close(act, mu)
    assert jnp.array_equal(
        jax.random.key_data(acted.key), jax.random.key_data(jax.random.key(0))
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"actsize": 0}, "actsize must be positive"),
        ({"eps": 0.0}, "eps must be positive"),
    ],
)
def test_quad_policy_rejects_invalid_configuration(kwargs, message):
    """The action size and the precision floor must be positive."""
    config = {"actsize": 2, "eps": 1.0} | kwargs
    with pytest.raises(ValueError, match=message):
        QuadPolicy(value=CountedValue(), loc=ActionValues(), p=ActionValues(), **config)


def test_greedy_policy_carries_q_and_reads_eps_from_state():
    """Greedy acting uses the carried values; eps is replaceable state."""
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    head = GreedyPolicy(q=ActionValues())
    obs = jnp.array([[0.5, 0.0], [-0.5, 0.0], [1.0, 0.0]])
    actor = Actor(body=Body(), policy=head)
    state = actor.init(jax.random.key(0), body=zero, policy=head.init(zero, eps=0.0))

    greedy, applied = jax.jit(head.apply)(obs, state.policy)
    act, acted = jax.jit(actor.act)(obs, state)
    mode, _ = jax.jit(replace(actor, deterministic=True).act)(obs, state)
    explore = replace(state, policy=replace(state.policy, eps=jnp.array(1.0)))
    explored = jax.vmap(lambda key: actor.act(obs, replace(explore, key=key))[0])(
        jax.random.split(jax.random.key(1), 64)
    )

    assert isinstance(greedy, Greedy)
    assert jnp.array_equal(greedy.q, jnp.stack((obs[:, 0], -obs[:, 0]), axis=-1))
    assert greedy.eps == 0
    assert applied.q.count == 1
    assert applied.eps == 0
    assert jnp.array_equal(act, jnp.array([0, 1, 0]))
    assert jnp.array_equal(mode, act)
    assert acted.policy.q.count == 1
    assert not jnp.array_equal(acted.key, state.key)
    assert jnp.any(explored != act)


def test_greedy_policy_rejects_misaligned_values():
    """Action values must keep the feature leading axes."""

    @dataclass
    class Flat:
        def apply(self, x, state):
            return jnp.zeros(4), state

    head = GreedyPolicy(q=Flat())

    with pytest.raises(AssertionError):
        head.apply(jnp.ones((2, 3)), head.init(None, eps=0.1))


def test_normal_policy_threads_its_child_states():
    """Independent location and log-scale parameters produce a distribution."""
    features = jnp.ones((3, 2))
    loc_net = Module(static=Dense(weight=None, bias=None))
    scale_net = Module(static=Dense(weight=None, bias=None))
    policy = NormalPolicy(loc=loc_net, log_scale=scale_net, actsize=2)
    policy_state = policy.init(
        loc=loc_net.init(Dense(weight=jnp.eye(2), bias=jnp.zeros(2))),
        log_scale=scale_net.init(
            Dense(weight=jnp.zeros((2, 2)), bias=jnp.full(2, -0.5))
        ),
    )

    pi, _ = jax.jit(policy.apply)(features, policy_state)

    chex.assert_shape(pi.loc, (3, 2))
    chex.assert_shape(pi.log_scale, (3, 2))


def test_tanh_policy_threads_its_child_states_into_bounded_actions():
    """Location and log-scale states produce a TanhNormal that an Actor uses."""
    features = jnp.ones((3, 2))
    loc_net = Module(static=Dense(weight=None, bias=None))
    scale_net = Module(static=Dense(weight=None, bias=None))
    policy = TanhPolicy(loc=loc_net, log_scale=scale_net, actsize=2)
    policy_state = policy.init(
        loc=loc_net.init(Dense(weight=jnp.eye(2), bias=jnp.zeros(2))),
        log_scale=scale_net.init(
            Dense(weight=jnp.zeros((2, 2)), bias=jnp.full(2, -0.5))
        ),
    )
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    actor = Actor(body=Body(), policy=policy)
    state = actor.init(jax.random.key(0), body=zero, policy=policy_state)

    pi, _ = jax.jit(policy.apply)(features, policy_state)
    act, _ = jax.jit(actor.act)(features, state)
    mode, _ = jax.jit(replace(actor, deterministic=True).act)(features, state)

    assert isinstance(pi, TanhNormal)
    chex.assert_shape(pi.loc, (3, 2))
    chex.assert_shape(pi.log_scale, (3, 2))
    chex.assert_shape(act, (3, 2))
    assert jnp.all(jnp.abs(act) < 1)
    assert jnp.allclose(mode, jnp.tanh(features))


def test_tanh_policy_rejects_nonpositive_actsize():
    """The action event needs at least one dimension."""
    with pytest.raises(ValueError, match="actsize must be positive"):
        TanhPolicy(loc=ActionValues(), log_scale=ActionValues(), actsize=0)


def test_uniform_policy_acts_within_its_bounds_for_any_batch():
    """An Actor with a UniformPolicy samples bounded actions shaped by features."""
    low, high = jnp.array([-2.0, 0.0, -1.0]), jnp.array([2.0, 1.0, -0.5])
    policy = UniformPolicy(actsize=3, low=low, high=high)
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    actor = Actor(body=Body(), policy=policy)
    state = actor.init(jax.random.key(0), body=zero, policy=policy.init())
    features = jnp.ones((4, 5, 2))

    pi, _ = jax.jit(policy.apply)(features, policy.init())
    act, acted = jax.jit(actor.act)(features, state)
    again, _ = jax.jit(actor.act)(features, acted)
    unit, _ = UniformPolicy(actsize=3).apply(features, policy.init())

    assert isinstance(pi, Uniform)
    chex.assert_shape([pi.low, pi.high, act], (4, 5, 3))
    assert jnp.all(act >= low) and jnp.all(act < high)
    assert not jnp.allclose(act, again)
    assert jnp.all(unit.low == -1.0) and jnp.all(unit.high == 1.0)
    with pytest.raises(TypeError, match="requires a policy with mode"):
        replace(actor, deterministic=True).act(features, state)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(actsize=0), "actsize must be positive"),
        (dict(actsize=2, low=1.0, high=1.0), "low must be less than high"),
        (dict(actsize=2, low=jnp.array([-1.0, 2.0])), "low must be less than high"),
    ],
)
def test_uniform_policy_rejects_invalid_configuration(kwargs, message):
    """The action event needs a dimension and every bound a positive width."""
    with pytest.raises(ValueError, match=message):
        UniformPolicy(**kwargs)


def test_dirac_policy_threads_its_child_state_into_deterministic_actions():
    """A deterministic Actor acts with the transform output and cannot sample."""
    features = jnp.ones((4, 5, 2))
    loc_net = Module(static=Dense(weight=None, bias=None))
    policy = DiracPolicy(loc=loc_net, actsize=2)
    policy_state = policy.init(
        loc_net.init(Dense(weight=0.5 * jnp.eye(2), bias=jnp.array([1.0, -1.0])))
    )
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    actor = Actor(body=Body(), policy=policy, deterministic=True)
    state = actor.init(jax.random.key(0), body=zero, policy=policy_state)

    pi, _ = jax.jit(policy.apply)(features, policy_state)
    act, acted = jax.jit(actor.act)(features, state)

    assert isinstance(pi, Dirac)
    chex.assert_shape([pi.loc, act], (4, 5, 2))
    assert jnp.allclose(act, jnp.broadcast_to(jnp.array([1.5, -0.5]), (4, 5, 2)))
    assert acted.body.count == 1
    assert jnp.array_equal(
        jax.random.key_data(acted.key), jax.random.key_data(state.key)
    )
    with pytest.raises(TypeError, match="requires a policy with sample"):
        replace(actor, deterministic=False).act(features, state)


def test_dirac_policy_rejects_nonpositive_actsize():
    """The action event needs at least one dimension."""
    with pytest.raises(ValueError, match="actsize must be positive"):
        DiracPolicy(loc=ActionValues(), actsize=0)


def test_actor_critic_act_evaluates_only_action_dependencies():
    """Acting advances the shared body and policy, but not the value head."""
    zero = Calls(count=jnp.array(0, dtype=jnp.int32))
    agent = ActorCritic(
        body=Body(),
        policy=Policy(),
        value=CountedValue(),
        deterministic=True,
    )
    state = agent.init(jax.random.key(0), body=zero, policy=zero, value=zero)

    _, applied = jax.jit(agent.vpi)(jnp.ones((3, 2)), state)
    _, valued = jax.jit(agent.v)(jnp.ones((3, 2)), state)
    act, acted = jax.jit(agent.act)(jnp.ones((3, 2)), state)

    assert jnp.array_equal(act, jnp.zeros(3, dtype=jnp.int32))
    assert applied.body.count == 1
    assert applied.value.count == 1
    assert applied.policy.count == 1
    assert valued.body.count == 1
    assert valued.value.count == 1
    assert valued.policy.count == 0
    assert acted.body.count == 1
    assert acted.value.count == 0
    assert acted.policy.count == 1
    assert jnp.array_equal(acted.key, state.key)


def test_actor_critic_forwards_structured_observations_and_features():
    """Agent composition preserves pytree inputs and intermediate features."""
    agent = ActorCritic(
        body=StructuredBody(),
        policy=StructuredPolicy(),
        value=StructuredValue(),
        deterministic=True,
    )
    state = agent.init(jax.random.key(0), body=None, policy=None, value=None)
    obs = {
        "left": jnp.array([2.0, 1.0]),
        "right": jnp.array([1.0, 3.0]),
    }

    value_policy, _ = jax.jit(agent.vpi)(obs, state)
    act, _ = jax.jit(agent.act)(obs, state)

    assert jnp.array_equal(value_policy.v, jnp.array([3.0, 4.0]))
    assert jnp.array_equal(act, jnp.array([0, 0]))
