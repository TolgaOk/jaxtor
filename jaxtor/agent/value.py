"""Value heads that map features to arrays of values.

Each head attaches one value quantity to a generic transform while threading
child state::

    v = VHead(net=value_net)
    v_state = v.init(value_state)
    values, v_state = v.apply(features, v_state)

The final input axis contains features; arbitrary leading axes are preserved.
"""

from __future__ import annotations

from typing import Protocol

import chex
import jax
import jax.numpy as jnp
from chex import dataclass


def _assert_feature_array(x: jax.Array) -> None:
    """Require an array with a final feature axis."""
    if x.ndim < 1:
        raise ValueError("input must have a final feature axis")


def _assert_value(value: jax.Array, features: jax.Array) -> None:
    """Require one scalar value per leading feature index."""
    chex.assert_shape(value, features.shape[:-1])


class Transform[In, Out, S](Protocol):
    """Stateful transform consumed by semantic heads."""

    def apply(self, x: In, state: S, /) -> tuple[Out, S]: ...


@dataclass
class VHead[NetS]:
    """Produce one scalar state value from each feature vector.

    Required protocols::

        net.apply(features, net_state) -> (values: jax.Array, net_state)

    Attributes:
        net: Transform producing vectors with a final singleton axis.

    Public dataclasses:
        State: Complete child-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce ``V(s)``.
    """

    net: Transform[jax.Array, jax.Array, NetS]

    @dataclass
    class State[NetData]:
        """Value-head state mirroring its child transform.

        Attributes:
            net: Value-transform state.
        """

        net: NetData

    def init(self, net: NetS) -> VHead.State[NetS]:
        """Store the initialized child state."""
        return self.State(net=net)

    def apply(
        self,
        features: jax.Array,
        state: VHead.State[NetS],
    ) -> tuple[jax.Array, VHead.State[NetS]]:
        """Produce one scalar value per feature vector."""
        _assert_feature_array(features)
        value, net = self.net.apply(features, state.net)
        chex.assert_shape(value, (*features.shape[:-1], 1))
        return value[..., 0], self.State(net=net)


@dataclass
class QHead[NetS]:
    """Produce all finite-action values from each feature vector.

    Required protocols::

        net.apply(features, net_state) -> (q_values: jax.Array, net_state)

    Attributes:
        n_actions: Size of the final action-value axis.
        net: Transform producing action-value vectors.

    Public dataclasses:
        State: Complete child-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce ``Q(s, .)``.
    """

    n_actions: int
    net: Transform[jax.Array, jax.Array, NetS]

    @dataclass
    class State[NetData]:
        """Action-value-head state mirroring its child transform.

        Attributes:
            net: Action-value-transform state.
        """

        net: NetData

    def __post_init__(self) -> None:
        """Validate the action count."""
        if self.n_actions < 1:
            raise ValueError("n_actions must be positive")

    def init(self, net: NetS) -> QHead.State[NetS]:
        """Store the initialized child state."""
        return self.State(net=net)

    def apply(
        self,
        features: jax.Array,
        state: QHead.State[NetS],
    ) -> tuple[jax.Array, QHead.State[NetS]]:
        """Produce all action values for every feature vector."""
        _assert_feature_array(features)
        q, net = self.net.apply(features, state.net)
        chex.assert_shape(q, (*features.shape[:-1], self.n_actions))
        return q, self.State(net=net)


@dataclass
class QsaHead[ValS]:
    """Produce ``Q(s, a)`` from state features and one action.

    Required protocols::

        value.apply(concatenated_input, value_state) -> (q: jax.Array, value_state)

    Attributes:
        value: Transform applied after concatenating features and actions.

    Public dataclasses:
        State: Complete child-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce ``Q(s, a)``.
    """

    value: Transform[jax.Array, jax.Array, ValS]

    @dataclass
    class State[ValData]:
        """State-action-value-head state.

        Attributes:
            value: State-action-value-transform state.
        """

        value: ValData

    def init(self, value: ValS) -> QsaHead.State[ValS]:
        """Store the initialized child state."""
        return self.State(value=value)

    def apply(
        self,
        features: jax.Array,
        act: jax.Array,
        state: QsaHead.State[ValS],
    ) -> tuple[jax.Array, QsaHead.State[ValS]]:
        """Concatenate state features and actions, then evaluate them."""
        _assert_feature_array(features)
        _assert_feature_array(act)
        chex.assert_rank(act, features.ndim)
        chex.assert_equal_shape_prefix([features, act], features.ndim - 1)
        q, value = self.value.apply(
            jnp.concatenate((features, act), axis=-1),
            state.value,
        )
        _assert_value(q, features)
        return q, self.State(value=value)
