"""Value heads that map features to arrays of values.

Each head attaches one value quantity to a generic transform while threading
child state::

    v = Value(net=value_net)
    v_state = v.init(value_state)
    values, v_state = v.apply(feat, v_state)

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


def _assert_value(value: jax.Array, feat: jax.Array) -> None:
    """Require one scalar value per leading feature index."""
    chex.assert_shape(value, feat.shape[:-1])


class Transform[In, Out, S](Protocol):
    """Stateful transform consumed by semantic heads."""

    def apply(self, x: In, state: S, /) -> tuple[Out, S]: ...


@dataclass
class Value[NetS]:
    """Produce one scalar state value from each feature vector.

    Required protocols::

        net.apply(feat, net_state) -> (values: jax.Array, net_state)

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

    def init(self, net: NetS) -> Value.State[NetS]:
        """Store the initialized child state."""
        return self.State(net=net)

    def apply(
        self,
        feat: jax.Array,
        state: Value.State[NetS],
    ) -> tuple[jax.Array, Value.State[NetS]]:
        """Produce one scalar value per feature vector."""
        _assert_feature_array(feat)
        value, net = self.net.apply(feat, state.net)
        chex.assert_shape(value, (*feat.shape[:-1], 1))
        return value[..., 0], self.State(net=net)


@dataclass
class QValue[NetS]:
    """Produce all finite-action values from each feature vector.

    Required protocols::

        net.apply(feat, net_state) -> (q_values: jax.Array, net_state)

    Attributes:
        net: Transform producing action-value vectors.
        nact: Size of the final action-value axis.

    Public dataclasses:
        State: Complete child-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce ``Q(s, .)``.
    """

    net: Transform[jax.Array, jax.Array, NetS]
    nact: int

    @dataclass
    class State[NetData]:
        """Action-value-head state mirroring its child transform.

        Attributes:
            net: Action-value-transform state.
        """

        net: NetData

    def __post_init__(self) -> None:
        """Validate the action count."""
        if self.nact < 1:
            raise ValueError("nact must be positive")

    def init(self, net: NetS) -> QValue.State[NetS]:
        """Store the initialized child state."""
        return self.State(net=net)

    def apply(
        self,
        feat: jax.Array,
        state: QValue.State[NetS],
    ) -> tuple[jax.Array, QValue.State[NetS]]:
        """Produce all action values for every feature vector."""
        _assert_feature_array(feat)
        q, net = self.net.apply(feat, state.net)
        chex.assert_shape(q, (*feat.shape[:-1], self.nact))
        return q, self.State(net=net)


@dataclass
class QsaValue[NetS]:
    """Produce ``Q(s, a)`` from state features and one action.

    Required protocols::

        net.apply(concatenated_input, net_state) -> (q: jax.Array, net_state)

    Attributes:
        net: Transform applied after concatenating features and actions.

    Public dataclasses:
        State: Complete child-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce ``Q(s, a)``.
    """

    net: Transform[jax.Array, jax.Array, NetS]

    @dataclass
    class State[NetData]:
        """State-action-value-head state.

        Attributes:
            net: State-action-value-transform state.
        """

        net: NetData

    def init(self, net: NetS) -> QsaValue.State[NetS]:
        """Store the initialized child state."""
        return self.State(net=net)

    def apply(
        self,
        feat: jax.Array,
        act: jax.Array,
        state: QsaValue.State[NetS],
    ) -> tuple[jax.Array, QsaValue.State[NetS]]:
        """Concatenate state features and actions, then evaluate them."""
        _assert_feature_array(feat)
        _assert_feature_array(act)
        chex.assert_rank(act, feat.ndim)
        chex.assert_equal_shape_prefix([feat, act], feat.ndim - 1)
        q, net = self.net.apply(
            jnp.concatenate((feat, act), axis=-1),
            state.net,
        )
        _assert_value(q, feat)
        return q, self.State(net=net)
