"""Policy heads and the distributions they produce.

A head maps features to a distribution, a parameter pytree whose operations
are pure::

    pi = SoftmaxPolicy(logits=logit_net, nact=4)
    pi_state = pi.init(logit_state)
    dist, pi_state = pi.apply(feat, pi_state)
    act = dist.sample(key)
    evaluation = dist.evaluate(act)

The final input axis contains features; arbitrary leading axes are preserved.
"""

from __future__ import annotations

import math
from typing import Protocol

import chex
import jax
import jax.numpy as jnp
from chex import dataclass

_LOG_TWO_PI = math.log(2.0 * math.pi)


def _assert_feature_array(x: jax.Array) -> None:
    """Require an array with a final feature axis."""
    if x.ndim < 1:
        raise ValueError("input must have a final feature axis")


class Transform[In, Out, S](Protocol):
    """Stateful transform consumed by policy heads."""

    def apply(self, x: In, state: S, /) -> tuple[Out, S]: ...


@dataclass
class Evaluation:
    """Distribution statistics evaluated for a supplied action.

    Attributes:
        logp: Log-probability of the supplied action.
        entropy: Entropy of the distribution at the same batch indices.
    """

    logp: jax.Array
    entropy: jax.Array


@dataclass
class Normal:
    """Diagonal Normal distribution over one vector-valued event axis.

    Attributes:
        loc: Distribution location, shaped ``(..., action_dim)``.
        log_scale: Log standard deviation, broadcastable to ``loc``.

    Public methods:
        sample: Draw an action.
        evaluate: Compute joint log-probability and entropy.
        mode: Return the distribution location.
    """

    loc: jax.Array
    log_scale: jax.Array

    def _broadcast(self) -> tuple[jax.Array, jax.Array]:
        """Broadcast location and log-scale to a common parameter shape."""
        loc, log_scale = jnp.broadcast_arrays(self.loc, self.log_scale)
        return loc, log_scale

    @staticmethod
    def _logp(
        loc: jax.Array,
        log_scale: jax.Array,
        act: jax.Array,
    ) -> jax.Array:
        """Compute joint log-probability over the final event axis."""
        standardized = (act - loc) * jnp.exp(-log_scale)
        logp = -0.5 * (standardized**2 + 2.0 * log_scale + _LOG_TWO_PI)
        return jnp.sum(logp, axis=-1)

    @staticmethod
    def _entropy(log_scale: jax.Array) -> jax.Array:
        """Compute joint entropy over the final event axis."""
        entropy = log_scale + 0.5 * (1.0 + _LOG_TWO_PI)
        return jnp.sum(entropy, axis=-1)

    def sample(self, key: jax.Array) -> jax.Array:
        """Draw an action."""
        loc, log_scale = self._broadcast()
        return loc + jnp.exp(log_scale) * jax.random.normal(key, loc.shape)

    def evaluate(self, act: jax.Array) -> Evaluation:
        """Compute joint log-probability and entropy for ``act``."""
        loc, log_scale = self._broadcast()
        return Evaluation(
            logp=self._logp(loc, log_scale, act),
            entropy=self._entropy(log_scale),
        )

    def mode(self) -> jax.Array:
        """Return the distribution location."""
        loc, _ = self._broadcast()
        return loc


@dataclass
class Softmax:
    """Softmax (categorical) distribution over the final logits axis.

    Attributes:
        logits: Unnormalized logits, shaped ``(..., n_categories)``.

    Public methods:
        sample: Draw a category.
        evaluate: Compute log-probability and entropy.
        mode: Return the highest-logit category.
    """

    logits: jax.Array

    def _log_probs(self) -> jax.Array:
        """Normalize logits in log space."""
        return jax.nn.log_softmax(self.logits, axis=-1)

    @staticmethod
    def _select(log_probs: jax.Array, act: jax.Array) -> jax.Array:
        """Select the log-probability of each supplied category."""
        indices = jnp.expand_dims(act.astype(jnp.int32), axis=-1)
        return jnp.take_along_axis(log_probs, indices, axis=-1).squeeze(-1)

    def sample(self, key: jax.Array) -> jax.Array:
        """Draw a category."""
        return jax.random.categorical(key, self.logits, axis=-1)

    def evaluate(self, act: jax.Array) -> Evaluation:
        """Compute log-probability and entropy for ``act``."""
        log_probs = self._log_probs()
        probs = jax.nn.softmax(self.logits, axis=-1)
        safe_logits = jnp.where(jnp.isfinite(self.logits), self.logits, 0)
        entropy = jax.nn.logsumexp(self.logits, axis=-1) - jnp.sum(
            probs * safe_logits,
            axis=-1,
        )
        return Evaluation(
            logp=self._select(log_probs, act),
            entropy=entropy,
        )

    def mode(self) -> jax.Array:
        """Return the highest-logit category."""
        return jnp.argmax(self.logits, axis=-1)


@dataclass
class SoftmaxPolicy[LogitS]:
    """Produce softmax policy distributions from feature vectors.

    Required protocols::

        logits.apply(feat, logits_state) -> (logits: jax.Array, logits_state)

    Attributes:
        logits: Transform producing unnormalized logits.
        nact: Number of actions.

    Public dataclasses:
        State: Complete logits-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce :class:`Softmax`.
    """

    logits: Transform[jax.Array, jax.Array, LogitS]
    nact: int

    @dataclass
    class State[LogitData]:
        """Softmax-head state.

        Attributes:
            logits: Logit-transform state.
        """

        logits: LogitData

    def __post_init__(self) -> None:
        """Validate the action count."""
        if self.nact < 1:
            raise ValueError("nact must be positive")

    def init(self, logits: LogitS) -> SoftmaxPolicy.State[LogitS]:
        """Store the initialized child state."""
        return self.State(logits=logits)

    def apply(
        self,
        feat: jax.Array,
        state: SoftmaxPolicy.State[LogitS],
    ) -> tuple[Softmax, SoftmaxPolicy.State[LogitS]]:
        """Produce one categorical distribution per feature vector."""
        _assert_feature_array(feat)
        logits, logits_state = self.logits.apply(feat, state.logits)
        chex.assert_shape(logits, (*feat.shape[:-1], self.nact))
        return Softmax(logits=logits), self.State(logits=logits_state)


@dataclass
class NormalPolicy[LocS, LogScaleS]:
    """Produce diagonal-Normal policy distributions from feature vectors.

    Required protocols::

        loc.apply(feat, loc_state) -> (location: jax.Array, loc_state)
        log_scale.apply(feat, log_scale_state)
            -> (log_scale: jax.Array, log_scale_state)

    Attributes:
        loc: Transform producing distribution locations.
        log_scale: Transform producing log standard deviations.
        actsize: Size of the vector-valued action event.

    Public dataclasses:
        State: Complete child-state tree.

    Public methods:
        init: Combine initialized child states.
        apply: Produce :class:`Normal`.
    """

    loc: Transform[jax.Array, jax.Array, LocS]
    log_scale: Transform[jax.Array, jax.Array, LogScaleS]
    actsize: int

    @dataclass
    class State[LocData, LogScaleData]:
        """Diagonal-Normal-head child-state tree.

        Attributes:
            loc: Location-transform state.
            log_scale: Log-scale-transform state.
        """

        loc: LocData
        log_scale: LogScaleData

    def __post_init__(self) -> None:
        """Validate the action-event size."""
        if self.actsize < 1:
            raise ValueError("actsize must be positive")

    def init(
        self,
        loc: LocS,
        log_scale: LogScaleS,
    ) -> NormalPolicy.State[LocS, LogScaleS]:
        """Combine initialized child states."""
        return self.State(loc=loc, log_scale=log_scale)

    def apply(
        self,
        feat: jax.Array,
        state: NormalPolicy.State[LocS, LogScaleS],
    ) -> tuple[Normal, NormalPolicy.State[LocS, LogScaleS]]:
        """Produce one diagonal-Normal distribution per feature vector."""
        _assert_feature_array(feat)
        loc, loc_state = self.loc.apply(feat, state.loc)
        log_scale, log_scale_state = self.log_scale.apply(
            feat,
            state.log_scale,
        )
        shape = (*feat.shape[:-1], self.actsize)
        chex.assert_shape(loc, shape)
        chex.assert_shape(log_scale, shape)
        return (
            Normal(loc=loc, log_scale=log_scale),
            self.State(loc=loc_state, log_scale=log_scale_state),
        )
