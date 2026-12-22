"""Policy heads and the distributions they produce.

A head maps features to a distribution, a parameter pytree whose operations
are pure::

    pi = CategoricalHead(n_actions=4, logits=logit_net)
    pi_state = pi.init(logit_state)
    dist, pi_state = pi.apply(features, pi_state)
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
import jax.scipy as jsp
from chex import dataclass

_LOG_TWO_PI = math.log(2.0 * math.pi)


def _assert_feature_array(x: jax.Array) -> None:
    """Require an array with a final feature axis."""
    if x.ndim < 1:
        raise ValueError("input must have a final feature axis")


class Transform[In, Out, S](Protocol):
    """Stateful transform consumed by policy heads."""

    def apply(self, x: In, state: S, /) -> tuple[Out, S]: ...


class Distribution[Act, Eval](Protocol):
    """Pure action distribution."""

    def sample(self, key: jax.Array) -> Act: ...
    def evaluate(self, act: Act) -> Eval: ...
    def mode(self) -> Act: ...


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
class DiagNormal:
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
class Normal:
    """Multivariate Normal distribution over one vector-valued event axis.

    Attributes:
        loc: Distribution location, shaped ``[..., D]``.
        cov: Positive-definite covariance matrix, shaped ``[..., D, D]``.

    Public methods:
        sample: Draw an event.
        evaluate: Compute log-probability and entropy.
        mode: Return the distribution mean.
    """

    loc: jax.Array
    cov: jax.Array

    def _broadcast(self) -> tuple[jax.Array, jax.Array]:
        """Broadcast locations and covariance matrices over common leading axes."""
        if self.loc.ndim < 1:
            raise ValueError("loc must have a final event axis")
        if self.cov.ndim < 2:
            raise ValueError("cov must have two final event axes")
        event_size = self.loc.shape[-1]
        if self.cov.shape[-2:] != (event_size, event_size):
            raise ValueError("cov event axes must match the loc event axis")
        shape = jnp.broadcast_shapes(self.loc.shape[:-1], self.cov.shape[:-2])
        return (
            jnp.broadcast_to(self.loc, (*shape, event_size)),
            jnp.broadcast_to(self.cov, (*shape, event_size, event_size)),
        )

    def sample(self, key: jax.Array) -> jax.Array:
        """Draw an event using a Cholesky covariance factor."""
        loc, cov = self._broadcast()
        noise = jax.random.normal(key, loc.shape)
        return loc + jnp.einsum("...ij,...j->...i", jnp.linalg.cholesky(cov), noise)

    def evaluate(self, act: jax.Array) -> Evaluation:
        """Compute joint log-probability and entropy for ``act``."""
        loc, cov = self._broadcast()
        act, loc = jnp.broadcast_arrays(act, loc)
        event_size = loc.shape[-1]
        cov = jnp.broadcast_to(cov, (*loc.shape[:-1], event_size, event_size))
        chol = jnp.linalg.cholesky(cov)
        standardized = jsp.linalg.solve_triangular(
            chol,
            (act - loc)[..., None],
            lower=True,
        )[..., 0]
        log_det = 2.0 * jnp.sum(
            jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)),
            axis=-1,
        )
        return Evaluation(
            logp=-0.5
            * (event_size * _LOG_TWO_PI + log_det + jnp.sum(standardized**2, -1)),
            entropy=0.5 * (event_size * (1.0 + _LOG_TWO_PI) + log_det),
        )

    def mode(self) -> jax.Array:
        """Return the distribution location."""
        loc, _ = self._broadcast()
        return loc


@dataclass
class Categorical:
    """Categorical distribution over the final logits axis.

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
class CategoricalHead[LogitS]:
    """Produce categorical policy distributions from feature vectors.

    Required protocols::

        logits.apply(features, logits_state) -> (logits: jax.Array, logits_state)

    Attributes:
        n_actions: Number of categorical actions.
        logits: Transform producing unnormalized logits.

    Public dataclasses:
        State: Complete logits-transform state.

    Public methods:
        init: Store the initialized child state.
        apply: Produce :class:`Categorical`.
    """

    n_actions: int
    logits: Transform[jax.Array, jax.Array, LogitS]

    @dataclass
    class State[LogitData]:
        """Categorical-head state.

        Attributes:
            logits: Logit-transform state.
        """

        logits: LogitData

    def __post_init__(self) -> None:
        """Validate the action count."""
        if self.n_actions < 1:
            raise ValueError("n_actions must be positive")

    def init(self, logits: LogitS) -> CategoricalHead.State[LogitS]:
        """Store the initialized child state."""
        return self.State(logits=logits)

    def apply(
        self,
        features: jax.Array,
        state: CategoricalHead.State[LogitS],
    ) -> tuple[Categorical, CategoricalHead.State[LogitS]]:
        """Produce one categorical distribution per feature vector."""
        _assert_feature_array(features)
        logits, logits_state = self.logits.apply(features, state.logits)
        chex.assert_shape(logits, (*features.shape[:-1], self.n_actions))
        return Categorical(logits=logits), self.State(logits=logits_state)


@dataclass
class DiagNormalHead[LocS, LogScaleS]:
    """Produce diagonal-Normal policy distributions from feature vectors.

    Required protocols::

        loc.apply(features, loc_state) -> (location: jax.Array, loc_state)
        log_scale.apply(features, log_scale_state)
            -> (log_scale: jax.Array, log_scale_state)

    Attributes:
        act_size: Size of the vector-valued action event.
        loc: Transform producing distribution locations.
        log_scale: Transform producing log standard deviations.

    Public dataclasses:
        State: Complete child-state tree.

    Public methods:
        init: Combine initialized child states.
        apply: Produce :class:`DiagNormal`.
    """

    act_size: int
    loc: Transform[jax.Array, jax.Array, LocS]
    log_scale: Transform[jax.Array, jax.Array, LogScaleS]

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
        if self.act_size < 1:
            raise ValueError("act_size must be positive")

    def init(
        self,
        loc: LocS,
        log_scale: LogScaleS,
    ) -> DiagNormalHead.State[LocS, LogScaleS]:
        """Combine initialized child states."""
        return self.State(loc=loc, log_scale=log_scale)

    def apply(
        self,
        features: jax.Array,
        state: DiagNormalHead.State[LocS, LogScaleS],
    ) -> tuple[DiagNormal, DiagNormalHead.State[LocS, LogScaleS]]:
        """Produce one diagonal-Normal distribution per feature vector."""
        _assert_feature_array(features)
        loc, loc_state = self.loc.apply(features, state.loc)
        log_scale, log_scale_state = self.log_scale.apply(
            features,
            state.log_scale,
        )
        shape = (*features.shape[:-1], self.act_size)
        chex.assert_shape(loc, shape)
        chex.assert_shape(log_scale, shape)
        return (
            DiagNormal(loc=loc, log_scale=log_scale),
            self.State(loc=loc_state, log_scale=log_scale_state),
        )
