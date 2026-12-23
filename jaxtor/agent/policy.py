"""Policy heads and the policy objects they produce.

A head maps features to a policy object, a parameter pytree whose operations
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
from dataclasses import dataclass as static_dataclass
from functools import partial
from typing import ClassVar, Protocol

import chex
import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass
from jax.typing import ArrayLike

from jaxtor.agent.model import Module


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

    _LOG_TWO_PI: ClassVar[float] = math.log(2.0 * math.pi)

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
        logp = -0.5 * (standardized**2 + 2.0 * log_scale + Normal._LOG_TWO_PI)
        return jnp.sum(logp, axis=-1)

    @staticmethod
    def _entropy(log_scale: jax.Array) -> jax.Array:
        """Compute joint entropy over the final event axis."""
        entropy = log_scale + 0.5 * (1.0 + Normal._LOG_TWO_PI)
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


@dataclass
class TanhNormal:
    """Diagonal Normal over one vector-valued event axis, squashed by ``tanh``.

    Actions lie in ``(-1, 1)``. Log-densities include the change of variables
    ``-sum log(1 - tanh(u) ** 2)``, computed stably from the pre-squash value
    ``u``. The entropy has no closed form, so there is no ``evaluate``.

    Attributes:
        loc: Pre-squash location, shaped ``(..., action_dim)``.
        log_scale: Pre-squash log standard deviation, broadcastable to ``loc``.

    Public methods:
        sample: Draw a bounded action.
        sample_logp: Draw a bounded action and its log-density.
        logp: Compute the log-density of bounded actions.
        mode: Return ``tanh(loc)``.
    """

    _LOG_TWO_PI: ClassVar[float] = math.log(2.0 * math.pi)
    _LOG_TWO: ClassVar[float] = math.log(2.0)
    _EDGE: ClassVar[float] = 1e-6

    loc: jax.Array
    log_scale: jax.Array

    def _broadcast(self) -> tuple[jax.Array, jax.Array]:
        """Broadcast location and log-scale to a common parameter shape."""
        loc, log_scale = jnp.broadcast_arrays(self.loc, self.log_scale)
        return loc, log_scale

    def _pre(self, key: jax.Array) -> jax.Array:
        """Draw a pre-squash Normal sample."""
        loc, log_scale = self._broadcast()
        return loc + jnp.exp(log_scale) * jax.random.normal(key, loc.shape)

    def _logp(self, pre: jax.Array) -> jax.Array:
        """Compute the bounded log-density from pre-squash values."""
        loc, log_scale = self._broadcast()
        standardized = (pre - loc) * jnp.exp(-log_scale)
        normal = -0.5 * (standardized**2 + 2.0 * log_scale + self._LOG_TWO_PI)
        log_det = 2.0 * (self._LOG_TWO - pre - jax.nn.softplus(-2.0 * pre))
        return jnp.sum(normal - log_det, axis=-1)

    def sample(self, key: jax.Array) -> jax.Array:
        """Draw a bounded action."""
        return jnp.tanh(self._pre(key))

    def sample_logp(self, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Draw a bounded action and its log-density without inverting ``tanh``."""
        pre = self._pre(key)
        return jnp.tanh(pre), self._logp(pre)

    def logp(self, act: jax.Array) -> jax.Array:
        """Compute the log-density of actions, clipped strictly inside ``(-1, 1)``."""
        edge = 1.0 - self._EDGE
        return self._logp(jnp.arctanh(jnp.clip(act, -edge, edge)))

    def mode(self) -> jax.Array:
        """Return the squashed location."""
        loc, _ = self._broadcast()
        return jnp.tanh(loc)


@dataclass
class TanhPolicy[LocS, LogScaleS]:
    """Produce tanh-squashed diagonal-Normal policies from feature vectors.

    Required protocols::

        loc.apply(feat, loc_state) -> (location: jax.Array, loc_state)
        log_scale.apply(feat, log_scale_state)
            -> (log_scale: jax.Array, log_scale_state)

    Attributes:
        loc: Transform producing pre-squash locations.
        log_scale: Transform producing pre-squash log standard deviations.
        actsize: Size of the vector-valued action event.

    Public dataclasses:
        State: Complete child-state tree.

    Public methods:
        init: Combine initialized child states.
        apply: Produce :class:`TanhNormal`.
    """

    loc: Transform[jax.Array, jax.Array, LocS]
    log_scale: Transform[jax.Array, jax.Array, LogScaleS]
    actsize: int

    @dataclass
    class State[LocData, LogScaleData]:
        """Tanh-policy child-state tree.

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
    ) -> TanhPolicy.State[LocS, LogScaleS]:
        """Combine initialized child states."""
        return self.State(loc=loc, log_scale=log_scale)

    def apply(
        self,
        feat: jax.Array,
        state: TanhPolicy.State[LocS, LogScaleS],
    ) -> tuple[TanhNormal, TanhPolicy.State[LocS, LogScaleS]]:
        """Produce one tanh-squashed Normal policy per feature vector."""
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
            TanhNormal(loc=loc, log_scale=log_scale),
            self.State(loc=loc_state, log_scale=log_scale_state),
        )


@dataclass
class Quad:
    """Quadratic action values with a closed-form greedy action.

    .. code-block:: text

        Q(s, a) = V(s) - 1/2 sum_i prec_i(s) (a_i - loc_i(s))^2

    The greedy action is ``loc``, and ``v`` is its value.

    Attributes:
        v: State values ``V(s) = max_a Q(s, a)``.
        loc: Greedy actions, shaped ``(..., actsize)``.
        prec: Positive diagonal precisions, shaped like ``loc``.

    Public methods:
        q: Evaluate ``Q(s, a)``.
        mode: Return the greedy action.
    """

    v: jax.Array
    loc: jax.Array
    prec: jax.Array

    def q(self, act: jax.Array) -> jax.Array:
        """Evaluate action values for actions aligned with ``loc``."""
        chex.assert_equal_shape([act, self.loc])
        return self.v - 0.5 * jnp.sum(self.prec * (act - self.loc) ** 2, axis=-1)

    def mode(self) -> jax.Array:
        """Return the greedy action."""
        return self.loc


@dataclass
class QuadPolicy[ValS, LocS, PS]:
    """Produce quadratic action values from feature vectors.

    The diagonal precisions are ``softplus(p(s)) + eps``. A deterministic
    actor acts with the greedy action :meth:`Quad.mode`.

    Required protocols::

        value.apply(feat, value_state) -> (value: jax.Array, value_state)
        loc.apply(feat, loc_state) -> (location: jax.Array, loc_state)
        p.apply(feat, p_state) -> (raw_precision: jax.Array, p_state)

    Attributes:
        value: Transform producing ``V(s)``.
        loc: Transform producing greedy actions.
        p: Transform producing unconstrained diagonal precisions.
        actsize: Size of the continuous action vector.
        eps: Positive floor added to the transformed precisions.

    Public dataclasses:
        State: Value, location, and precision states.

    Public methods:
        init: Combine initialized child states.
        apply: Produce :class:`Quad`.
    """

    value: Transform[jax.Array, jax.Array, ValS]
    loc: Transform[jax.Array, jax.Array, LocS]
    p: Transform[jax.Array, jax.Array, PS]
    actsize: int
    eps: float = 1.0

    @dataclass
    class State[ValData, LocData, PData]:
        """Quadratic-policy child-state tree.

        Attributes:
            value: Value-transform state.
            loc: Location-transform state.
            p: Precision-transform state.
        """

        value: ValData
        loc: LocData
        p: PData

    def __post_init__(self) -> None:
        """Validate the action size and precision floor."""
        if self.actsize < 1:
            raise ValueError("actsize must be positive")
        if self.eps <= 0:
            raise ValueError("eps must be positive")

    def init(
        self,
        value: ValS,
        loc: LocS,
        p: PS,
    ) -> QuadPolicy.State[ValS, LocS, PS]:
        """Combine initialized child states."""
        return self.State(value=value, loc=loc, p=p)

    def apply(
        self,
        feat: jax.Array,
        state: QuadPolicy.State[ValS, LocS, PS],
    ) -> tuple[Quad, QuadPolicy.State[ValS, LocS, PS]]:
        """Produce quadratic action values for every feature vector."""
        _assert_feature_array(feat)
        v, value = self.value.apply(feat, state.value)
        loc, loc_state = self.loc.apply(feat, state.loc)
        raw_p, p_state = self.p.apply(feat, state.p)
        shape = (*feat.shape[:-1], self.actsize)
        chex.assert_shape(loc, shape)
        chex.assert_shape(raw_p, shape)
        chex.assert_shape(v, feat.shape[:-1])
        return (
            Quad(v=v, loc=loc, prec=jax.nn.softplus(raw_p) + self.eps),
            self.State(value=value, loc=loc_state, p=p_state),
        )


@dataclass
class Greedy:
    """Epsilon-greedy policy over finite-action values.

    Attributes:
        q: Action values ``Q(s, .)``, shaped ``(..., nact)``.
        eps: Probability of a uniform action, broadcastable to the leading axes.

    Public methods:
        sample: Draw an epsilon-greedy action.
        mode: Return the highest-value action.
    """

    q: jax.Array
    eps: jax.Array

    def sample(self, key: jax.Array) -> jax.Array:
        """Draw a uniform action with probability ``eps``, else the greedy one."""
        explore_key, uniform_key = jax.random.split(key)
        greedy = self.mode()
        explore = jax.random.uniform(explore_key, greedy.shape) < self.eps
        uniform = jax.random.randint(uniform_key, greedy.shape, 0, self.q.shape[-1])
        return jnp.where(explore, uniform, greedy)

    def mode(self) -> jax.Array:
        """Return the highest-value action."""
        return jnp.argmax(self.q, axis=-1)


@dataclass
class GreedyPolicy[QS]:
    """Produce epsilon-greedy policies from finite-action values.

    The exploration probability is state, so a script anneals it by replacing
    ``eps``. The produced :class:`Greedy` carries ``q`` for learning targets.

    Required protocols::

        q.apply(feat, q_state) -> (q: jax.Array, q_state)

    Attributes:
        q: Transform producing ``Q(s, .)`` over a final action axis.

    Public dataclasses:
        State: Action-value state and exploration probability.

    Public methods:
        init: Store the action-value state and exploration probability.
        apply: Produce :class:`Greedy`.
    """

    q: Transform[jax.Array, jax.Array, QS]

    @dataclass
    class State[QData]:
        """Greedy-policy state.

        Attributes:
            q: Action-value-transform state.
            eps: Probability of a uniform action.
        """

        q: QData
        eps: jax.Array

    def init(self, q: QS, eps: float | jax.Array) -> GreedyPolicy.State[QS]:
        """Store the action-value state and exploration probability."""
        return self.State(q=q, eps=jnp.asarray(eps, dtype=jnp.float32))

    def apply(
        self,
        feat: jax.Array,
        state: GreedyPolicy.State[QS],
    ) -> tuple[Greedy, GreedyPolicy.State[QS]]:
        """Produce one epsilon-greedy policy per feature vector."""
        _assert_feature_array(feat)
        q, q_state = self.q.apply(feat, state.q)
        chex.assert_shape(q, (*feat.shape[:-1], None))
        return Greedy(q=q, eps=state.eps), self.State(q=q_state, eps=state.eps)


@dataclass
class Uniform:
    """Uniform distribution over a box of vector-valued actions.

    Attributes:
        low: Lower bounds, shaped ``(..., action_dim)``.
        high: Upper bounds, broadcastable to ``low``.

    Public methods:
        sample: Draw an action.
    """

    low: jax.Array
    high: jax.Array

    def sample(self, key: jax.Array) -> jax.Array:
        """Draw an action uniformly from ``[low, high)``."""
        low, high = jnp.broadcast_arrays(self.low, self.high)
        return jax.random.uniform(key, low.shape, minval=low, maxval=high)


@dataclass
class UniformPolicy:
    """Produce uniform policies over a box of actions, ignoring features.

    Uniform actions explore before learning, for example while filling a replay
    buffer. Features set only the batch shape. The default bounds give
    ``[-1, 1]``, the action range of tanh-squashed policies.

    Attributes:
        actsize: Size of the vector-valued action event.
        low: Lower action bounds, broadcastable to ``(actsize,)``.
        high: Upper action bounds, broadcastable to ``(actsize,)``.

    Public dataclasses:
        State: Empty state.

    Public methods:
        init: Return the empty state.
        apply: Produce :class:`Uniform`.
    """

    actsize: int
    low: ArrayLike = -1.0
    high: ArrayLike = 1.0

    @dataclass
    class State:
        """Empty uniform-policy state."""

    def __post_init__(self) -> None:
        """Validate the action-event size and bounds."""
        if self.actsize < 1:
            raise ValueError("actsize must be positive")
        if np.any(np.asarray(self.low) >= np.asarray(self.high)):
            raise ValueError("low must be less than high")

    def init(self) -> UniformPolicy.State:
        """Return the empty state."""
        return self.State()

    def apply(
        self,
        feat: jax.Array,
        state: UniformPolicy.State,
    ) -> tuple[Uniform, UniformPolicy.State]:
        """Produce one uniform policy per feature vector."""
        _assert_feature_array(feat)
        shape = (*feat.shape[:-1], self.actsize)
        low = jnp.broadcast_to(jnp.asarray(self.low), shape)
        high = jnp.broadcast_to(jnp.asarray(self.high), shape)
        return Uniform(low=low, high=high), state


@dataclass
class Dirac:
    """Point mass on one vector-valued action.

    A deterministic actor acts with this action. Exploration noise, if any,
    comes from a wrapper such as ``OuActor``.

    Attributes:
        loc: The action, shaped ``(..., action_dim)``.

    Public methods:
        mode: Return the action.
    """

    loc: jax.Array

    def mode(self) -> jax.Array:
        """Return the action."""
        return self.loc


@dataclass
class DiracPolicy[LocS]:
    """Produce deterministic policies from feature vectors.

    Action bounds belong to the location transform, for example a final
    ``tanh`` for actions in ``[-1, 1]``.

    Required protocols::

        loc.apply(feat, loc_state) -> (action: jax.Array, loc_state)

    Attributes:
        loc: Transform producing actions.
        actsize: Size of the vector-valued action event.

    Public dataclasses:
        State: Location-transform state.

    Public methods:
        init: Store the initialized location state.
        apply: Produce :class:`Dirac`.
    """

    loc: Transform[jax.Array, jax.Array, LocS]
    actsize: int

    @dataclass
    class State[LocData]:
        """Dirac-policy child-state tree.

        Attributes:
            loc: Location-transform state.
        """

        loc: LocData

    def __post_init__(self) -> None:
        """Validate the action-event size."""
        if self.actsize < 1:
            raise ValueError("actsize must be positive")

    def init(self, loc: LocS) -> DiracPolicy.State[LocS]:
        """Store the initialized location state."""
        return self.State(loc=loc)

    def apply(
        self,
        feat: jax.Array,
        state: DiracPolicy.State[LocS],
    ) -> tuple[Dirac, DiracPolicy.State[LocS]]:
        """Produce one point-mass policy per feature vector."""
        _assert_feature_array(feat)
        loc, loc_state = self.loc.apply(feat, state.loc)
        chex.assert_shape(loc, (*feat.shape[:-1], self.actsize))
        return Dirac(loc=loc), self.State(loc=loc_state)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["feat", "predict"],
    meta_fields=["actsize", "steps", "time_dim", "scale", "reverse"],
)
@static_dataclass(frozen=True)
class Flow:
    """Continuous policy that transports Gaussian noise to actions.

    Sampling integrates a predicted velocity field with Euler steps. A flow has
    no tractable density, entropy, or mode. Features and network parameters are
    pytree leaves; integration settings are static metadata.

    Attributes:
        feat: Conditioning features, shaped ``(..., feat_size)``.
        predict: Velocity network bound to its parameters.
        actsize: Size of the vector-valued action event.
        steps: Number of Euler steps.
        time_dim: Even number of Fourier time features.
        scale: Multiplier on predicted velocities.
        reverse: Integrate from time one to zero instead of zero to one; noise
            is the starting point either way.

    Public methods:
        velocity: Predict velocities for times and noisy actions.
        decode: Transport supplied noise to actions.
        sample: Transport fresh Gaussian noise to actions.
    """

    feat: jax.Array
    predict: jax.tree_util.Partial
    actsize: int
    steps: int
    time_dim: int
    scale: float
    reverse: bool = False

    def velocity(self, t: jax.Array, x: jax.Array) -> jax.Array:
        """Predict velocities from features, actions, and Fourier time features.

        The network reads ``(feat, x, cos(2**k t), sin(2**k t))``. ``x`` is
        ``(*batch, *probes, actsize)`` and ``t`` is ``(*batch, *probes, 1)``,
        where ``batch`` matches the features' leading axes; features broadcast
        over the probe axes.
        """
        chex.assert_shape(x, (*x.shape[:-1], self.actsize))
        chex.assert_shape(t, (*x.shape[:-1], 1))
        if x.ndim < self.feat.ndim:
            raise ValueError("actions must include the feature batch axes")
        batch = self.feat.shape[:-1]
        chex.assert_equal_shape_prefix((x, self.feat), len(batch))
        if not all(jnp.issubdtype(a.dtype, jnp.floating) for a in (t, x, self.feat)):
            raise ValueError("times, actions, and features must be floating-point")
        extra = x.ndim - self.feat.ndim
        feat = self.feat.reshape((*batch, *((1,) * extra), self.feat.shape[-1]))
        feat = jnp.broadcast_to(feat, (*x.shape[:-1], feat.shape[-1]))
        phase = t * jnp.exp2(jnp.arange(self.time_dim // 2, dtype=t.dtype))
        inputs = jnp.concatenate((feat, x, jnp.cos(phase), jnp.sin(phase)), -1)
        v = self.predict(inputs)
        chex.assert_equal_shape((v, x))
        return self.scale * v

    def decode(self, noise: jax.Array) -> jax.Array:
        """Integrate noise with left-endpoint Euler steps.

        ``noise`` is ``(*batch, *probes, actsize)``, and the actions have the
        same shape.
        """
        chex.assert_shape(noise, (*noise.shape[:-1], self.actsize))
        if not jnp.issubdtype(noise.dtype, jnp.floating):
            raise ValueError("noise must be floating-point")
        if self.reverse:
            path = jnp.linspace(1.0, 0.0, self.steps + 1, dtype=noise.dtype)
            times, increments = path[:-1], jnp.diff(path)
        else:
            dt = jnp.asarray(1 / self.steps, dtype=noise.dtype)
            times = jnp.arange(self.steps, dtype=noise.dtype) * dt
            increments = jnp.full_like(times, dt)

        def step(x, inputs):
            t, dt = inputs
            t = jnp.broadcast_to(t, (*x.shape[:-1], 1))
            return x + dt * self.velocity(t, x), None

        act, _ = jax.lax.scan(step, noise, (times, increments))
        return act

    def sample(self, key: jax.Array) -> jax.Array:
        """Transport one Gaussian draw per feature vector."""
        shape = (*self.feat.shape[:-1], self.actsize)
        return self.decode(jax.random.normal(key, shape, dtype=self.feat.dtype))


@dataclass
class FlowPolicy:
    """Produce flow policies from feature vectors.

    The velocity network is a parameter-only :class:`Module`, so sampling and
    velocity predictions never update state.

    Required protocols::

        net.apply(inputs, net_state) -> (velocity: jax.Array, net_state)

    Attributes:
        net: Velocity module reading features, actions, and Fourier time
            features, in that order.
        actsize: Size of the vector-valued action event.
        steps: Number of Euler steps.
        time_dim: Even number of Fourier time features.
        scale: Multiplier on predicted velocities.
        reverse: Integrate from time one to zero instead of zero to one.

    Public dataclasses:
        State: Velocity-module state.

    Public methods:
        init: Store the velocity-module state.
        apply: Produce :class:`Flow`.
    """

    net: Module[jax.Array]
    actsize: int
    steps: int = 10
    time_dim: int = 8
    scale: float = 1.0
    reverse: bool = False

    @dataclass
    class State:
        """Flow-policy state.

        Attributes:
            net: Velocity-module state.
        """

        net: Module.State[jax.Array]

    def __post_init__(self) -> None:
        """Validate the network and integration settings."""
        if not isinstance(self.net, Module):
            raise TypeError("net must be a Module")
        for name in ("actsize", "steps", "time_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.reverse, bool):
            raise ValueError("reverse must be a bool")
        if self.time_dim % 2:
            raise ValueError("time_dim must be even")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be positive and finite")

    def init(self, net: Module.State[jax.Array]) -> FlowPolicy.State:
        """Store the velocity-module state."""
        return self.State(net=net)

    def _predict(self, inputs: jax.Array, state: Module.State[jax.Array]) -> jax.Array:
        """Apply the velocity module."""
        v, _ = self.net.apply(inputs, state)
        return v

    def apply(
        self,
        feat: jax.Array,
        state: FlowPolicy.State,
    ) -> tuple[Flow, FlowPolicy.State]:
        """Produce one flow per feature vector without running the network."""
        _assert_feature_array(feat)
        if not jnp.issubdtype(feat.dtype, jnp.floating):
            raise ValueError("features must be floating-point")
        flow = Flow(
            feat=feat,
            predict=jax.tree_util.Partial(self._predict, state=state.net),
            actsize=self.actsize,
            steps=self.steps,
            time_dim=self.time_dim,
            scale=self.scale,
            reverse=self.reverse,
        )
        return flow, state
