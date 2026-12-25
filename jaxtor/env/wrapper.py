"""Environment wrappers that transform actions at the environment boundary.

``Scale`` maps actions from ``[-1, 1]`` to an environment's action bounds::

    env = Scale(env=gymnasium.make("Pendulum-v1"), low=-2.0, high=2.0)
    mc = Mc(env=env, max_eps_len=200)

``TanhEnv`` squashes unbounded actions into ``(-1, 1)``; wrap ``Scale`` for
other bounds::

    env = TanhEnv(env=Scale(env=inner, low=-2.0, high=2.0))

``Mc`` records each action before the wrappers transform it.
"""

from __future__ import annotations

from typing import Protocol

import chex
import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass
from jax.typing import ArrayLike


class Env[S, Step](Protocol):
    """Environment capability wrapped by :class:`Scale` and :class:`TanhEnv`."""

    def init(self, key: jax.Array) -> S: ...
    def reset(self, key: jax.Array, state: S) -> tuple[chex.Numeric, S]: ...
    def step(self, key: jax.Array, act: jax.Array, state: S) -> tuple[Step, S]: ...
    def obs(self, state: S) -> chex.Numeric: ...


@dataclass
class Scale[S, Step]:
    """Map actions from ``[-1, 1]`` to the wrapped environment's action bounds.

    .. code-block:: text

        env_act = low + (act + 1) (high - low) / 2

    Policies that act in ``[-1, 1]``, such as tanh-squashed policies, then
    drive any box action space. Actions outside ``[-1, 1]`` map outside the
    bounds. The wrapper owns no state; the wrapped environment's state passes
    through unchanged.

    Required protocols::

        env.init(key) -> env_state
        env.reset(key, env_state) -> (observation, env_state)
        env.step(key, action, env_state) -> (transition, env_state)
        env.obs(env_state) -> observation

    Attributes:
        env: Wrapped environment.
        low: Lower action bounds, broadcastable to actions.
        high: Upper action bounds, broadcastable to ``low``.

    Public methods:
        init: Initialize the wrapped environment.
        reset: Reset the wrapped environment.
        step: Step the wrapped environment with scaled actions.
        obs: Read the wrapped environment's observation.
    """

    env: Env[S, Step]
    low: ArrayLike
    high: ArrayLike

    def __post_init__(self) -> None:
        """Validate that every lower bound is below its upper bound."""
        if np.any(np.asarray(self.low) >= np.asarray(self.high)):
            raise ValueError("low must be less than high")

    def init(self, key: jax.Array) -> S:
        """Initialize the wrapped environment."""
        return self.env.init(key)

    def reset(self, key: jax.Array, state: S) -> tuple[chex.Numeric, S]:
        """Reset the wrapped environment."""
        return self.env.reset(key, state)

    def step(self, key: jax.Array, act: jax.Array, state: S) -> tuple[Step, S]:
        """Step the wrapped environment with actions mapped from ``[-1, 1]``."""
        low = jnp.asarray(self.low)
        high = jnp.asarray(self.high)
        return self.env.step(key, low + 0.5 * (act + 1.0) * (high - low), state)

    def obs(self, state: S) -> chex.Numeric:
        """Read the wrapped environment's observation."""
        return self.env.obs(state)


@dataclass
class TanhEnv[S, Step]:
    """Step the wrapped environment with ``tanh``-squashed actions.

    Policies with unbounded actions, such as flow policies, then drive an
    environment with actions in ``(-1, 1)``. Transitions keep the unbounded
    action, which ``Mc`` records before the wrapper squashes it. The wrapper
    owns no state; the wrapped environment's state passes through unchanged.

    Required protocols::

        env.init(key) -> env_state
        env.reset(key, env_state) -> (observation, env_state)
        env.step(key, action, env_state) -> (transition, env_state)
        env.obs(env_state) -> observation

    Attributes:
        env: Wrapped environment.

    Public methods:
        init: Initialize the wrapped environment.
        reset: Reset the wrapped environment.
        step: Step the wrapped environment with squashed actions.
        obs: Read the wrapped environment's observation.
    """

    env: Env[S, Step]

    def init(self, key: jax.Array) -> S:
        """Initialize the wrapped environment."""
        return self.env.init(key)

    def reset(self, key: jax.Array, state: S) -> tuple[chex.Numeric, S]:
        """Reset the wrapped environment."""
        return self.env.reset(key, state)

    def step(self, key: jax.Array, act: jax.Array, state: S) -> tuple[Step, S]:
        """Step the wrapped environment with ``tanh(act)``."""
        return self.env.step(key, jnp.tanh(act), state)

    def obs(self, state: S) -> chex.Numeric:
        """Read the wrapped environment's observation."""
        return self.env.obs(state)
