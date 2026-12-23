"""Prioritized sampling over replay storage.

``Prioritized`` keeps one sampling priority per replay slot::

    lap = Prioritized(replay=Replay(capacity=1_000_000, batch_size=256))
    state = lap.init(items)
    state = lap.add(items, state)
    out = lap.sample(key, state)
    state = lap.update(out.index, priority, state)
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Protocol

import chex
import jax
import jax.numpy as jnp
import jax.random as jrd
from chex import dataclass


class Storage(Protocol):
    """Ring storage capability required by ``Prioritized``."""

    capacity: int
    batch_size: int
    sample_ndim: int

    def init(self, items: Any) -> Any: ...
    def add(self, items: Any, state: Any) -> Any: ...


@dataclass
class Prioritized:
    """Sample stored items in proportion to per-slot priorities.

    Priorities are sampling weights. Exponents and floors, such as
    ``max(|td|, 1) ** alpha`` in loss-adjusted prioritization, are applied
    before :meth:`update`. New items receive the largest priority set so far,
    which starts at one. Sampling is independent, with replacement, and never
    draws empty slots.

    Required protocols::

        replay.init(items) -> replay_state
        replay.add(items, replay_state) -> replay_state
        replay: capacity, batch_size, sample_ndim
        replay_state: data, pos, size
        item k of an add lands in slot (pos + k) % capacity

    Attributes:
        replay: Ring storage that owns the items.

    Public dataclasses:
        State: Replay state, per-slot priorities, and the largest priority.
        Out: Sampled items and their slots.

    Public methods:
        init: Allocate storage and zero priorities.
        add: Store items with the largest priority set so far.
        sample: Draw stored items in proportion to their priorities.
        update: Replace the priorities of sampled slots.
    """

    replay: Storage

    @dataclass
    class State[R]:
        """Replay state with per-slot priorities.

        Attributes:
            replay: Wrapped storage state.
            prio: Priority of each slot; zero for empty slots.
            max_prio: Priority given to newly added items.
        """

        replay: R
        prio: jax.Array
        max_prio: jax.Array

    @dataclass
    class Out[Data]:
        """Prioritized sample.

        Attributes:
            data: Sampled items with a leading batch axis.
            index: Slot of each sampled item.
        """

        data: Data
        index: jax.Array

    def init(self, items: Any) -> Prioritized.State:
        """Allocate storage for items laid out like ``add`` input."""
        return self.State(
            replay=self.replay.init(items),
            prio=jnp.zeros((self.replay.capacity,), jnp.float32),
            max_prio=jnp.ones((), jnp.float32),
        )

    def add(self, items: Any, state: Prioritized.State) -> Prioritized.State:
        """Store items and give their slots the largest priority set so far."""
        replay = self.replay.add(items, state.replay)
        lead = jax.tree.leaves(items)[0].shape[: self.replay.sample_ndim]
        index = (state.replay.pos + jnp.arange(math.prod(lead))) % self.replay.capacity
        return replace(
            state,
            replay=replay,
            prio=state.prio.at[index].set(state.max_prio),
        )

    def sample(self, key: jax.Array, state: Prioritized.State) -> Prioritized.Out:
        """Draw ``batch_size`` items in proportion to their priorities.

        Returns leaves shaped ``(batch_size, ...)`` and their slots. Requires
        at least one stored item with a positive priority.
        """
        total = jnp.cumsum(state.prio)
        mass = jrd.uniform(key, (self.replay.batch_size,)) * total[-1]
        index = jnp.minimum(
            jnp.searchsorted(total, mass, side="right"),
            state.replay.size - 1,
        )
        return self.Out(
            data=jax.tree.map(lambda buf: buf[index], state.replay.data),
            index=index,
        )

    def update(
        self,
        index: jax.Array,
        prio: jax.Array,
        state: Prioritized.State,
    ) -> Prioritized.State:
        """Replace slot priorities and raise the priority of new items."""
        chex.assert_equal_shape([index, prio])
        return replace(
            state,
            prio=state.prio.at[index].set(prio),
            max_prio=jnp.maximum(state.max_prio, jnp.max(prio)),
        )
