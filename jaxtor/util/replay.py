"""Fixed-capacity replay storage with uniform sampling.

``Replay`` keeps aligned pytree items in a ring and samples them uniformly::

    replay = Replay(capacity=1_000_000, batch_size=256, sample_ndim=2)
    state = replay.init(seq)
    state = replay.add(seq, state)
    batch = replay.sample(key, state)
"""

from __future__ import annotations

import math
from typing import Any

import chex
import jax
import jax.numpy as jnp
import jax.random as jrd
from chex import dataclass


@dataclass
class Replay:
    """Store aligned pytree items in a ring and sample them uniformly.

    ``add`` treats the leading ``sample_ndim`` axes of its input as items. Item
    ``k``, counted in row-major order over those axes, is written to slot
    ``(pos + k) % capacity``. Slots ``[0, size)`` therefore hold the stored
    items. Once the ring is full, each add overwrites the oldest items first,
    like a first-in, first-out queue.

    Attributes:
        capacity: Maximum number of stored items.
        batch_size: Number of items drawn by ``sample``.
        sample_ndim: Number of leading axes that index items in ``add`` input.

    Public dataclasses:
        State: Ring storage, next write slot, and number of stored items.

    Public methods:
        init: Allocate zero storage for items laid out like ``add`` input.
        add: Write items to the ring.
        sample: Draw stored items uniformly with replacement.
    """

    capacity: int
    batch_size: int
    sample_ndim: int = 1

    @dataclass
    class State[Data]:
        """Ring storage threaded through ``Replay``.

        Attributes:
            data: Item pytree whose leaves have a leading ``capacity`` axis.
            pos: Slot of the next write.
            size: Number of stored items.
        """

        data: Data
        pos: jax.Array
        size: jax.Array

    def __post_init__(self) -> None:
        """Validate the static storage configuration."""
        if self.capacity < 1:
            raise ValueError("capacity must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.sample_ndim < 1:
            raise ValueError("sample_ndim must be positive")

    def init[Data](self, items: Data) -> Replay.State[Data]:
        """Allocate zero storage for items laid out like ``add`` input.

        Leaves may be arrays or :class:`jax.ShapeDtypeStruct`, such as the
        sequence returned by ``jax.eval_shape(roll.sample, state)``.
        """
        self._sample_shape(items)
        return self.State(
            data=jax.tree.map(
                lambda x: jnp.zeros(
                    (self.capacity, *x.shape[self.sample_ndim :]),
                    x.dtype,
                ),
                items,
            ),
            pos=jnp.array(0, dtype=jnp.int32),
            size=jnp.array(0, dtype=jnp.int32),
        )

    def add[Data](self, items: Data, state: Replay.State[Data]) -> Replay.State[Data]:
        """Write items to the ring, overwriting the oldest items when full."""
        sample_shape = self._sample_shape(items)
        count = math.prod(sample_shape)
        if count > self.capacity:
            raise ValueError("one add has more items than capacity")
        chex.assert_trees_all_equal_dtypes(items, state.data)
        jax.tree.map(
            lambda x, buf: chex.assert_shape(x, (*sample_shape, *buf.shape[1:])),
            items,
            state.data,
        )
        index = (state.pos + jnp.arange(count)) % self.capacity
        return self.State(
            data=jax.tree.map(
                lambda buf, x: buf.at[index].set(x.reshape(count, *buf.shape[1:])),
                state.data,
                items,
            ),
            pos=(state.pos + count) % self.capacity,
            size=jnp.minimum(state.size + count, self.capacity),
        )

    def sample[Data](self, key: jax.Array, state: Replay.State[Data]) -> Data:
        """Draw ``batch_size`` stored items uniformly with replacement.

        Returns leaves shaped ``(batch_size, ...)``. Requires at least one
        stored item.
        """
        index = jrd.randint(key, (self.batch_size,), 0, jnp.maximum(state.size, 1))
        return jax.tree.map(lambda buf: buf[index], state.data)

    def _sample_shape(self, items: Any) -> tuple[int, ...]:
        """Validate and return the leading sample axes shared by all leaves."""
        leaves = jax.tree.leaves(items)
        if not leaves:
            raise ValueError("items must contain at least one array")
        if any(leaf.ndim < self.sample_ndim for leaf in leaves):
            raise ValueError("items have fewer axes than sample_ndim")
        sample_shape = leaves[0].shape[: self.sample_ndim]
        if any(leaf.shape[: self.sample_ndim] != sample_shape for leaf in leaves):
            raise ValueError("items must share their leading sample axes")
        return sample_shape
