"""Tests for fixed-capacity replay storage."""

import collections

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chex import dataclass

from jaxtor.sampler import Roll
from jaxtor.util import Replay


def items(start: int, shape: tuple[int, ...]) -> dict[str, jax.Array]:
    """Return aligned items whose ids count up from ``start``."""
    ids = jnp.arange(start, start + int(np.prod(shape)), dtype=jnp.int32)
    ids = ids.reshape(shape)
    return {"id": ids, "x": jnp.stack([ids, -ids], axis=-1).astype(jnp.float32)}


@dataclass
class Counter:
    """Emit one increasing id per lane."""

    def sample(self, state: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the current ids and advance them."""
        return state, state + 1


def test_add_writes_items_in_ring_order():
    """Item k of an add lands in slot (pos + k) % capacity, as in a queue."""
    replay = Replay(capacity=7, batch_size=4, sample_ndim=2)
    state = replay.init(items(0, (2, 3)))
    ring = np.zeros(7, dtype=np.int32)
    queue = collections.deque(maxlen=7)

    for step in range(4):
        start = 6 * step
        ring[(start + np.arange(6)) % 7] = np.arange(start, start + 6)
        queue.extend(range(start, start + 6))
        state = jax.jit(replay.add)(items(start, (2, 3)), state)

        stored = np.asarray(state.data["id"][: int(state.size)])
        assert sorted(stored.tolist()) == sorted(queue)
        assert np.array_equal(state.data["id"], ring)
        assert np.array_equal(state.data["x"][:, 0], ring)
        assert int(state.pos) == (start + 6) % 7
        assert int(state.size) == min(start + 6, 7)


def test_init_allocates_storage_from_shape_structs():
    """Storage drops the sample axes, keeps dtypes, and starts empty."""
    replay = Replay(capacity=5, batch_size=2, sample_ndim=2)

    state = replay.init(jax.eval_shape(lambda: items(0, (2, 3))))

    chex.assert_shape(state.data["id"], (5,))
    chex.assert_shape(state.data["x"], (5, 2))
    assert state.data["id"].dtype == jnp.int32
    assert int(state.pos) == 0
    assert int(state.size) == 0


def test_sample_draws_only_stored_items():
    """Samples come from slots [0, size) and keep leaves aligned."""
    replay = Replay(capacity=10, batch_size=512)
    state = replay.add(items(0, (3,)), replay.init(items(0, (3,))))

    batch = jax.jit(replay.sample)(jax.random.key(0), state)

    chex.assert_shape(batch["x"], (512, 2))
    assert set(np.unique(batch["id"]).tolist()) == {0, 1, 2}
    assert np.array_equal(batch["x"][:, 0], batch["id"])


def test_vmapped_sample_draws_one_batch_per_key():
    """Mapping sample over keys draws independent batches from one state."""
    replay = Replay(capacity=8, batch_size=4)
    state = replay.add(items(0, (8,)), replay.init(items(0, (8,))))
    keys = jax.random.split(jax.random.key(0), 3)

    batches = jax.vmap(replay.sample, in_axes=(0, None))(keys, state)

    chex.assert_shape(batches["x"], (3, 4, 2))
    assert not np.array_equal(batches["id"][0], batches["id"][1])


@pytest.mark.statistical
def test_sample_is_uniform_over_stored_items():
    """Every stored item is drawn with probability 1 / size."""
    replay = Replay(capacity=6, batch_size=20_000)
    state = replay.add(items(0, (4,)), replay.init(items(0, (4,))))

    batch = replay.sample(jax.random.key(1), state)

    freq = np.bincount(np.asarray(batch["id"]), minlength=6) / 20_000
    np.testing.assert_allclose(freq, [0.25, 0.25, 0.25, 0.25, 0.0, 0.0], atol=0.015)


def test_stores_roll_sequences_through_their_abstract_shape():
    """A Roll sequence initializes storage through eval_shape and is added as is."""
    roll = Roll(imc=Counter(), seq_len=4, seq_axis=1)
    roll_state = 100 * jnp.arange(3, dtype=jnp.int32)
    replay = Replay(capacity=16, batch_size=8, sample_ndim=2)
    replay_state = replay.init(jax.eval_shape(roll.sample, roll_state)[0])

    seq, roll_state = roll.sample(roll_state)
    replay_state = replay.add(seq, replay_state)

    chex.assert_shape(seq, (3, 4))
    assert np.array_equal(replay_state.data[:12], np.asarray(seq).reshape(-1))
    batch = replay.sample(jax.random.key(0), replay_state)
    assert set(np.asarray(batch).tolist()) <= set(np.asarray(seq).ravel().tolist())


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"capacity": 0, "batch_size": 1}, "capacity must be positive"),
        ({"capacity": 1, "batch_size": 0}, "batch_size must be positive"),
        ({"capacity": 1, "batch_size": 1, "sample_ndim": 0}, "sample_ndim must be"),
    ],
)
def test_rejects_nonpositive_configuration(config: dict, message: str):
    """Capacity, batch size, and sample axes must be positive."""
    with pytest.raises(ValueError, match=message):
        Replay(**config)


def test_rejects_adds_larger_than_capacity():
    """One add cannot write the same slot twice."""
    replay = Replay(capacity=4, batch_size=1)
    state = replay.init(items(0, (5,)))

    with pytest.raises(ValueError, match="more items than capacity"):
        replay.add(items(0, (5,)), state)


def test_rejects_misaligned_sample_axes():
    """Every leaf must share the leading sample axes."""
    replay = Replay(capacity=4, batch_size=1)

    with pytest.raises(ValueError, match="share their leading sample axes"):
        replay.init({"x": jnp.ones((2,)), "y": jnp.ones((3,))})


def test_rejects_items_with_too_few_axes():
    """Every leaf needs the configured sample axes."""
    replay = Replay(capacity=4, batch_size=1, sample_ndim=2)

    with pytest.raises(ValueError, match="fewer axes than sample_ndim"):
        replay.init({"x": jnp.ones((3,))})


@pytest.mark.parametrize(
    "added",
    [jnp.ones((2, 4)), jnp.ones((2, 3), dtype=jnp.int32)],
)
def test_rejects_items_unlike_storage(added: jax.Array):
    """Added items must match the stored item shapes and dtypes."""
    replay = Replay(capacity=4, batch_size=1)
    state = replay.init({"x": jnp.ones((2, 3))})

    with pytest.raises(AssertionError):
        replay.add({"x": added}, state)
