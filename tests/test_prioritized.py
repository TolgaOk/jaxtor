"""Tests for prioritized sampling over replay storage."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxtor.util import Prioritized, Replay


def items(start: int, shape: tuple[int, ...]) -> dict[str, jax.Array]:
    """Return aligned items whose ids count up from ``start``."""
    ids = jnp.arange(start, start + int(np.prod(shape)), dtype=jnp.int32)
    ids = ids.reshape(shape)
    return {"id": ids, "x": jnp.stack([ids, -ids], axis=-1).astype(jnp.float32)}


def test_new_items_take_the_largest_priority_set_so_far():
    """Priorities follow the replay slots; new items get the largest priority."""
    replay = Replay(capacity=5, batch_size=2, sample_ndim=2)
    lap = Prioritized(replay=replay)
    state = lap.init(items(0, (1, 2)))
    plain = replay.init(items(0, (1, 2)))

    state = jax.jit(lap.add)(items(0, (1, 2)), state)
    np.testing.assert_array_equal(state.prio, [1, 1, 0, 0, 0])
    state = jax.jit(lap.update)(jnp.array([0, 1]), jnp.array([0.5, 4.0]), state)
    state = lap.add(items(2, (1, 2)), state)
    state = lap.update(jnp.array([3]), jnp.array([0.25]), state)
    state = lap.add(items(4, (1, 2)), state)
    for start in (0, 2, 4):
        plain = replay.add(items(start, (1, 2)), plain)

    chex.assert_trees_all_equal(state.replay, plain)
    np.testing.assert_array_equal(state.replay.data["id"], [5, 1, 2, 3, 4])
    np.testing.assert_array_equal(state.prio, [4, 4, 4, 0.25, 4])
    assert float(state.max_prio) == 4.0


def test_sample_returns_aligned_items_and_their_slots():
    """Samples come from stored slots, and each item matches its slot."""
    lap = Prioritized(replay=Replay(capacity=10, batch_size=512))
    state = lap.add(items(0, (3,)), lap.init(items(0, (3,))))

    out = jax.jit(lap.sample)(jax.random.key(0), state)

    chex.assert_shape(out.data["x"], (512, 2))
    chex.assert_shape(out.index, (512,))
    assert set(np.unique(out.index).tolist()) == {0, 1, 2}
    np.testing.assert_array_equal(out.data["id"], out.index)


@pytest.mark.statistical
def test_samples_follow_priorities():
    """Each stored item is drawn with probability priority / total."""
    lap = Prioritized(replay=Replay(capacity=6, batch_size=20_000))
    state = lap.add(items(0, (4,)), lap.init(items(0, (4,))))
    state = lap.update(jnp.arange(4), jnp.array([1.0, 2.0, 0.0, 5.0]), state)

    out = lap.sample(jax.random.key(1), state)

    freq = np.bincount(np.asarray(out.index), minlength=6) / 20_000
    np.testing.assert_allclose(freq, [0.125, 0.25, 0.0, 0.625, 0.0, 0.0], atol=0.015)
    assert freq[2] == 0 and freq[4:].sum() == 0


def test_update_requires_one_priority_per_slot():
    """Indices and priorities must align."""
    lap = Prioritized(replay=Replay(capacity=4, batch_size=1))
    state = lap.add(items(0, (2,)), lap.init(items(0, (2,))))

    with pytest.raises(AssertionError):
        lap.update(jnp.array([0, 1]), jnp.array([1.0]), state)
