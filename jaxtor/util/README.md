# Utilities

Normalizers, minibatches, and replay buffers, each with explicit state.

| Component | Role |
| --- | --- |
| `RunningStats` | Tracks running mean and variance. |
| `ObsNorm` | Normalizes observations with running statistics. |
| `RewardNorm` | Scales rewards by the spread of discounted returns. |
| `Minibatches` | Shuffles aligned pytrees into equal-sized minibatches. |
| `Replay` | Stores pytrees in a fixed-size ring and samples them uniformly. |
| `Prioritized` | Wraps `Replay` to sample in proportion to priorities. |

## Quickstart

```python
from jaxtor.util import Prioritized, Replay

replay = Prioritized(Replay(capacity=1_000_000, batch_size=256))
state = replay.init(transitions)                    # storage shaped like `add` input
state = replay.add(transitions, state)

out = replay.sample(key, state)                     # out.data, out.index
state = replay.update(out.index, priorities, state)
```

> [!NOTE]
> - `ObsNorm.apply` only reads its statistics and `update` changes them, so applying a model never shifts its normalization.
> - `RewardNorm` keeps one discounted return per environment and resets it at episode ends.
