# Evaluation

Evaluators report metrics and return their state, like every other component.

| Component | Role |
| --- | --- |
| `McEval` | Runs an agent for a fixed number of steps and summarizes the finished episodes. |
| `TabularEval` | Tracks how a tabular Q-table converges. |
| `optimal_q` | Computes optimal Q-values by policy iteration, as a reference. |

## Quickstart

```python
from jaxtor.eval import McEval

evaluator = McEval(imc=imc, n_step=1_000)
metrics, state = jax.jit(evaluator.evaluate)(state)
```

> [!NOTE]
> - Start each `McEval` call at an episode boundary; unfinished episodes are not carried over.
> - `TabularEval` and `optimal_q` need `jaxtor[env]`.
