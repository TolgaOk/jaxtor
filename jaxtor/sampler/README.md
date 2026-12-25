# Sampling

Samplers turn an environment, and optionally an agent, into transitions.

| Component | Role |
| --- | --- |
| `Mc` | Steps one environment as a Markov chain; owns resets and time limits. |
| `VecMc` | Runs one `Mc` over many environments. |
| `Imc` | Lets an agent choose each action: the induced Markov chain. |
| `Roll` | Stacks samples into fixed-length sequences. |
| `EpisodeStats` | Collects statistics of finished episodes. |
| `Sweep` | Samples every state-action pair of a tabular MDP. |
| `ExpSweep` | Propagates tabular values or occupancies exactly. |

## Quickstart

```python
from jaxtor.sampler import Imc, Mc, Roll

mc = Mc(env=env, max_eps_len=1_000)
imc = Imc(agent=agent, mc=mc)
roll = Roll(imc=imc, seq_len=2_048)

sequence, state = jax.jit(roll.sample)(state)
```

> [!NOTE]
> - Each transition holds `obs`, `act`, `rew`, `term`, `trun`, and `nobs`.
> - With `VecMc`, set `seq_axis=1` on `Roll` for `[batch, time, ...]` arrays.
> - `EpisodeStats` keeps unfinished episodes across rollouts; `drain` returns and clears the finished ones.
