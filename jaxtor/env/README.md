# Environments

Every adapter exposes the same `Env` protocol, so any of them plugs into `Mc`.

| Module | Component |
| --- | --- |
| `gymnasium` | `GymEnv` for registered Gymnasium environments |
| `envpool` | `GymEnv` for EnvPool environments |
| `gymnax` | `GymnaxEnv` for Gymnax environments |
| `tabular` | `TabularEnv`: `mid-garnet`, `graph`, `cliffworld`, `cliff-walking`, `four-rooms`, `frozen-lake` |
| `wrapper` | `Scale` |

> [!TIP]
> MuJoCo environments from [mjnax](https://github.com/TolgaOk/mjnax) implement `Env` themselves, so they need no adapter.
> Keep mjnax's default `autoreset="off"` so that `Mc` owns resets and time limits.

## Quickstart

```python
from jaxtor.env import gymnax
from jaxtor.sampler import Mc

env = gymnax.make("CartPole-v1")
mc = Mc(env=env, max_eps_len=500)
```

> [!NOTE]
> - `Mc` owns resets and time limits for every environment.
> - Host environments (Gymnasium, EnvPool) get one runtime sized by `jax.vmap(env.init)`; close it with `env.close(state)` outside `jit`.
> - Tabular `init` builds the MDP with jaxdp, which checks values: run it eagerly or wrap its `jit` or `vmap` in `chex.chexify`.
