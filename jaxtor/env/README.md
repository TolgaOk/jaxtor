# Environment adapters

Every adapter exposes the same `Env` protocol and can be passed to sampling components such as `Mc`.

## Components

| Module | Component and options | Backend |
| --- | --- | --- |
| `gymnasium` | `GymEnv`; registered environments through `make`, optional `async_envs=True` | Host CPU through `io_callback` |
| `envpool` | `GymEnv`; any environment supported by the installed EnvPool version | Vectorized host CPU |
| `gymnax` | `GymnaxEnv`; any environment supported by the installed Gymnax version | Pure JAX |
| `tabular` | `TabularEnv`; `mid-garnet`, `graph`, `cliffworld`, `cliff-walking`, `four-rooms`, `frozen-lake` | Exact tabular JAX MDPs |
| `wrapper` | `Scale`, `TanhEnv`; map actions from `[-1, 1]` to bounds, or squash them with `tanh` | Any wrapped environment |

## Quickstart

```python
from jaxtor.env import gymnax
from jaxtor.sampler import Mc

env = gymnax.make("CartPole-v1")
mc = Mc(env=env, max_eps_len=500)
```

## Details

### Common interface

`init` creates backend state, `reset` begins an episode, `step` returns the next observation, reward, termination, and truncation, and `obs` reads the current observation.
Episode resets and time limits are owned by `Mc`.

### Gymnasium and EnvPool

`gymnasium.make` creates a configured `GymEnv`.
Executing `init` creates its process-local runtime.
Mapping `init` with `jax.vmap` creates one runtime whose capacity matches the complete key batch.
Call `env.close(state)` when the runtime is no longer needed and outside JAX transformations.

Gymnasium and EnvPool execute on the host.
JIT allows them to compose with JAX code, but it does not provide device acceleration or gradients through their environment steps.
EnvPool always creates a vector runtime, and its native autoreset behavior is adapted so `Mc` retains episode ownership.

### Pure-JAX environments

Gymnax environments support `jit`, `vmap`, and gradients directly.

### MuJoCo

[mjnax](https://github.com/TolgaOk/mjnax) environments implement the `Env` protocol themselves, so they need no adapter:

```python
import mjnax.env
from jaxtor.sampler import Mc

env = mjnax.env.make("gymnasium/HalfCheetah-v5")
mc = Mc(env=env, max_eps_len=1000)
```

Keep mjnax's default `autoreset="off"` so that `Mc` owns episode resets and time limits.

### Bounded actions

`TanhEnv` squashes actions with `tanh` before stepping the wrapped environment; wrap `Scale` for bounds other than `(-1, 1)`:

```python
from jaxtor.env.wrapper import Scale, TanhEnv

env = TanhEnv(env=mjnax.env.make("playground/CheetahRun"))
env = TanhEnv(env=Scale(env=inner, low=low, high=high))
```

`Mc` records the action it passes to `step`, so transitions keep the unbounded action that the policy produced.

### Tabular environments

`tabular.make(name)` creates one of the named environments in the component table.
Custom configurations are available through `tabular.garnet.make(config)`, `tabular.graph.make(config)`, and `tabular.gridworld.make(config)`.

Gridworld boards use `#` for walls, `P` for starts, `@` for terminal goals, `X` for penalties, `+` for rewards, `=` for absorbing cells, and spaces for passable cells.
