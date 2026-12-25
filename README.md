<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/TolgaOk/jaxtor/main/doc/jaxtor-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/TolgaOk/jaxtor/main/doc/jaxtor-light.svg">
  <img alt="jaxtor" src="https://raw.githubusercontent.com/TolgaOk/jaxtor/main/doc/jaxtor-light.svg" width="640">
</picture>

<br>

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://www.python.org)
[![JAX 0.12+](https://img.shields.io/badge/JAX-0.12%2B-green)](https://github.com/jax-ml/jax)
[![PyPI](https://img.shields.io/pypi/v/jaxtor)](https://pypi.org/project/jaxtor/)

Composable components for building reinforcement learning algorithms and experiments in <img src="https://raw.githubusercontent.com/jax-ml/jax/main/images/jax_logo_250px.png" height="16" alt="JAX" style="vertical-align: middle">.

![Gridworld, parallel environment rollouts, replay buffer, continuous control, and evaluation returns](https://raw.githubusercontent.com/TolgaOk/jaxtor/main/doc/banner.svg)

`jaxtor` handles the reinforcement learning (RL) boilerplate, including environment adapters, samplers, evaluators, replay buffers, common utilities, policy and value heads, and agents.
Pair it with a network library such as [`equinox`](https://github.com/patrick-kidger/equinox) and an RL library such as [`rlax`](https://github.com/deepmind/rlax).

## Quickstart

Each component adds one behavior to the one it wraps:

```python
from jaxtor.env import gymnasium
from jaxtor.sampler import Imc, Mc, Roll, VecMc

env = gymnasium.make("HalfCheetah-v4")         # a regular Gymnasium environment
mc = VecMc(mc=Mc(env=env, max_eps_len=1_000))  # environments: P(s' | s, a)
imc = Imc(agent=agent, mc=mc)                  # induced by π: P(s' | s)
roll = Roll(imc=imc, seq_len=2_048)            # rollouts: (s, a, r)_i

sequence, state = jax.jit(roll.sample)(state)  # jit-compiled (even Gymnasium)
sequence.obs                                   # [T, B, D]: time, batch, observation
```

In `jaxtor`, each component declares only what it needs from its sub-components (dependencies), by defining a local `Protocol`; and they **do not** inherit!
See the [component list](https://github.com/TolgaOk/jaxtor/blob/main/jaxtor/README.md).

## Recipes

Single-script RL algorithms built from `jaxtor` components.

- [`recipes/q_learning.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/q_learning.py): tabular Q-learning on a Garnet MDP (`jaxdp`)
- [`recipes/reinforce.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/reinforce.py): REINFORCE on CartPole-v1 (`gymnax`)
- [`recipes/naf.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/naf.py): [NAF](https://arxiv.org/abs/1603.00748) on continuous control (`gymnasium` or `envpool`)
- [`recipes/ppo.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/ppo.py): [PPO](https://arxiv.org/abs/1707.06347) on CartPole-v1 (`gymnax`)
- [`recipes/pqn.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/pqn.py): [PQN](https://arxiv.org/abs/2407.04811) on CartPole-v1 (`gymnax`)
- [`recipes/sac.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/sac.py): [SAC](https://arxiv.org/abs/1812.05905) on HalfCheetah-v4 (`gymnasium`)
- [`recipes/td7.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/td7.py): [TD7](https://arxiv.org/abs/2306.02451) on HalfCheetah-v4 (`gymnasium`)
- [`recipes/iql.py`](https://github.com/TolgaOk/jaxtor/blob/main/recipes/iql.py): [IQL](https://arxiv.org/abs/2110.06169) on D4RL halfcheetah-medium-v2 (`mjnax`)

## Installation

```bash
uv add jaxtor                # core
uv add "jaxtor[env]"         # + environment adapters
uv add "jaxtor[recipes]"     # + the recipes' dependencies
```

## Citation

If you use `jaxtor` in your research, please cite:

```bibtex
@software{tolgaok_jaxtor_2026,
  author  = {Tolga Ok},
  title   = {{Jaxtor}: A composable component library for reinforcement learning experiments},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/TolgaOk/jaxtor},
}
```
