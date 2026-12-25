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

`jaxtor` handles reinforcement learning (RL) boilerplate so you can focus on the experiment itself.
Pair it with a neural network library such as [`equinox`](https://github.com/patrick-kidger/equinox) and an RL library such as [`rlax`](https://github.com/deepmind/rlax) to build your own experiments.

## Installation

Choose the installation option that matches your needs:

```bash
# Core library
uv add jaxtor

# Core library with all environment adapters
uv add "jaxtor[env]"

# Core library with the dependencies used by the examples
uv add "jaxtor[example]"
```

## Usage

Components add one behavior at a time.
For example, `Mc` manages Markov-chain transition sampling, `VecMc` vectorizes it across independent environments, `Imc` forms an induced Markov chain with an action-selecting agent, and `Roll` collects a fixed-length transition sequence.
Together, their configuration forms a visible dependency tree.

```python
roll = Roll(                                # rollout sampler
    imc=Imc(                                # induced MC
        agent=agent,
        mc=VecMc(                           # vectorized MC
            mc=Mc(                          # Markov chain
                max_eps_len=1_000,
                env=env,
            ),
        ),
    ),
    seq_len=2_048,
    seq_axis=1,                             # [batch, time, ...]
)

sequence, state = jax.jit(roll.sample)(state)
```

`jaxtor` uses **dependency injection** through local `Protocol`s.
Most components are independent and do not import other `jaxtor` modules.
Each declares the minimal interface it expects from its dependencies.
For example, `Imc` only expects its agent to provide an `act` method (see [`imc.py`](https://github.com/TolgaOk/jaxtor/blob/main/jaxtor/sampler/imc.py)).
This design removes the need for bulky or heavy-duty classes and keeps components independent, specialized, and lightweight.

When a sampler needs a new feature, such as retaining the `logp` produced by the agent for `act`, that feature is added as another component instead of extending an existing one.
This allows `jaxtor` to scale horizontally.

## Examples

Single-script implementations of common RL algorithms.

- [`examples/q_learning.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/q_learning.py): tabular Q-learning on Garnet MDP (`jaxdp`)
- [`examples/reinforce.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/reinforce.py): REINFORCE on CartPole-v1 (`gymnax`)
- [`examples/naf.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/naf.py): [NAF](https://arxiv.org/abs/1603.00748) on continuous-control environments (`gymnasium` or `envpool`)
- [`examples/ppo.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/ppo.py): [PPO](https://arxiv.org/abs/1707.06347) on CartPole-v1 (`gymnax`)
- [`examples/pqn.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/pqn.py): [PQN](https://arxiv.org/abs/2407.04811) on CartPole-v1 (`gymnax`)
- [`examples/sac.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/sac.py): [SAC](https://arxiv.org/abs/1812.05905) on HalfCheetah-v4 (`gymnasium`)
- [`examples/td7.py`](https://github.com/TolgaOk/jaxtor/blob/main/examples/td7.py): [TD7](https://arxiv.org/abs/2306.02451) on HalfCheetah-v4 (`gymnasium`)

PPO keeps construction, its compiled update, and the run loop inside
`train(Config(...))`. Importing the example does not create an environment.
The update exposes fixed targets, the clipped loss, minibatch epochs, and the
commit of learned parameters and observation statistics. Reward normalization,
entropy regularization, and deterministic evaluation remain part of the recipe.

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
