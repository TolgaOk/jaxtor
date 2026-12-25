"""REINFORCE for discrete-action Gymnax environments with explicit Jaxtor components.

REINFORCE follows the gradient of each action's log-probability weighted by its
discounted return, with an entropy bonus. Fixed-length sequences may contain
several episodes; episode boundaries stop return propagation, and an unfinished
trailing fragment uses a zero bootstrap. Evaluation acts with the policy's mode.

Components::

    Composition
    │
    ├── agent: Actor
    │   ├── body: Module(Linear → tanh)
    │   └── policy: SoftmaxPolicy
    │       └── logits: Module(Linear)
    ├── mc: VecMc
    │   └── Mc
    │       └── GymnaxEnv
    ├── roll: Roll
    │   └── Imc
    │       ├── agent
    │       └── mc
    ├── episode_stats: EpisodeStats
    └── evaluator: McEval
        └── Imc
            ├── deterministic agent
            └── mc

Flow::

    Main loop ↻
    ├→ collect a sequence from every environment
    ├→ discounted returns
    ├→ policy loss → gradients → update
    └→ periodically
        ├→ report training metrics
        └→ evaluate deterministic agent

Paper::

    Simple Statistical Gradient-Following Algorithms for Connectionist
    Reinforcement Learning (Williams, 1992)
    https://doi.org/10.1007/BF00992696
"""

from __future__ import annotations

from dataclasses import dataclass as static_dataclass
from dataclasses import replace
from typing import Any, Literal

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrd
import optax
import rlax
import tyro
from chex import dataclass

from jaxtor.agent import Actor, Module, SoftmaxPolicy, combine, partition
from jaxtor.env import gymnax
from jaxtor.eval import McEval
from jaxtor.sampler import EpisodeStats, Imc, Mc, Roll, VecMc


@static_dataclass(frozen=True)
class Config:
    """Command-line REINFORCE configuration."""

    env_id: Literal["CartPole-v1", "Acrobot-v1"] = "CartPole-v1"  # Gymnax task.
    n_iters: int = 200  # Training iterations.
    n_envs: int = 16  # Parallel training environments.
    n_eval_envs: int = 8  # Parallel evaluation environments.
    seq_len: int = 200  # Steps per environment in each iteration.
    hidden_size: int = 64  # Width of the body.
    lr: float = 1e-3  # Adam learning rate.
    gamma: float = 0.99  # Discount factor.
    ent_coef: float = 0.01  # Entropy-bonus weight.
    max_grad_norm: float = 0.5  # Global gradient-norm clip.
    max_eps_len: int = 500  # Episode time limit.
    eval_freq: int = 20  # Iterations between evaluations.
    seed: int = 0  # Random seed.


@dataclass
class Metrics:
    """Metrics from one policy update."""

    loss: chex.Numeric  # Total loss.
    pi_loss: chex.Numeric  # Policy-gradient loss.
    entropy: chex.Numeric  # Mean policy entropy.


@dataclass
class State:
    """REINFORCE training state."""

    sample: Imc.State  # Environments and the agent.
    eval: Imc.State  # Evaluation environments and agent.
    opt: optax.OptState  # Optimizer state.
    episodes: EpisodeStats.State  # Training-episode statistics.


def train(cfg: Config) -> State:
    """Construct a REINFORCE recipe, train it, and return its final state."""
    agent_key, env_key, mc_key, eval_env_key, eval_mc_key = jrd.split(
        jrd.key(cfg.seed), 5
    )
    act_key, body_key, pi_key = jrd.split(agent_key, 3)

    env = gymnax.make(cfg.env_id)
    obs_shape = tuple(env.env.observation_space(env.params).shape)
    nact = int(env.env.action_space(env.params).n)

    body_net, body_net_state = Module.split(
        eqx.nn.Sequential(
            [
                eqx.nn.Linear(obs_shape[0], cfg.hidden_size, key=body_key),
                eqx.nn.Lambda(jnp.tanh),
            ]
        )
    )
    pi_net, pi_net_state = Module.split(
        eqx.nn.Linear(cfg.hidden_size, nact, key=pi_key)
    )
    pi = SoftmaxPolicy(logits=pi_net, nact=nact)
    agent = Actor(body=body_net, policy=pi)
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.max_eps_len))
    imc = Imc(agent=agent, mc=mc)
    roll = Roll(imc=imc, seq_len=cfg.seq_len, seq_axis=1)
    episode_stats = EpisodeStats(seq_axis=1)
    optim: Any = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(cfg.lr),
    )
    eval_imc = Imc(agent=replace(agent, deterministic=True), mc=mc)
    evaluator = McEval(imc=eval_imc, n_step=cfg.max_eps_len)
    evaluate = jax.jit(evaluator.evaluate)

    @jax.jit
    def update(state: State) -> tuple[Metrics, State]:
        """Collect one sequence and apply one REINFORCE update."""
        seq, sample = roll.sample(state.sample)
        ret = jax.vmap(rlax.discounted_returns, in_axes=(0, 0, None))(
            seq.rew,
            cfg.gamma * (~(seq.term | seq.trun)).astype(seq.rew.dtype),
            jnp.zeros((), dtype=seq.rew.dtype),
        )
        parts = partition(sample.agent)

        def loss(params) -> tuple[chex.Numeric, Metrics]:
            policy, _ = agent.pi(seq.obs, combine(params, parts.frozen))
            evaluation = policy.evaluate(seq.act)
            pi_loss = -jnp.mean(evaluation.logp * jax.lax.stop_gradient(ret))
            entropy = jnp.mean(evaluation.entropy)
            total = pi_loss - cfg.ent_coef * entropy
            return total, Metrics(loss=total, pi_loss=pi_loss, entropy=entropy)

        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(parts.params)
        updates, opt = optim.update(grads, state.opt, parts.params)
        learned = combine(eqx.apply_updates(parts.params, updates), parts.frozen)
        return metrics, replace(
            state,
            sample=replace(sample, agent=learned),
            opt=opt,
            episodes=episode_stats.update(seq, state.episodes),
        )

    agent_state = agent.init(
        act_key,
        body=body_net_state,
        policy=pi.init(pi_net_state),
    )
    state = State(
        sample=imc.init(
            mc.init(
                jrd.split(mc_key, cfg.n_envs),
                jax.vmap(env.init)(jrd.split(env_key, cfg.n_envs)),
            ),
            agent_state,
        ),
        eval=eval_imc.init(
            mc.init(
                jrd.split(eval_mc_key, cfg.n_eval_envs),
                jax.vmap(env.init)(jrd.split(eval_env_key, cfg.n_eval_envs)),
            ),
            agent_state,
        ),
        opt=optim.init(partition(agent_state).params),
        episodes=episode_stats.init((cfg.n_envs,)),
    )

    for iteration in range(1, cfg.n_iters + 1):
        metrics, state = update(state)
        if iteration % cfg.eval_freq == 0:
            train_metrics, episodes = episode_stats.drain(state.episodes)
            state = replace(state, episodes=episodes)
            eval_metrics, _ = evaluate(replace(state.eval, agent=state.sample.agent))
            step = iteration * cfg.n_envs * cfg.seq_len
            print(
                f"step={step:7d}  loss={float(metrics.loss):+.3f}"
                f"  train={float(train_metrics.avg_eps_rew):.1f}"
                f"  eval={float(eval_metrics.avg_eps_rew):.1f}"
            )
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
