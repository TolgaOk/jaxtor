"""PQN for discrete-action Gymnax environments with explicit Jaxtor components.

Parallel Q-learning learns action values from vectorized rollouts without a
replay buffer or a target network; layer normalization in the Q network keeps
the bootstrapped targets stable. Each iteration anneals exploration, collects a
sequence with an epsilon-greedy actor, freezes Q(λ) targets, and reuses them
for several epochs of minibatch updates. Terminated transitions do not
bootstrap; truncated transitions bootstrap from their true successor
observation. Evaluation acts greedily.

Components::

    Composition
    │
    ├── agent: Actor
    │   ├── body: Module(Linear → LayerNorm → ReLU, twice)
    │   └── policy: GreedyPolicy
    │       └── q: QValue
    │           └── Module(Linear action values)
    ├── mc: VecMc
    │   └── Mc
    │       └── GymnaxEnv
    ├── roll: Roll
    │   └── Imc
    │       ├── agent
    │       └── mc
    ├── episode_stats: EpisodeStats
    ├── batches: Minibatches
    └── evaluator: McEval
        └── Imc
            ├── greedy agent
            └── mc

Flow::

    Main loop ↻
    ├→ anneal exploration
    ├→ collect a sequence from every environment
    ├→ scale rewards and compute Q(λ) targets
    ├→ epochs ↻
    │   ├→ shuffle minibatches
    │   └→ minibatches ↻
    │       └→ Q loss → gradients → update
    └→ periodically
        ├→ report training metrics
        └→ evaluate greedy agent

Paper::

    Simplifying Deep Temporal Difference Learning (Gallici et al., 2024)
    https://arxiv.org/abs/2407.04811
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

from jaxtor.agent import (
    Actor,
    GreedyPolicy,
    Module,
    QValue,
    combine,
    partition,
)
from jaxtor.env import gymnax
from jaxtor.eval import McEval
from jaxtor.sampler import EpisodeStats, Imc, Mc, Roll, VecMc
from jaxtor.util import Minibatches


@static_dataclass(frozen=True)
class Config:
    """Command-line PQN configuration."""

    env_id: Literal["CartPole-v1", "Acrobot-v1"] = "CartPole-v1"  # Gymnax task.
    n_iters: int = 250  # Training iterations.
    n_envs: int = 32  # Parallel training environments.
    n_eval_envs: int = 16  # Parallel evaluation environments.
    seq_len: int = 64  # Steps per environment in each iteration.
    n_epochs: int = 4  # Passes over each collected sequence.
    n_batches: int = 16  # Minibatches per pass.
    hidden_size: int = 256  # Width of the Q network.
    lr: float = 1e-4  # Initial RAdam learning rate, decayed linearly to zero.
    eps_start: float = 1.0  # Initial exploration probability.
    eps_finish: float = 0.2  # Final exploration probability.
    eps_decay: float = 0.2  # Fraction of iterations spent annealing exploration.
    max_grad_norm: float = 10.0  # Global gradient-norm clip.
    rew_scale: float = 0.1  # Reward scale.
    gamma: float = 0.99  # Discount factor.
    trace_lambda: float = 0.95  # Q(lambda) trace decay.
    max_eps_len: int = 500  # Episode time limit.
    eval_freq: int = 25  # Iterations between evaluations.
    seed: int = 0  # Random seed.


@dataclass
class Batch:
    """Raw observations and fixed Q(λ) targets."""

    obs: jax.Array  # Observations, environment and time leading.
    act: jax.Array  # Epsilon-greedy actions.
    ret: chex.Array  # Q(λ) targets.


@dataclass
class State:
    """PQN training state."""

    sample: Imc.State  # Environments and the agent.
    eval: Imc.State  # Evaluation environments and agent.
    opt: optax.OptState  # Optimizer state.
    episodes: EpisodeStats.State  # Training-episode statistics.
    key: jax.Array  # Minibatch shuffling.


def train(cfg: Config) -> State:
    """Construct a PQN recipe, train it, and return its final state."""
    agent_key, env_key, mc_key, update_key, eval_env_key, eval_mc_key = jrd.split(
        jrd.key(cfg.seed), 6
    )
    act_key, body_key, hidden_key, q_key = jrd.split(agent_key, 4)

    env = gymnax.make(cfg.env_id)
    obs_shape = tuple(env.env.observation_space(env.params).shape)
    nact = int(env.env.action_space(env.params).n)

    body_net, body_net_state = Module.split(
        eqx.nn.Sequential(
            [
                eqx.nn.Linear(obs_shape[0], cfg.hidden_size, key=body_key),
                eqx.nn.LayerNorm(cfg.hidden_size),
                eqx.nn.Lambda(jax.nn.relu),
                eqx.nn.Linear(cfg.hidden_size, cfg.hidden_size, key=hidden_key),
                eqx.nn.LayerNorm(cfg.hidden_size),
                eqx.nn.Lambda(jax.nn.relu),
            ]
        )
    )
    q_net, q_net_state = Module.split(eqx.nn.Linear(cfg.hidden_size, nact, key=q_key))
    q = QValue(net=q_net, nact=nact)
    pi = GreedyPolicy(q=q)
    agent = Actor(body=body_net, policy=pi)
    eps = optax.linear_schedule(
        cfg.eps_start, cfg.eps_finish, int(cfg.eps_decay * cfg.n_iters)
    )
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.max_eps_len))
    imc = Imc(agent=agent, mc=mc)
    roll = Roll(imc=imc, seq_len=cfg.seq_len, seq_axis=1)
    episode_stats = EpisodeStats(seq_axis=1)
    batches = Minibatches(count=cfg.n_batches, sample_ndim=2)
    n_steps = cfg.n_iters * cfg.n_epochs * cfg.n_batches
    optim: Any = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.radam(optax.linear_schedule(cfg.lr, 0.0, n_steps)),
    )
    eval_imc = Imc(agent=replace(agent, deterministic=True), mc=mc)
    evaluator = McEval(imc=eval_imc, n_step=cfg.max_eps_len)
    evaluate = jax.jit(evaluator.evaluate)

    @jax.jit
    def update(state: State, iteration: jax.Array):
        """Anneal exploration, collect, freeze Q(λ) targets, and learn."""
        explore = eqx.tree_at(
            lambda s: s.agent.policy.eps, state.sample, eps(iteration)
        )
        seq, sample = roll.sample(explore)
        episodes = episode_stats.update(seq, state.episodes)
        rew = cfg.rew_scale * seq.rew
        successor, _ = agent.pi(seq.nobs, sample.agent)
        ret = jax.vmap(rlax.lambda_returns)(
            rew,
            cfg.gamma * (~seq.term).astype(rew.dtype),
            successor.q.max(axis=-1),
            cfg.trace_lambda * (~(seq.term | seq.trun)).astype(rew.dtype),
        )
        batch = Batch(obs=seq.obs, act=seq.act, ret=ret)
        parts = partition(sample.agent)

        def loss(params, b: Batch):
            greedy, _ = agent.pi(b.obs, combine(params, parts.frozen))
            q = jnp.take_along_axis(greedy.q, b.act[..., None], axis=-1)[..., 0]
            td = 0.5 * jnp.mean((q - b.ret) ** 2)
            return td, dict(loss=td, q=q.mean())

        def minibatch(carry, b: Batch):
            params, opt = carry
            (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, b)
            updates, opt = optim.update(grads, opt, params)
            return (optax.apply_updates(params, updates), opt), metrics

        def epoch(carry, key):
            return jax.lax.scan(minibatch, carry, batches.shuffle(key, batch))

        key, epoch_key = jrd.split(state.key)
        (params, opt), metrics = jax.lax.scan(
            epoch,
            (parts.params, state.opt),
            jrd.split(epoch_key, cfg.n_epochs),
        )
        state = State(
            sample=replace(sample, agent=combine(params, parts.frozen)),
            eval=state.eval,
            opt=opt,
            episodes=episodes,
            key=key,
        )
        return jax.tree.map(jnp.mean, metrics), state

    agent_state = agent.init(
        act_key,
        body=body_net_state,
        policy=pi.init(q.init(q_net_state), eps=cfg.eps_start),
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
        key=update_key,
    )

    for iteration in range(1, cfg.n_iters + 1):
        metrics, state = update(state, jnp.asarray(iteration))
        if iteration % cfg.eval_freq == 0:
            train_metrics, episodes = episode_stats.drain(state.episodes)
            state = replace(state, episodes=episodes)
            eval_metrics, _ = evaluate(replace(state.eval, agent=state.sample.agent))
            step = iteration * cfg.n_envs * cfg.seq_len
            print(
                f"step={step:7d}  loss={float(metrics['loss']):.4f}"
                f"  q={float(metrics['q']):.2f}"
                f"  train={float(train_metrics.avg_eps_rew):.1f}"
                f"  eval={float(eval_metrics.avg_eps_rew):.1f}"
            )
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
