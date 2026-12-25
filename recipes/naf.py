"""NAF for continuous-action Gymnasium environments with explicit Jaxtor components.

Normalized advantage functions learn a Q-function whose maximizer is known in
closed form. A deterministic `Actor` with a `QuadPolicy` head implements a
diagonal normalized advantage function:

    Q(s, a) = V(s) - 1/2 sum_i P_i(s) (a_i - mu_i(s))^2
    mu(s) = tanh(mu_net(s))

Collection adds persistent exploration around the deterministic action:

    noise_t = (1 - theta) noise_{t-1} + sigma epsilon_t
    a_t = clip(mu(s_t) + noise_t, -1, 1)

Each iteration collects a sequence, computes off-policy Q(λ) targets once, and
reuses them for several epochs of minibatch updates, without a replay buffer or
a target network. Environments run on Gymnasium or EnvPool.

Components::

    Composition
    │
    ├── agent: deterministic Actor
    │   ├── body: ObsNorm
    │   │   └── RunningStats
    │   └── policy: QuadPolicy
    │       ├── value: Value
    │       │   └── Module(MLP)
    │       ├── loc: Module(MLP → tanh)
    │       └── p: Module(MLP)
    ├── behavior: OuActor
    │   └── agent
    ├── mc: VecMc
    │   └── Mc
    │       └── GymEnv (Gymnasium or EnvPool)
    ├── roll: Roll
    │   └── Imc
    │       ├── behavior
    │       └── mc
    ├── rew_norm: RewardNorm
    │   └── RunningStats
    ├── episode_stats: EpisodeStats
    ├── batches: Minibatches
    └── evaluator: McEval
        └── Imc
            ├── agent
            └── eval_mc: VecMc on separate environments

Flow::

    Main loop ↻
    ├→ collect a sequence from every environment
    ├→ normalize rewards and update observation statistics
    ├→ freeze Q(λ) targets
    ├→ epochs ↻
    │   ├→ shuffle minibatches
    │   └→ minibatches ↻
    │       └→ Q loss → gradients → update
    └→ periodically
        ├→ report training metrics
        └→ evaluate deterministic agent

Paper::

    Continuous Deep Q-Learning with Model-based Acceleration (Gu et al., 2016)
    https://arxiv.org/abs/1603.00748
"""

from __future__ import annotations

from dataclasses import dataclass as static_dataclass
from dataclasses import replace
from functools import partial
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
    Module,
    OuActor,
    QuadPolicy,
    Value,
    combine,
    partition,
)
from jaxtor.env import gymnasium
from jaxtor.eval import McEval
from jaxtor.sampler import EpisodeStats, Imc, Mc, Roll, VecMc
from jaxtor.util import Minibatches, ObsNorm, RewardNorm, RunningStats


Task = Literal["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5"]


@static_dataclass(frozen=True)
class Config:
    """Command-line NAF configuration."""

    env_id: Task = "Hopper-v5"  # MuJoCo task.
    env_backend: Literal["gymnasium", "envpool"] = "gymnasium"  # Simulator backend.
    async_envs: bool = True  # Step Gymnasium environments in subprocesses.
    n_iters: int = 500  # Training iterations.
    n_envs: int = 16  # Parallel training environments.
    n_eval_envs: int = 10  # Parallel evaluation environments.
    seq_len: int = 2048  # Steps per environment in each iteration.
    max_eps_len: int = 1000  # Episode time limit.
    v_width: int = 128  # Value network width.
    v_depth: int = 2  # Value network hidden layers.
    mu_width: int = 64  # Action network width.
    mu_depth: int = 2  # Action network hidden layers.
    p_width: int = 128  # Precision network width.
    p_depth: int = 2  # Precision network hidden layers.
    lr: float = 3e-4  # Adam learning rate.
    lr_schedule: Literal["constant", "linear"] = "linear"  # Learning-rate schedule.
    max_grad_norm: float = 0.5  # Global gradient-norm clip.
    gamma: float = 0.99  # Discount factor.
    trace_lambda: float = 0.9  # Q(lambda) trace decay.
    p_eps: float = 1.0  # Floor added to the softplus precisions.
    noise_scale: float = 0.1  # Exploration noise scale.
    noise_theta: float = 0.15  # Exploration noise mean reversion.
    n_epochs: int = 5  # Passes over each collected sequence.
    n_batches: int = 32  # Minibatches per pass.
    norm_obs: bool = True  # Normalize observations.
    norm_rew: bool = True  # Normalize rewards.
    eval_freq: int = 5  # Iterations between evaluations.
    seed: int = 0  # Random seed.


@dataclass
class Batch:
    """Fixed observations, actions, and Q(λ) targets."""

    obs: jax.Array  # Observations, environment and time leading.
    act: jax.Array  # Behavior actions.
    ret: chex.Array  # Q(λ) targets.


@dataclass
class Metrics:
    """Metrics from one NAF minibatch update."""

    loss: chex.Numeric  # Q-regression loss.
    q_mean: chex.Numeric  # Mean predicted Q.
    ret_mean: chex.Numeric  # Mean Q(λ) target.


@dataclass
class State:
    """NAF training state."""

    sample: Imc.State  # Environments and the exploring agent.
    opt: optax.OptState  # Optimizer state.
    episodes: EpisodeStats.State  # Training-episode statistics.
    rew_norm: RewardNorm.State[RunningStats.State]  # Reward normalization.
    eval_key: jax.Array  # Evaluation environments.
    key: jax.Array  # Minibatch shuffling.


@dataclass
class LearnState:
    """Parameters and optimizer state carried through the learning loops."""

    params: Any  # Trainable agent parameters.
    opt: optax.OptState  # Optimizer state.


def make_env(config: Config):
    """Configure one continuous-control environment backend."""
    match config.env_backend:
        case "gymnasium":
            return gymnasium.make(config.env_id, async_envs=config.async_envs)
        case "envpool":
            from jaxtor.env import envpool

            return envpool.make(
                config.env_id,
                max_episode_steps=config.max_eps_len,
            )


def train(cfg: Config) -> State:
    """Construct a NAF recipe, train it, and return its final state."""
    agent_key, env_key, mc_key, update_key, eval_key = jrd.split(jrd.key(cfg.seed), 5)
    behavior_key, v_key, mu_key, p_key = jrd.split(agent_key, 4)

    env = make_env(cfg)
    eval_env = make_env(cfg)
    obs_size = env.obs_shape[0]
    actsize = env.act_shape[0]

    v, v_state = Module.split(
        eqx.nn.MLP(
            in_size=obs_size,
            out_size=1,
            width_size=cfg.v_width,
            depth=cfg.v_depth,
            activation=jax.nn.tanh,
            key=v_key,
        )
    )
    mu, mu_state = Module.split(
        eqx.nn.MLP(
            in_size=obs_size,
            out_size=actsize,
            width_size=cfg.mu_width,
            depth=cfg.mu_depth,
            activation=jax.nn.tanh,
            final_activation=jax.nn.tanh,
            key=mu_key,
        )
    )
    p, p_state = Module.split(
        eqx.nn.MLP(
            in_size=obs_size,
            out_size=actsize,
            width_size=cfg.p_width,
            depth=cfg.p_depth,
            activation=jax.nn.tanh,
            key=p_key,
        )
    )
    v_head = Value(net=v)
    norm = ObsNorm(stats=RunningStats(clip=10.0), enabled=cfg.norm_obs)
    pi = QuadPolicy(value=v_head, loc=mu, p=p, actsize=actsize, eps=cfg.p_eps)
    agent = Actor(body=norm, policy=pi, deterministic=True)
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.max_eps_len))
    behavior = OuActor(actor=agent, theta=cfg.noise_theta, sigma=cfg.noise_scale)
    imc = Imc(agent=behavior, mc=mc)
    roll = Roll(imc=imc, seq_len=cfg.seq_len, seq_axis=1)
    rew_norm = RewardNorm(
        stats=RunningStats(),
        gamma=cfg.gamma,
        seq_axis=1,
        clip=10.0,
        enabled=cfg.norm_rew,
    )
    episode_stats = EpisodeStats(seq_axis=1)
    batches = Minibatches(count=cfg.n_batches, sample_ndim=2)
    total_updates = cfg.n_iters * cfg.n_epochs * cfg.n_batches
    learning_rate = (
        optax.linear_schedule(cfg.lr, 0.0, total_updates)
        if cfg.lr_schedule == "linear"
        else cfg.lr
    )
    optim: Any = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(learning_rate, eps=1e-5),
    )
    eval_mc = VecMc(mc=Mc(env=eval_env, max_eps_len=cfg.max_eps_len))
    eval_imc = Imc(agent=agent, mc=eval_mc)
    evaluator = McEval(imc=eval_imc, n_step=cfg.max_eps_len)
    evaluate = jax.jit(evaluator.evaluate)
    q_lambda = partial(
        rlax.general_off_policy_returns_from_q_and_v,
        stop_target_gradients=True,
    )

    @jax.jit
    def update(state: State) -> tuple[Metrics, State]:
        """Collect one sequence, freeze Q(λ) targets, and optimize NAF."""
        seq, sample = roll.sample(state.sample)
        episodes = episode_stats.update(seq, state.episodes)
        done = seq.term | seq.trun
        rew, rew_norm_state = rew_norm.update(seq.rew, done, state.rew_norm)
        seq = replace(seq, rew=rew)
        agent_state = replace(
            sample.agent.actor,
            body=norm.update(seq.obs, sample.agent.actor.body),
        )
        quad_t, _ = agent.pi(seq.obs[:, 1:], agent_state)
        successor, _ = agent.pi(seq.nobs, agent_state)
        ret = jax.vmap(q_lambda)(
            quad_t.q(seq.act[:, 1:]),
            successor.v,
            seq.rew,
            cfg.gamma * (~seq.term).astype(seq.rew.dtype),
            cfg.trace_lambda * (~done[:, :-1]).astype(seq.rew.dtype),
        )
        batch = Batch(obs=seq.obs, act=seq.act, ret=ret)
        parts = partition(agent_state)

        def loss(params, batch: Batch) -> tuple[chex.Numeric, Metrics]:
            quad, _ = agent.pi(batch.obs, combine(params, parts.frozen))
            q = quad.q(batch.act)
            q_loss = jnp.mean((q - batch.ret) ** 2)
            return q_loss, Metrics(
                loss=q_loss,
                q_mean=jnp.mean(q),
                ret_mean=jnp.mean(batch.ret),
            )

        def minibatch(carry: LearnState, batch: Batch) -> tuple[LearnState, Metrics]:
            (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(
                carry.params, batch
            )
            updates, opt = optim.update(grads, carry.opt, carry.params)
            params = eqx.apply_updates(carry.params, updates)
            return LearnState(params=params, opt=opt), metrics

        def epoch(carry: LearnState, key: jax.Array) -> tuple[LearnState, Metrics]:
            return jax.lax.scan(minibatch, carry, batches.shuffle(key, batch))

        key, epoch_key = jrd.split(state.key)
        learn, metrics = jax.lax.scan(
            epoch,
            LearnState(params=parts.params, opt=state.opt),
            jrd.split(epoch_key, cfg.n_epochs),
        )
        agent_state = combine(learn.params, parts.frozen)
        return jax.tree.map(jnp.mean, metrics), replace(
            state,
            sample=replace(sample, agent=replace(sample.agent, actor=agent_state)),
            opt=learn.opt,
            episodes=episodes,
            rew_norm=rew_norm_state,
            key=key,
        )

    agent_state = agent.init(
        jrd.fold_in(agent_key, 0),
        body=norm.init((obs_size,)),
        policy=pi.init(value=v_head.init(v_state), loc=mu_state, p=p_state),
    )
    state = State(
        sample=imc.init(
            mc.init(
                jrd.split(mc_key, cfg.n_envs),
                jax.vmap(env.init)(jrd.split(env_key, cfg.n_envs)),
            ),
            behavior.init(behavior_key, jnp.zeros((cfg.n_envs, actsize)), agent_state),
        ),
        opt=optim.init(partition(agent_state).params),
        episodes=episode_stats.init((cfg.n_envs,)),
        rew_norm=rew_norm.init((cfg.n_envs,)),
        eval_key=eval_key,
        key=update_key,
    )

    for iteration in range(1, cfg.n_iters + 1):
        metrics, state = update(state)
        if iteration % cfg.eval_freq == 0:
            train_metrics, episodes = episode_stats.drain(state.episodes)
            eval_key, env_rng, mc_rng = jrd.split(state.eval_key, 3)
            state = replace(state, episodes=episodes, eval_key=eval_key)
            eval_metrics, eval_state = evaluate(
                eval_imc.init(
                    eval_mc.init(
                        jrd.split(mc_rng, cfg.n_eval_envs),
                        jax.vmap(eval_env.init)(jrd.split(env_rng, cfg.n_eval_envs)),
                    ),
                    state.sample.agent.actor,
                )
            )
            step = iteration * cfg.n_envs * cfg.seq_len
            print(
                f"step={step:8d}  loss={float(metrics.loss):.3f}"
                f"  q={float(metrics.q_mean):.1f}"
                f"  ret={float(metrics.ret_mean):.1f}"
                f"  train={float(train_metrics.avg_eps_rew):.1f}"
                f"  eval={float(eval_metrics.avg_eps_rew):.1f}"
            )
            eval_env.close(eval_state.mc.env)

    env.close(state.sample.mc.env)
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
