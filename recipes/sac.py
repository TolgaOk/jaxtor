"""SAC for continuous-action Gymnasium environments with explicit Jaxtor components.

Soft actor-critic learns a tanh-squashed Gaussian policy and twin soft
action-value critics from uniformly replayed transitions. Uniformly random
actions fill the replay first. Each iteration then collects a short sequence,
stores it, and takes gradient steps on replayed batches: the critics regress to
soft Bellman targets from Polyak-averaged target critics, the actor maximizes
the smaller critic minus the scaled log-density, and the temperature tracks a
target entropy. Terminated transitions do not bootstrap; truncated transitions
bootstrap from their true successor observation. Evaluation acts with the
squashed mean.

Components::

    Composition
    │
    ├── norm: ObsNorm, shared by the actor and the critics
    │   └── RunningStats
    ├── agent: Actor
    │   ├── body: NormModel
    │   │   ├── norm
    │   │   └── model: Module(Linear → ReLU, twice)
    │   └── policy: TanhPolicy
    │       ├── loc: Module(Linear)
    │       └── log_scale: Module(Linear → bounded tanh)
    ├── critic: QsaValue on norm outputs, twin states under jax.vmap
    │   └── Module(Linear → ReLU, twice → Linear)
    ├── mc: VecMc
    │   └── Mc
    │       └── Scale
    │           └── GymEnv
    ├── explore: Roll
    │   └── Imc
    │       ├── explorer: Actor
    │       │   ├── body: agent body
    │       │   └── policy: UniformPolicy
    │       └── mc
    ├── roll: Roll
    │   └── Imc
    │       ├── agent
    │       └── mc
    ├── replay: Replay
    ├── episode_stats: EpisodeStats
    └── evaluator: McEval
        └── Imc
            ├── deterministic agent
            └── mc

Flow::

    Warm-up
    └→ fill the replay with uniformly random actions
    Main loop ↻
    ├→ collect a sequence from every environment
    ├→ add it to the replay
    ├→ gradient steps ↻
    │   ├→ sample a batch
    │   ├→ critic loss → gradients → update
    │   ├→ actor loss → gradients → update
    │   ├→ temperature loss → gradients → update
    │   └→ Polyak-average the target critics
    ├→ update observation statistics
    └→ periodically
        ├→ report training metrics
        └→ evaluate deterministic agent

Paper::

    Soft Actor-Critic Algorithms and Applications (Haarnoja et al., 2018)
    https://arxiv.org/abs/1812.05905
"""

from __future__ import annotations

from dataclasses import dataclass as static_dataclass
from dataclasses import replace
from typing import Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
import optax
import tyro
from chex import dataclass

from jaxtor.agent import (
    Actor,
    Module,
    NormModel,
    QsaValue,
    TanhPolicy,
    UniformPolicy,
    combine,
    partition,
)
from jaxtor.env import gymnasium
from jaxtor.env.wrapper import Scale
from jaxtor.eval import McEval
from jaxtor.sampler import EpisodeStats, Imc, Mc, Roll, VecMc
from jaxtor.util import ObsNorm, Replay, RunningStats


Task = Literal["HalfCheetah-v4", "Hopper-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4"]


@static_dataclass(frozen=True)
class Config:
    """Command-line SAC configuration."""

    env_id: Task = "HalfCheetah-v4"  # MuJoCo task.
    n_steps: int = 1_000_000  # Environment steps, warm-up included.
    learning_starts: int = 25_000  # Uniformly random steps before learning.
    n_envs: int = 1  # Parallel training environments.
    n_eval_envs: int = 10  # Parallel evaluation environments.
    seq_len: int = 1  # Steps per environment between updates.
    n_updates: int = 1  # Gradient steps per collected sequence.
    capacity: int = 1_000_000  # Replay capacity.
    batch_size: int = 256  # Replay batch size.
    hidden_size: int = 256  # Hidden layer width.
    actor_lr: float = 3e-4  # Actor learning rate.
    critic_lr: float = 3e-4  # Critic learning rate.
    alpha_lr: float = 3e-4  # Temperature learning rate.
    gamma: float = 0.99  # Discount factor.
    tau: float = 0.005  # Target-critic averaging rate.
    init_alpha: float = 1.0  # Initial temperature.
    log_std_min: float = -5.0  # Lower log standard deviation bound.
    log_std_max: float = 2.0  # Upper log standard deviation bound.
    layer_norm: bool = False  # Layer-normalize the critics.
    norm_obs: bool = False  # Normalize observations.
    max_eps_len: int = 1000  # Episode time limit.
    eval_freq: int = 5_000  # Environment steps between evaluations.
    seed: int = 0  # Random seed.


@dataclass
class State:
    """Training state threaded through warm-up and updates."""

    sample: Imc.State  # Environments and the acting actor.
    critic: QsaValue.State  # Twin critics, stacked.
    target: QsaValue.State  # Polyak-averaged critics.
    log_alpha: jax.Array  # Log entropy temperature.
    actor_opt: optax.OptState  # Actor optimizer state.
    critic_opt: optax.OptState  # Critic optimizer state.
    alpha_opt: optax.OptState  # Temperature optimizer state.
    replay: Replay.State  # Stored transitions.
    episodes: EpisodeStats.State  # Training-episode statistics.
    eval_key: jax.Array  # Evaluation environments.
    key: jax.Array  # Replay batches and loss samples.


def train(cfg: Config) -> State:
    """Construct a SAC recipe, train it, and return its final state."""
    if cfg.eval_freq % (cfg.n_envs * cfg.seq_len):
        raise ValueError("eval_freq must be a multiple of n_envs * seq_len")
    if cfg.learning_starts < cfg.n_envs:
        raise ValueError("learning_starts must cover one step of every environment")
    agent_key, critic_key, env_key, mc_key, update_key, eval_key = jrd.split(
        jrd.key(cfg.seed), 6
    )
    act_key, body_key, loc_key, scale_key = jrd.split(agent_key, 4)

    host = gymnasium.make(cfg.env_id)
    (obs_size,), (actsize,) = host.obs_shape, host.act_shape
    low, high = cast(np.ndarray, host.act_low), cast(np.ndarray, host.act_high)
    env = Scale(env=host, low=low, high=high)

    def hidden(in_size: int, key: jax.Array, layer_norm: bool) -> list[Any]:
        """Two ReLU layers of ``hidden_size`` units, optionally layer-normalized."""
        layers: list[Any] = []
        for size, layer_key in zip((in_size, cfg.hidden_size), jrd.split(key)):
            layers.append(eqx.nn.Linear(size, cfg.hidden_size, key=layer_key))
            if layer_norm:
                layers.append(eqx.nn.LayerNorm(cfg.hidden_size))
            layers.append(eqx.nn.Lambda(jax.nn.relu))
        return layers

    def bound(x: jax.Array) -> jax.Array:
        """Squash raw log standard deviations into the configured range."""
        width = cfg.log_std_max - cfg.log_std_min
        return cfg.log_std_min + 0.5 * width * (jnp.tanh(x) + 1.0)

    def critic_net(key: jax.Array) -> eqx.nn.Sequential:
        """One critic network over concatenated observations and actions."""
        hidden_key, out_key = jrd.split(key)
        return eqx.nn.Sequential(
            [
                *hidden(obs_size + actsize, hidden_key, cfg.layer_norm),
                eqx.nn.Linear(cfg.hidden_size, "scalar", key=out_key),
            ]
        )

    body_net, body_net_state = Module.split(
        eqx.nn.Sequential(hidden(obs_size, body_key, False))
    )
    loc_net, loc_net_state = Module.split(
        eqx.nn.Linear(cfg.hidden_size, actsize, key=loc_key)
    )
    scale_net, scale_net_state = Module.split(
        eqx.nn.Sequential(
            [
                eqx.nn.Linear(cfg.hidden_size, actsize, key=scale_key),
                eqx.nn.Lambda(bound),
            ]
        )
    )
    q_net, q_net_state = Module.split(
        eqx.filter_vmap(critic_net)(jrd.split(critic_key, 2))
    )
    norm = ObsNorm(stats=RunningStats(clip=10.0), enabled=cfg.norm_obs)
    body = NormModel(norm=norm, model=body_net)
    pi = TanhPolicy(loc=loc_net, log_scale=scale_net, actsize=actsize)
    agent = Actor(body=body, policy=pi)
    critic = QsaValue(net=q_net)
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.max_eps_len))
    imc = Imc(agent=agent, mc=mc)
    roll = Roll(imc=imc, seq_len=cfg.seq_len, seq_axis=1)
    uniform = UniformPolicy(actsize=actsize)
    explorer = Actor(body=body, policy=uniform)
    explore_imc = Imc(agent=explorer, mc=mc)
    explore = Roll(
        imc=explore_imc,
        seq_len=cfg.learning_starts // cfg.n_envs,
        seq_axis=1,
    )
    replay = Replay(capacity=cfg.capacity, batch_size=cfg.batch_size, sample_ndim=2)
    episode_stats = EpisodeStats(seq_axis=1)
    actor_optim: Any = optax.adam(cfg.actor_lr)
    critic_optim: Any = optax.adam(cfg.critic_lr)
    alpha_optim: Any = optax.adam(cfg.alpha_lr)
    target_entropy = -float(actsize)
    eval_imc = Imc(agent=replace(agent, deterministic=True), mc=mc)
    evaluator = McEval(imc=eval_imc, n_step=cfg.max_eps_len)
    evaluate = jax.jit(evaluator.evaluate)

    def q(feat: jax.Array, act: jax.Array, critic_state: Any) -> jax.Array:
        """Evaluate every critic on the same features and actions."""
        values, _ = jax.vmap(critic.apply, in_axes=(None, None, 0))(
            feat, act, critic_state
        )
        return values

    def critic_loss(params, frozen, feat: jax.Array, act: jax.Array, y: jax.Array):
        """Regress both critics to the same soft Bellman targets."""
        values = q(feat, act, combine(params, frozen))
        return 0.5 * jnp.sum(jnp.mean((values - y) ** 2, axis=-1)), values

    def actor_loss(params, frozen, obs, feat, critic_state, alpha, key):
        """Trade the smaller critic value against the policy log-density."""
        policy, _ = agent.pi(obs, combine(params, frozen))
        act, logp = policy.sample_logp(key)
        return jnp.mean(alpha * logp - q(feat, act, critic_state).min(axis=0)), logp

    def alpha_loss(log_alpha: jax.Array, logp: jax.Array):
        """Move the temperature toward the target entropy."""
        return -jnp.mean(jnp.exp(log_alpha) * (logp + target_entropy)), None

    def descend(loss, optim, params, opt, *args):
        """Take one optimizer step on ``loss`` with respect to ``params``."""
        (value, aux), grads = jax.value_and_grad(loss, has_aux=True)(params, *args)
        updates, opt = optim.update(grads, opt, params)
        return optax.apply_updates(params, updates), opt, value, aux

    def gradient_step(state: State, inputs):
        """Update the critics, then the actor, then the temperature and targets."""
        b, key = inputs
        next_key, act_key = jrd.split(key)
        agent_state = state.sample.agent
        alpha = jnp.exp(state.log_alpha)
        feat, _ = norm.apply(b.obs, agent_state.body.norm)
        nfeat, _ = norm.apply(b.nobs, agent_state.body.norm)
        successor, _ = agent.pi(b.nobs, agent_state)
        nact, nlogp = successor.sample_logp(next_key)
        soft = q(nfeat, nact, state.target).min(axis=0) - alpha * nlogp
        y = b.rew + cfg.gamma * (~b.term).astype(b.rew.dtype) * soft

        critic_parts = partition(state.critic)
        critic_params, critic_opt, q_loss, values = descend(
            critic_loss,
            critic_optim,
            critic_parts.params,
            state.critic_opt,
            critic_parts.frozen,
            feat,
            b.act,
            y,
        )
        critic = combine(critic_params, critic_parts.frozen)
        agent_parts = partition(agent_state)
        agent_params, actor_opt, pi_loss, logp = descend(
            actor_loss,
            actor_optim,
            agent_parts.params,
            state.actor_opt,
            agent_parts.frozen,
            b.obs,
            feat,
            critic,
            alpha,
            act_key,
        )
        log_alpha, alpha_opt, _, _ = descend(
            alpha_loss, alpha_optim, state.log_alpha, state.alpha_opt, logp
        )
        target_parts: Any = partition(state.target)
        target = combine(
            optax.incremental_update(critic_params, target_parts.params, cfg.tau),
            target_parts.frozen,
        )
        agent_state = combine(agent_params, agent_parts.frozen)
        state = replace(
            state,
            sample=replace(state.sample, agent=agent_state),
            critic=critic,
            target=target,
            log_alpha=log_alpha,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            alpha_opt=alpha_opt,
        )
        metrics = dict(q_loss=q_loss, pi_loss=pi_loss, alpha=alpha, q=values.mean())
        return state, metrics

    @jax.jit
    def warmup(state: State) -> State:
        """Fill the replay with uniformly random actions."""
        key, explore_key = jrd.split(state.key)
        explorer_state = explorer.init(
            explore_key, body=state.sample.agent.body, policy=uniform.init()
        )
        seq, explored = explore.sample(
            explore_imc.init(state.sample.mc, explorer_state)
        )
        agent_state = state.sample.agent
        agent_state = replace(agent_state, body=body.update(seq.obs, agent_state.body))
        return replace(
            state,
            sample=imc.init(explored.mc, agent_state),
            replay=replay.add(seq, state.replay),
            episodes=episode_stats.update(seq, state.episodes),
            key=key,
        )

    @jax.jit
    def update(state: State):
        """Collect, store, and learn for the steps between two evaluations."""

        def iterate(state: State, unused: None):
            """Collect one sequence, store it, and take gradient steps."""
            del unused
            seq, sample = roll.sample(state.sample)
            key, batch_key, step_key = jrd.split(state.key, 3)
            stored = replay.add(seq, state.replay)
            batches = jax.vmap(replay.sample, in_axes=(0, None))(
                jrd.split(batch_key, cfg.n_updates), stored
            )
            state, metrics = jax.lax.scan(
                gradient_step,
                replace(
                    state,
                    sample=sample,
                    replay=stored,
                    episodes=episode_stats.update(seq, state.episodes),
                    key=key,
                ),
                (batches, jrd.split(step_key, cfg.n_updates)),
            )
            agent_state = state.sample.agent
            agent_state = replace(
                agent_state, body=body.update(seq.obs, agent_state.body)
            )
            sample = replace(state.sample, agent=agent_state)
            return replace(state, sample=sample), metrics

        state, metrics = jax.lax.scan(
            iterate,
            state,
            length=cfg.eval_freq // (cfg.n_envs * cfg.seq_len),
        )
        return jax.tree.map(jnp.mean, metrics), state

    agent_state = agent.init(
        act_key,
        body=body.init(norm.init((obs_size,)), body_net_state),
        policy=pi.init(loc_net_state, scale_net_state),
    )
    critic_state = critic.init(q_net_state)
    log_alpha = jnp.log(jnp.asarray(cfg.init_alpha, dtype=jnp.float32))
    sample = imc.init(
        mc.init(
            jrd.split(mc_key, cfg.n_envs),
            jax.vmap(env.init)(jrd.split(env_key, cfg.n_envs)),
        ),
        agent_state,
    )
    seq, _ = jax.eval_shape(roll.sample, sample)
    state = State(
        sample=sample,
        critic=critic_state,
        target=critic_state,
        log_alpha=log_alpha,
        actor_opt=actor_optim.init(partition(agent_state).params),
        critic_opt=critic_optim.init(partition(critic_state).params),
        alpha_opt=alpha_optim.init(log_alpha),
        replay=replay.init(seq),
        episodes=episode_stats.init((cfg.n_envs,)),
        eval_key=eval_key,
        key=update_key,
    )

    state = warmup(state)
    for step in range(
        cfg.learning_starts + cfg.eval_freq, cfg.n_steps + 1, cfg.eval_freq
    ):
        metrics, state = update(state)
        train_metrics, episodes = episode_stats.drain(state.episodes)
        eval_key, env_rng, mc_rng = jrd.split(state.eval_key, 3)
        state = replace(state, episodes=episodes, eval_key=eval_key)
        eval_state = eval_imc.init(
            mc.init(
                jrd.split(mc_rng, cfg.n_eval_envs),
                jax.vmap(env.init)(jrd.split(env_rng, cfg.n_eval_envs)),
            ),
            state.sample.agent,
        )
        eval_metrics, eval_state = evaluate(eval_state)
        host.close(eval_state.mc.env)
        print(
            f"step={step:7d}  q_loss={float(metrics['q_loss']):.3f}"
            f"  pi_loss={float(metrics['pi_loss']):+.2f}"
            f"  alpha={float(metrics['alpha']):.3f}"
            f"  train={float(train_metrics.avg_eps_rew):.1f}"
            f"  eval={float(eval_metrics.avg_eps_rew):.1f}"
        )
    host.close(state.sample.mc.env)
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
