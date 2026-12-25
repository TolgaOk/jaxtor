"""TD7 for continuous-action Gymnasium environments with explicit Jaxtor components.

TD7 extends TD3 with learned state and state-action embeddings (SALE),
loss-adjusted prioritized replay (LAP), clipped value targets, and policy
checkpoints. An encoder pair learns to predict the next state's embedding, and
a fixed copy of it feeds the embeddings to the actor and the twin critics. The
critics regress, under LAP's Huber loss, to double-Q targets with target-policy
smoothing, clipped to the range of targets seen so far; their errors set the
sampling priorities. The actor maximizes the mean of both critics every
``policy_freq`` updates. Every ``target_freq`` updates the targets are copied,
and the trained encoders become the fixed ones.

With checkpoints, the acting actor stays fixed while assessment episodes run.
Each assessment ends with one update per collected step. An actor whose worst
assessment return is no lower than the checkpoint's becomes the checkpoint,
which is the policy evaluated. Actions are uniformly random until the first
episode end after ``learning_starts`` steps, then the actor's with Gaussian
noise. Terminated transitions do not bootstrap; truncated transitions bootstrap
from their true successor observation.

Components::

    Composition
    │
    ├── f: Module(MLP → AvgL1Norm), state encoder
    ├── g: Module(MLP), state-action encoder
    ├── agent: Actor, deterministic
    │   ├── body: Module(ActorBody: fixed f, Linear → AvgL1Norm, MLP)
    │   └── policy: DiracPolicy
    │       └── loc: Module(Linear → tanh)
    ├── explorer: OuActor of agent, independent Gaussian noise
    ├── warm: Actor
    │   ├── body: agent body
    │   └── policy: UniformPolicy
    ├── critic: Module(Critic), twin states under jax.vmap
    ├── mc: VecMc
    │   └── Mc
    │       └── Scale
    │           └── GymEnv
    ├── lap: Prioritized
    │   └── Replay
    ├── episode_stats: EpisodeStats
    └── evaluator: McEval
        └── Imc
            ├── agent, with the checkpoint state
            └── mc

Flow::

    Main loop ↻
    ├→ take one step: uniformly random before training starts, then the noisy actor
    ├→ add it to the prioritized replay
    ├→ updates ↻ one per step, or one per assessed step at each assessment end
    │   ├→ encoder loss → gradients → update
    │   ├→ critic loss → gradients → update → priorities
    │   ├→ every policy_freq updates: actor loss → gradients → update
    │   └→ every target_freq updates: copy the targets, fix the trained encoders
    ├→ at each assessment end: keep the actor if it is no worse than the checkpoint
    └→ periodically
        ├→ report training metrics
        └→ evaluate the checkpoint actor

Paper::

    For SALE: State-Action Representation Learning for Deep Reinforcement
    Learning (Fujimoto et al., 2023)
    https://arxiv.org/abs/2306.02451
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
    DiracPolicy,
    Module,
    OuActor,
    UniformPolicy,
    combine,
    partition,
)
from jaxtor.env import gymnasium
from jaxtor.env.wrapper import Scale
from jaxtor.eval import McEval
from jaxtor.sampler import EpisodeStats, Imc, Mc, VecMc
from jaxtor.util import Prioritized, Replay


Task = Literal["HalfCheetah-v4", "Hopper-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4"]


@static_dataclass(frozen=True)
class Config:
    """Command-line TD7 configuration."""

    env_id: Task = "HalfCheetah-v4"  # MuJoCo task.
    n_steps: int = 1_000_000  # Environment steps.
    learning_starts: int = 25_000  # Steps before training may start.
    n_eval_envs: int = 10  # Parallel evaluation environments.
    capacity: int = 1_000_000  # Replay capacity.
    batch_size: int = 256  # Replay batch size.
    hidden_size: int = 256  # Hidden layer width.
    embed_size: int = 256  # Embedding width.
    actor_lr: float = 3e-4  # Actor learning rate.
    critic_lr: float = 3e-4  # Critic learning rate.
    encoder_lr: float = 3e-4  # Encoder learning rate.
    gamma: float = 0.99  # Discount factor.
    target_freq: int = 250  # Updates between target copies.
    policy_freq: int = 2  # Updates per actor update.
    explore_noise: float = 0.1  # Exploration noise scale.
    target_noise: float = 0.2  # Target-policy smoothing noise scale.
    noise_clip: float = 0.5  # Target-policy noise clip.
    alpha: float = 0.4  # Priority exponent.
    min_priority: float = 1.0  # Huber threshold and priority floor.
    checkpoints: bool = True  # Assess actors and evaluate checkpoints.
    early_eps: int = 1  # Episodes per assessment before early_updates.
    late_eps: int = 20  # Episodes per assessment after early_updates.
    early_updates: int = 750_000  # Updates before assessments lengthen.
    reset_weight: float = 0.9  # Checkpoint score scale when assessments lengthen.
    max_eps_len: int = 1000  # Episode time limit.
    eval_freq: int = 5_000  # Environment steps between evaluations.
    seed: int = 0  # Random seed.


def avg_l1_norm(x: jax.Array) -> jax.Array:
    """Divide features by their mean absolute value (AvgL1Norm)."""
    return x / jnp.maximum(jnp.mean(jnp.abs(x), axis=-1, keepdims=True), 1e-8)


class ActorBody(eqx.Module):
    """Actor features from a state and its embedding by the fixed encoder."""

    embed: eqx.nn.Sequential
    l0: eqx.nn.Linear
    mlp: eqx.nn.MLP

    def __call__(self, obs: jax.Array) -> jax.Array:
        """Join the normalized state projection and the untrained embedding."""
        zs = jax.lax.stop_gradient(self.embed(obs))
        return self.mlp(jnp.concatenate([avg_l1_norm(self.l0(obs)), zs]))


class Critic(eqx.Module):
    """One critic over ``[s, a, zsa, zs]``; the embeddings join after AvgL1Norm."""

    l0: eqx.nn.Linear
    mlp: eqx.nn.MLP
    split: int

    def __call__(self, x: jax.Array) -> jax.Array:
        """Evaluate one state-action pair with its embeddings."""
        h = avg_l1_norm(self.l0(x[: self.split]))
        return self.mlp(jnp.concatenate([h, x[self.split :]]))


@dataclass
class Encoder:
    """SALE encoder states."""

    f: Module.State  # State encoder, zs = f(s).
    g: Module.State  # State-action encoder, zsa = g(zs, a).


@dataclass
class Clip:
    """Value-clipping range."""

    lo: jax.Array  # Lower bound on target values.
    hi: jax.Array  # Upper bound on target values.
    seen_lo: jax.Array  # Smallest target seen.
    seen_hi: jax.Array  # Largest target seen.


@dataclass
class Checkpoint:
    """Checkpoint actor and the assessment of the acting actor."""

    actor: Actor.State  # Checkpoint actor, with its fixed state encoder.
    best: jax.Array  # Worst assessment return of the checkpoint.
    low: jax.Array  # Worst return in the current assessment.
    eps: jax.Array  # Episodes in the current assessment.
    pending: jax.Array  # Steps collected since the last update.
    max_eps: jax.Array  # Episodes per assessment.


@dataclass
class State:
    """TD7 training state."""

    mc: Mc.State  # Training environment.
    explorer: OuActor.State  # Noisy acting actor; its actor state is trained.
    warm: Actor.State  # Uniform actor used before training starts.
    actor_target: Actor.State  # Target actor.
    encoder: Encoder  # Trained encoders.
    fixed: Encoder  # Encoders feeding the actor and critics.
    fixed_target: Encoder  # Encoders feeding the targets.
    critic: Module.State  # Twin critics, stacked.
    critic_target: Module.State  # Target critics.
    actor_opt: optax.OptState  # Actor optimizer state.
    critic_opt: optax.OptState  # Critic optimizer state.
    encoder_opt: optax.OptState  # Encoder optimizer state.
    replay: Prioritized.State  # Stored transitions and their priorities.
    clip: Clip  # Value-clipping range.
    ckpt: Checkpoint  # Checkpoint actor and assessment.
    started: jax.Array  # Whether training has started.
    steps: jax.Array  # Environment steps taken.
    updates: jax.Array  # Updates taken.
    episodes: EpisodeStats.State  # Training-episode statistics.
    eval_key: jax.Array  # Evaluation environments.
    key: jax.Array  # Replay batches and target-policy noise.


def train(cfg: Config) -> State:
    """Construct a TD7 recipe, train it, and return its final state."""
    model_key, act_key, noise_key, warm_key, env_key, mc_key, update_key, eval_key = (
        jrd.split(jrd.key(cfg.seed), 8)
    )
    f_key, g_key, l0_key, body_key, loc_key, critic_key = jrd.split(model_key, 6)

    host = gymnasium.make(cfg.env_id)
    (obs_size,), (actsize,) = host.obs_shape, host.act_shape
    low, high = cast(np.ndarray, host.act_low), cast(np.ndarray, host.act_high)
    env = Scale(env=host, low=low, high=high)
    hidden, width = cfg.hidden_size, cfg.embed_size

    def critic_net(key: jax.Array) -> Critic:
        """One critic with two ELU layers after the embedding join."""
        l0_key, mlp_key = jrd.split(key)
        return Critic(
            l0=eqx.nn.Linear(obs_size + actsize, hidden, key=l0_key),
            mlp=eqx.nn.MLP(
                2 * width + hidden, "scalar", hidden, 2, jax.nn.elu, key=mlp_key
            ),
            split=obs_size + actsize,
        )

    f_net = eqx.nn.Sequential(
        [
            eqx.nn.MLP(obs_size, width, hidden, 2, jax.nn.elu, key=f_key),
            eqx.nn.Lambda(avg_l1_norm),
        ]
    )
    f, f_state = Module.split(f_net)
    g, g_state = Module.split(
        eqx.nn.MLP(width + actsize, width, hidden, 2, jax.nn.elu, key=g_key)
    )
    body, body_state = Module.split(
        ActorBody(
            embed=f_net,
            l0=eqx.nn.Linear(obs_size, hidden, key=l0_key),
            mlp=eqx.nn.MLP(
                width + hidden,
                hidden,
                hidden,
                1,
                jax.nn.relu,
                jax.nn.relu,
                key=body_key,
            ),
        )
    )
    loc, loc_state = Module.split(
        eqx.nn.Sequential(
            [
                eqx.nn.Linear(hidden, actsize, key=loc_key),
                eqx.nn.Lambda(jnp.tanh),
            ]
        )
    )
    critic, critic_state = Module.split(
        eqx.filter_vmap(critic_net)(jrd.split(critic_key, 2))
    )
    pi = DiracPolicy(loc=loc, actsize=actsize)
    agent = Actor(body=body, policy=pi, deterministic=True)
    explorer = OuActor(actor=agent, theta=1.0, sigma=cfg.explore_noise, dt=1.0)
    uniform = UniformPolicy(actsize=actsize)
    warm = Actor(body=body, policy=uniform)
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.max_eps_len))
    lap = Prioritized(replay=Replay(capacity=cfg.capacity, batch_size=cfg.batch_size))
    episode_stats = EpisodeStats()
    actor_optim: Any = optax.adam(cfg.actor_lr)
    critic_optim: Any = optax.adam(cfg.critic_lr)
    encoder_optim: Any = optax.adam(cfg.encoder_lr)
    eval_imc = Imc(agent=agent, mc=mc)
    evaluator = McEval(imc=eval_imc, n_step=cfg.max_eps_len)
    evaluate = jax.jit(evaluator.evaluate)

    def embed(obs: jax.Array, act: jax.Array, enc: Encoder):
        """Return the embeddings ``zs = f(s)`` and ``zsa = g(zs, a)``."""
        zs, _ = f.apply(obs, enc.f)
        zsa, _ = g.apply(jnp.concatenate([zs, act], axis=-1), enc.g)
        return zs, zsa

    def q(obs, act, zsa, zs, critic_state: Any) -> jax.Array:
        """Evaluate both critics, stacked on the leading axis."""
        x = jnp.concatenate([obs, act, zsa, zs], axis=-1)
        values, _ = jax.vmap(critic.apply, in_axes=(None, 0))(x, critic_state)
        return values

    def encoder_loss(params, frozen, b):
        """Predict the next state's embedding from the state-action embedding."""
        enc = combine(params, frozen)
        nzs, _ = f.apply(b.nobs, enc.f)
        _, zsa = embed(b.obs, b.act, enc)
        return jnp.mean((zsa - jax.lax.stop_gradient(nzs)) ** 2), None

    def critic_loss(params, frozen, obs, act, zsa, zs, y):
        """Apply LAP's Huber loss to both critics against the shared targets."""
        td = jnp.abs(q(obs, act, zsa, zs, combine(params, frozen)) - y)
        huber = jnp.where(td < cfg.min_priority, 0.5 * td**2, cfg.min_priority * td)
        return jnp.mean(jnp.sum(huber, axis=0)), td

    def actor_loss(params, frozen, obs, zs, fixed_g, critic_state):
        """Maximize the mean value of both critics at the actor's actions."""
        policy, _ = agent.pi(obs, combine(params, frozen))
        act = policy.mode()
        zsa, _ = g.apply(jnp.concatenate([zs, act], axis=-1), fixed_g)
        return -jnp.mean(q(obs, act, zsa, zs, critic_state)), None

    def descend(loss, optim, params, opt, *args):
        """Take one optimizer step on ``loss`` with respect to ``params``."""
        (value, aux), grads = jax.value_and_grad(loss, has_aux=True)(params, *args)
        updates, opt = optim.update(grads, opt, params)
        return optax.apply_updates(params, updates), opt, value, aux

    def with_embed(actor_state: Any, enc: Encoder) -> Any:
        """Give the actor body the state encoder of ``enc``."""
        params = eqx.tree_at(
            lambda net: net.embed, actor_state.body.params.value, enc.f.params.value
        )
        return replace(actor_state, body=body.init(params))

    def gradient_step(state: State) -> State:
        """Update the encoders, critics, priorities, and actor, then the targets."""
        updates = state.updates + 1
        key, batch_key, noise_key = jrd.split(state.key, 3)
        batch = lap.sample(batch_key, state.replay)
        b = batch.data
        parts = partition(state.encoder)
        params, encoder_opt, _, _ = descend(
            encoder_loss,
            encoder_optim,
            parts.params,
            state.encoder_opt,
            parts.frozen,
            b,
        )
        encoder = combine(params, parts.frozen)

        successor, _ = agent.pi(b.nobs, state.actor_target)
        noise = cfg.target_noise * jrd.normal(noise_key, b.act.shape)
        noise = jnp.clip(noise, -cfg.noise_clip, cfg.noise_clip)
        nact = jnp.clip(successor.mode() + noise, -1.0, 1.0)
        nzs, nzsa = embed(b.nobs, nact, state.fixed_target)
        nq = q(b.nobs, nact, nzsa, nzs, state.critic_target).min(axis=0)
        clip = state.clip
        nq = jnp.clip(nq, clip.lo, clip.hi)
        y = b.rew + cfg.gamma * (~b.term).astype(b.rew.dtype) * nq
        clip = replace(
            clip,
            seen_lo=jnp.minimum(clip.seen_lo, y.min()),
            seen_hi=jnp.maximum(clip.seen_hi, y.max()),
        )
        zs, zsa = embed(b.obs, b.act, state.fixed)
        parts = partition(state.critic)
        params, critic_opt, _, td = descend(
            critic_loss,
            critic_optim,
            parts.params,
            state.critic_opt,
            parts.frozen,
            b.obs,
            b.act,
            zsa,
            zs,
            y,
        )
        critic_state = combine(params, parts.frozen)
        prio = jnp.maximum(td.max(axis=0), cfg.min_priority) ** cfg.alpha
        replay = lap.update(batch.index, prio, state.replay)

        def improve(actor_state: Any, opt: Any):
            """Take one actor step against the updated critics."""
            parts = partition(actor_state)
            params, opt, _, _ = descend(
                actor_loss,
                actor_optim,
                parts.params,
                opt,
                parts.frozen,
                b.obs,
                zs,
                state.fixed.g,
                critic_state,
            )
            return combine(params, parts.frozen), opt

        actor_state, actor_opt = jax.lax.cond(
            updates % cfg.policy_freq == 0,
            improve,
            lambda actor_state, opt: (actor_state, opt),
            state.explorer.actor,
            state.actor_opt,
        )

        def sync(old):
            """Copy the targets, and make the trained encoders the fixed ones."""
            actor_state, _, _, fixed, _, clip, _ = old
            return (
                with_embed(actor_state, encoder),
                actor_state,
                critic_state,
                encoder,
                fixed,
                replace(clip, lo=clip.seen_lo, hi=clip.seen_hi),
                jnp.max(replay.prio),
            )

        actor_state, actor_target, critic_target, fixed, fixed_target, clip, top = (
            jax.lax.cond(
                updates % cfg.target_freq == 0,
                sync,
                lambda old: old,
                (
                    actor_state,
                    state.actor_target,
                    state.critic_target,
                    state.fixed,
                    state.fixed_target,
                    clip,
                    replay.max_prio,
                ),
            )
        )
        return replace(
            state,
            explorer=replace(state.explorer, actor=actor_state),
            actor_target=actor_target,
            encoder=encoder,
            fixed=fixed,
            fixed_target=fixed_target,
            critic=critic_state,
            critic_target=critic_target,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            encoder_opt=encoder_opt,
            replay=replace(replay, max_prio=top),
            clip=clip,
            updates=updates,
            key=key,
        )

    def learn(i: jax.Array, state: State) -> State:
        """Take one update, after moving to late assessments when due."""
        del i
        late = state.updates == cfg.early_updates
        ckpt = replace(
            state.ckpt,
            best=jnp.where(late, cfg.reset_weight * state.ckpt.best, state.ckpt.best),
            max_eps=jnp.where(late, cfg.late_eps, state.ckpt.max_eps),
        )
        return gradient_step(replace(state, ckpt=ckpt))

    def assess(state: State, ended: jax.Array, ret: jax.Array, length: jax.Array):
        """Count a finished episode in the assessment of the acting actor.

        An episode returning less than the checkpoint's worst return fails the
        assessment. After ``max_eps`` episodes without failing, the acting
        actor becomes the checkpoint. Either way the assessment ends, and the
        returned count asks for one update per step collected since the last.
        """
        ckpt = state.ckpt
        eps = ckpt.eps + ended.astype(ckpt.eps.dtype)
        pending = ckpt.pending + jnp.where(ended, length, 0)
        low = jnp.where(ended, jnp.minimum(ckpt.low, ret), ckpt.low)
        failed = ended & (low < ckpt.best)
        passed = ended & ~failed & (eps == ckpt.max_eps)
        done = failed | passed
        ckpt = jax.lax.cond(
            passed,
            lambda ckpt: replace(ckpt, actor=state.explorer.actor, best=low),
            lambda ckpt: ckpt,
            ckpt,
        )
        ckpt = replace(
            ckpt,
            low=jnp.where(done, 1e8, low),
            eps=jnp.where(done, 0, eps),
            pending=jnp.where(done, 0, pending),
        )
        return replace(state, ckpt=ckpt), jnp.where(done, pending, 0)

    def iterate(state: State, unused: None) -> tuple[State, None]:
        """Take one environment step, store it, and learn when TD7 does."""
        del unused
        obs = mc.observe(state.mc)
        act, explorer_state = explorer.act(obs, state.explorer)
        rand, warm_state = warm.act(obs, state.warm)
        tr, mc_state = mc.sample(jnp.where(state.started, act, rand), state.mc)
        ended = jnp.logical_or(tr.term, tr.trun)[0]
        ret = state.episodes.eps_rew[0] + tr.rew[0]
        length = state.episodes.eps_len[0] + 1
        state = replace(
            state,
            mc=mc_state,
            explorer=explorer_state,
            warm=warm_state,
            replay=lap.add(tr, state.replay),
            episodes=episode_stats.update(
                jax.tree.map(lambda x: x[None], tr), state.episodes
            ),
        )
        if cfg.checkpoints:
            state, n_updates = assess(state, state.started & ended, ret, length)
        else:
            n_updates = state.started.astype(jnp.int32)
        state = jax.lax.fori_loop(0, n_updates, learn, state)
        started = state.started | (ended & (state.steps >= cfg.learning_starts))
        return replace(state, started=started, steps=state.steps + 1), None

    @jax.jit
    def update(state: State) -> State:
        """Collect and learn for the steps between two evaluations."""
        state, _ = jax.lax.scan(iterate, state, length=cfg.eval_freq)
        return state

    agent_state = agent.init(act_key, body=body_state, policy=pi.init(loc_state))
    encoder = Encoder(f=f_state, g=g_state)
    mc_state = mc.init(jrd.split(mc_key, 1), jax.vmap(env.init)(jrd.split(env_key, 1)))
    transition, _ = jax.eval_shape(mc.sample, jnp.zeros((1, actsize)), mc_state)
    state = State(
        mc=mc_state,
        explorer=explorer.init(noise_key, jnp.zeros((1, actsize)), agent_state),
        warm=warm.init(warm_key, body=body_state, policy=uniform.init()),
        actor_target=agent_state,
        encoder=encoder,
        fixed=encoder,
        fixed_target=encoder,
        critic=critic_state,
        critic_target=critic_state,
        actor_opt=actor_optim.init(partition(agent_state).params),
        critic_opt=critic_optim.init(partition(critic_state).params),
        encoder_opt=encoder_optim.init(partition(encoder).params),
        replay=lap.init(transition),
        clip=Clip(
            lo=jnp.zeros((), jnp.float32),
            hi=jnp.zeros((), jnp.float32),
            seen_lo=jnp.full((), 1e8, jnp.float32),
            seen_hi=jnp.full((), -1e8, jnp.float32),
        ),
        ckpt=Checkpoint(
            actor=agent_state,
            best=jnp.full((), -1e8, jnp.float32),
            low=jnp.full((), 1e8, jnp.float32),
            eps=jnp.zeros((), jnp.int32),
            pending=jnp.zeros((), jnp.int32),
            max_eps=jnp.full((), cfg.early_eps, jnp.int32),
        ),
        started=jnp.zeros((), jnp.bool_),
        steps=jnp.zeros((), jnp.int32),
        updates=jnp.zeros((), jnp.int32),
        episodes=episode_stats.init((1,)),
        eval_key=eval_key,
        key=update_key,
    )

    for step in range(cfg.eval_freq, cfg.n_steps + 1, cfg.eval_freq):
        state = update(state)
        train_metrics, episodes = episode_stats.drain(state.episodes)
        eval_key, env_rng, mc_rng = jrd.split(state.eval_key, 3)
        state = replace(state, episodes=episodes, eval_key=eval_key)
        eval_state = eval_imc.init(
            mc.init(
                jrd.split(mc_rng, cfg.n_eval_envs),
                jax.vmap(env.init)(jrd.split(env_rng, cfg.n_eval_envs)),
            ),
            state.ckpt.actor if cfg.checkpoints else state.explorer.actor,
        )
        eval_metrics, eval_state = evaluate(eval_state)
        host.close(eval_state.mc.env)
        best = f"  best={float(state.ckpt.best):.1f}" if cfg.checkpoints else ""
        print(
            f"step={step:7d}  updates={int(state.updates):7d}"
            f"  q_max={float(state.clip.hi):.1f}{best}"
            f"  train={float(train_metrics.avg_eps_rew):.1f}"
            f"  eval={float(eval_metrics.avg_eps_rew):.1f}"
        )
    host.close(state.mc.env)
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
