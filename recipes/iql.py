"""IQL for D4RL locomotion datasets with explicit Jaxtor components.

Implicit Q-learning learns from a fixed dataset without evaluating actions
outside it. A state-value network regresses to an upper expectile of the
target critics' values at dataset actions. Twin critics regress to the reward
plus the discounted value of the next state, and the policy maximizes the
log-likelihood of dataset actions weighted by exponentiated advantages, clipped
at ``max_weight``. The target critics are Polyak averages.

mjnax provides each dataset and the environment it was recorded on: D4RL's gym
v2 tasks, stepped on MuJoCo 2.1.0, which runs on the CPU. The networks have two
hidden ReLU layers with orthogonal initialization. The policy is a Gaussian
with a tanh mean and a state-independent standard deviation, and its learning
rate decays on a cosine schedule. Transitions at time limits are dropped,
actions are clipped just inside the box, and rewards are scaled by 1000 over
the range of trajectory returns. Terminated transitions do not bootstrap.
Evaluation runs the policy mean for one episode in each environment and reports
the D4RL normalized score.

Components::

    Composition
    │
    ├── agent: Actor, deterministic
    │   ├── body: Module(Linear → ReLU, twice)
    │   └── policy: NormalPolicy
    │       ├── loc: Module(Linear → tanh)
    │       └── log_scale: Module(LogStd)
    ├── value: Value
    │   └── Module(Linear → ReLU, twice → Linear)
    ├── critic: QsaValue, twin states under jax.vmap
    │   └── Module(Linear → ReLU, twice → Linear)
    ├── replay: Replay, filled once with the dataset
    └── eval_imc: Imc
        ├── agent
        └── mc: VecMc
            └── Mc
                └── mjnax environment of the dataset

Flow::

    Dataset
    └→ prepare the transitions and fill the replay once
    Main loop ↻
    ├→ sample a batch
    ├→ value loss → gradients → update
    ├→ actor loss → gradients → update
    ├→ critic loss → gradients → update
    ├→ Polyak-average the target critics
    └→ periodically
        ├→ report training metrics
        └→ evaluate deterministic agent

Paper::

    Offline Reinforcement Learning with Implicit Q-Learning (Kostrikov et al., 2021)
    https://arxiv.org/abs/2110.06169
"""

from __future__ import annotations

import math
from dataclasses import dataclass as static_dataclass
from dataclasses import replace
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrd
import mjnax.data
import numpy as np
import optax
import tyro
from chex import dataclass
from mjnax.data import Transitions
from mjnax.data.d4rl import normalized_score

from jaxtor.agent import (
    Actor,
    Module,
    NormalPolicy,
    QsaValue,
    Value,
    combine,
    partition,
)
from jaxtor.sampler import Imc, Mc, VecMc
from jaxtor.util import Replay


Dataset = Literal[
    "d4rl/halfcheetah-medium-v2",
    "d4rl/hopper-medium-v2",
    "d4rl/walker2d-medium-v2",
    "d4rl/halfcheetah-medium-replay-v2",
    "d4rl/hopper-medium-replay-v2",
    "d4rl/walker2d-medium-replay-v2",
    "d4rl/halfcheetah-medium-expert-v2",
    "d4rl/hopper-medium-expert-v2",
    "d4rl/walker2d-medium-expert-v2",
]


@static_dataclass(frozen=True)
class Config:
    """Command-line IQL configuration."""

    dataset: Dataset = "d4rl/halfcheetah-medium-v2"  # D4RL dataset.
    n_steps: int = 1_000_000  # Gradient steps.
    batch_size: int = 256  # Replay batch size.
    hidden_size: int = 256  # Hidden layer width.
    actor_lr: float = 3e-4  # Initial actor learning rate.
    value_lr: float = 3e-4  # Value learning rate.
    critic_lr: float = 3e-4  # Critic learning rate.
    gamma: float = 0.99  # Discount factor.
    tau: float = 0.005  # Target-critic averaging rate.
    expectile: float = 0.7  # Expectile of the value regression.
    temperature: float = 3.0  # Inverse temperature of the advantage weights.
    max_weight: float = 100.0  # Upper bound on the advantage weights.
    log_std_min: float = -5.0  # Lower log standard deviation bound.
    log_std_max: float = 2.0  # Upper log standard deviation bound.
    n_eval_envs: int = 10  # Parallel evaluation environments.
    max_eps_len: int = 1000  # Episode time limit.
    eval_freq: int = 5_000  # Gradient steps between evaluations.
    seed: int = 0  # Random seed.


class LogStd(eqx.Module):
    """State-independent log standard deviation within fixed bounds."""

    value: jax.Array
    low: float = eqx.field(static=True)
    high: float = eqx.field(static=True)

    def __call__(self, feat: jax.Array) -> jax.Array:
        """Return the bounded log standard deviation for any features."""
        del feat
        return jnp.clip(self.value, self.low, self.high)


def linears(net: Any) -> list[eqx.nn.Linear]:
    """Return the linear layers of a network in pytree order."""

    def is_linear(x: Any) -> bool:
        return isinstance(x, eqx.nn.Linear)

    return [x for x in jax.tree.leaves(net, is_leaf=is_linear) if is_linear(x)]


def orthogonal(net: Any, key: jax.Array) -> Any:
    """Give each linear layer orthogonal weights of scale √2 and zero biases."""
    layers = linears(net)
    init = jax.nn.initializers.orthogonal(math.sqrt(2.0))
    keys = jrd.split(key, len(layers))
    weights = [
        init(k, x.weight.shape[::-1], x.weight.dtype).T
        for k, x in zip(keys, layers, strict=True)
    ]
    net = eqx.tree_at(lambda n: [x.weight for x in linears(n)], net, weights)
    biases = [jnp.zeros_like(x.weight[:, 0]) for x in layers]
    return eqx.tree_at(lambda n: [x.bias for x in linears(n)], net, biases)


def q_learning(data: Transitions) -> Transitions:
    """Prepare stored transitions as D4RL's ``qlearning_dataset`` and IQL do.

    Transitions at time limits and the last stored transition are dropped; the
    next observation is the following stored one. Actions are clipped to
    ``±(1 - 1e-5)``. Rewards are scaled by 1000 over the range of trajectory
    returns, where trajectories end at terminations and wherever the next
    observation of a transition differs from the observation that follows it.
    """
    keep = ~data.trun[:-1]
    obs, nobs = data.obs[:-1][keep], data.obs[1:][keep]
    act = np.clip(data.act[:-1][keep], -1 + 1e-5, 1 - 1e-5)
    rew, term = data.rew[:-1][keep], data.term[:-1][keep]
    jump = np.linalg.norm(obs[1:] - nobs[:-1], axis=-1) > 1e-6
    ends = np.append(jump | term[:-1], True)
    returns = np.add.reduceat(rew, np.flatnonzero(np.append(True, ends[:-1])))
    rew = rew / (returns.max() - returns.min()) * 1000.0
    return Transitions(
        obs=obs, act=act, nobs=nobs, rew=rew, term=term, trun=np.zeros_like(term)
    )


@dataclass
class State:
    """IQL training state."""

    actor: Actor.State  # Policy, evaluated by its mean.
    value: Value.State  # State-value network.
    critic: QsaValue.State  # Twin critics, stacked.
    target: QsaValue.State  # Polyak-averaged critics.
    actor_opt: optax.OptState  # Actor optimizer state, with its decay schedule.
    value_opt: optax.OptState  # Value optimizer state.
    critic_opt: optax.OptState  # Critic optimizer state.
    eval_key: jax.Array  # Evaluation environments.
    key: jax.Array  # Replay batches.


def train(cfg: Config) -> State:
    """Construct an IQL recipe, train it, and return its final state."""
    model_key, act_key, update_key, eval_key = jrd.split(jrd.key(cfg.seed), 4)
    body_key, loc_key, value_key, critic_key = jrd.split(model_key, 4)

    dataset = mjnax.data.load(cfg.dataset)
    data = q_learning(dataset.data)
    (obs_size,), (actsize,) = data.obs.shape[1:], data.act.shape[1:]
    env: Any = dataset.make()
    cpu = jax.devices("cpu")[0]
    hidden = cfg.hidden_size

    def critic_net(key: jax.Array) -> eqx.nn.MLP:
        """One critic over concatenated observations and actions."""
        net = eqx.nn.MLP(obs_size + actsize, "scalar", hidden, 2, jax.nn.relu, key=key)
        return orthogonal(net, key)

    body, body_state = Module.split(
        orthogonal(
            eqx.nn.MLP(
                obs_size, hidden, hidden, 1, jax.nn.relu, jax.nn.relu, key=body_key
            ),
            body_key,
        )
    )
    loc, loc_state = Module.split(
        orthogonal(
            eqx.nn.Sequential(
                [
                    eqx.nn.Linear(hidden, actsize, key=loc_key),
                    eqx.nn.Lambda(jnp.tanh),
                ]
            ),
            loc_key,
        )
    )
    log_scale, log_scale_state = Module.split(
        LogStd(value=jnp.zeros(actsize), low=cfg.log_std_min, high=cfg.log_std_max)
    )
    v_net, v_net_state = Module.split(
        orthogonal(
            eqx.nn.MLP(obs_size, 1, hidden, 2, jax.nn.relu, key=value_key), value_key
        )
    )
    q_net, q_net_state = Module.split(
        eqx.filter_vmap(critic_net)(jrd.split(critic_key, 2))
    )
    pi = NormalPolicy(loc=loc, log_scale=log_scale, actsize=actsize)
    agent = Actor(body=body, policy=pi, deterministic=True)
    value = Value(net=v_net)
    critic = QsaValue(net=q_net)
    replay = Replay(capacity=len(data.rew), batch_size=cfg.batch_size)
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.max_eps_len))
    eval_imc = Imc(agent=agent, mc=mc)
    schedule = optax.cosine_decay_schedule(-cfg.actor_lr, cfg.n_steps)
    actor_optim: Any = optax.chain(
        optax.scale_by_adam(), optax.scale_by_schedule(schedule)
    )
    value_optim: Any = optax.adam(cfg.value_lr)
    critic_optim: Any = optax.adam(cfg.critic_lr)

    def q(obs: jax.Array, act: jax.Array, critic_state: Any) -> jax.Array:
        """Evaluate both critics, stacked on the leading axis."""
        values, _ = jax.vmap(critic.apply, in_axes=(None, None, 0))(
            obs, act, critic_state
        )
        return values

    def value_loss(params, frozen, obs: jax.Array, tq: jax.Array):
        """Regress state values to an expectile of the target critics' values."""
        v, _ = value.apply(obs, combine(params, frozen))
        diff = tq - v
        weight = jnp.where(diff > 0, cfg.expectile, 1.0 - cfg.expectile)
        return jnp.mean(weight * diff**2), None

    def actor_loss(params, frozen, obs: jax.Array, act: jax.Array, weight):
        """Weight the log-likelihood of dataset actions by their advantages."""
        policy, _ = agent.pi(obs, combine(params, frozen))
        return -jnp.mean(weight * policy.evaluate(act).logp), None

    def critic_loss(params, frozen, obs: jax.Array, act: jax.Array, y: jax.Array):
        """Regress both critics to the same value-bootstrapped targets."""
        values = q(obs, act, combine(params, frozen))
        return jnp.mean(jnp.sum((values - y) ** 2, axis=0)), None

    def descend(loss, optim, params, opt, *args):
        """Take one optimizer step on ``loss`` with respect to ``params``."""
        (value, aux), grads = jax.value_and_grad(loss, has_aux=True)(params, *args)
        updates, opt = optim.update(grads, opt, params)
        return optax.apply_updates(params, updates), opt, value, aux

    def gradient_step(state: State, stored: Replay.State):
        """Update the value, then the actor, then the critics and their targets."""
        key, batch_key = jrd.split(state.key)
        b = replay.sample(batch_key, stored)
        tq = q(b.obs, b.act, state.target).min(axis=0)

        value_parts = partition(state.value)
        value_params, value_opt, v_loss, _ = descend(
            value_loss,
            value_optim,
            value_parts.params,
            state.value_opt,
            value_parts.frozen,
            b.obs,
            tq,
        )
        value_state = combine(value_params, value_parts.frozen)

        v, _ = value.apply(b.obs, value_state)
        weight = jnp.minimum(jnp.exp(cfg.temperature * (tq - v)), cfg.max_weight)
        actor_parts = partition(state.actor)
        actor_params, actor_opt, pi_loss, _ = descend(
            actor_loss,
            actor_optim,
            actor_parts.params,
            state.actor_opt,
            actor_parts.frozen,
            b.obs,
            b.act,
            weight,
        )

        nv, _ = value.apply(b.nobs, value_state)
        y = b.rew + cfg.gamma * (~b.term).astype(b.rew.dtype) * nv
        critic_parts = partition(state.critic)
        critic_params, critic_opt, q_loss, _ = descend(
            critic_loss,
            critic_optim,
            critic_parts.params,
            state.critic_opt,
            critic_parts.frozen,
            b.obs,
            b.act,
            y,
        )
        target_parts: Any = partition(state.target)
        target = combine(
            optax.incremental_update(critic_params, target_parts.params, cfg.tau),
            target_parts.frozen,
        )
        state = replace(
            state,
            actor=combine(actor_params, actor_parts.frozen),
            value=value_state,
            critic=combine(critic_params, critic_parts.frozen),
            target=target,
            actor_opt=actor_opt,
            value_opt=value_opt,
            critic_opt=critic_opt,
            key=key,
        )
        return state, dict(q_loss=q_loss, v_loss=v_loss, pi_loss=pi_loss)

    @jax.jit
    def update(state: State, stored: Replay.State):
        """Take the gradient steps between two evaluations."""

        def iterate(state: State, unused: None):
            """Take one gradient step on a fresh batch."""
            del unused
            return gradient_step(state, stored)

        state, metrics = jax.lax.scan(iterate, state, length=cfg.eval_freq)
        return state, jax.tree.map(jnp.mean, metrics)

    def first_returns(eval_state: Imc.State) -> jax.Array:
        """Return each environment's first episode return within one limit."""

        def step(carry, unused: None):
            """Advance every environment, summing rewards until it first ends."""
            del unused
            eval_state, ret, live = carry
            tr, eval_state = eval_imc.sample(eval_state)
            ret = ret + jnp.where(live, tr.rew, 0.0)
            return (eval_state, ret, live & ~(tr.term | tr.trun)), None

        ret = jnp.zeros(cfg.n_eval_envs, jnp.float32)
        live = jnp.ones(cfg.n_eval_envs, jnp.bool_)
        (_, ret, _), _ = jax.lax.scan(
            step, (eval_state, ret, live), length=cfg.max_eps_len
        )
        return ret

    evaluate = jax.jit(first_returns)
    items = jax.tree.map(jnp.asarray, data)
    stored = replay.add(items, replay.init(items))
    actor_state = agent.init(
        act_key, body=body_state, policy=pi.init(loc_state, log_scale_state)
    )
    value_state = value.init(v_net_state)
    critic_state = critic.init(q_net_state)
    state = State(
        actor=actor_state,
        value=value_state,
        critic=critic_state,
        target=critic_state,
        actor_opt=actor_optim.init(partition(actor_state).params),
        value_opt=value_optim.init(partition(value_state).params),
        critic_opt=critic_optim.init(partition(critic_state).params),
        eval_key=eval_key,
        key=update_key,
    )

    for step in range(cfg.eval_freq, cfg.n_steps + 1, cfg.eval_freq):
        state, metrics = update(state, stored)
        eval_key, env_key, mc_key = jrd.split(state.eval_key, 3)
        state = replace(state, eval_key=eval_key)
        env_key, mc_key = jax.device_put((env_key, mc_key), cpu)
        with jax.default_device(cpu):
            eval_state = eval_imc.init(
                mc.init(
                    jrd.split(mc_key, cfg.n_eval_envs),
                    jax.vmap(env.init)(jrd.split(env_key, cfg.n_eval_envs)),
                ),
                jax.device_put(state.actor, cpu),
            )
            ret = np.asarray(evaluate(eval_state))
        score = normalized_score(cfg.dataset, ret)
        print(
            f"step={step:7d}  q_loss={float(metrics['q_loss']):.3f}"
            f"  v_loss={float(metrics['v_loss']):.4f}"
            f"  pi_loss={float(metrics['pi_loss']):+.3f}"
            f"  return={float(ret.mean()):.1f}  score={float(score.mean()):.1f}"
        )
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
