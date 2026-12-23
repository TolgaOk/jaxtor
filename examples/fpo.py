"""Flow Policy Optimization (FPO) on MuJoCo Playground tasks with Jaxtor components.

Trains a flow policy with the released FPO recipe on mjnax's Playground DeepMind
Control Suite tasks. Defaults follow the paper's hyperparameters.

Components::

    Composition
    │
    ├── agent: ActorCritic
    │   ├── body: ObservationNorm
    │   ├── policy: FlowPolicy
    │   │   └── Module(MLP)
    │   └── value: Value
    │       └── Module(MLP)
    ├── mc: VecMc
    │   └── Mc
    │       └── TanhEnv
    │           └── mjnax "playground/<task>"
    ├── roll: Roll
    │   └── Imc
    │       ├── agent
    │       └── mc
    ├── batches: Minibatches
    └── eval_roll: Roll
        └── Imc
            ├── agent
            └── mc

Each update collects transitions from parallel worlds, attaches noise and
flow-time probes with their conditional flow-matching (CFM) errors, and runs
PPO-style epochs over sequence minibatches. The policy ratio is the
exponentiated decrease of the probes' mean CFM error. Evaluation samples the
flow from fresh starts. ``--n-seeds`` trains consecutive seeds together under
``jax.vmap``.

Paper: https://arxiv.org/abs/2507.21053
Release: https://github.com/akanazawa/fpo
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass as static_dataclass
from dataclasses import replace
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrd
import mjnax.env
import numpy as np
import optax
import rlax
import tyro
from chex import dataclass
from mjnax.env import physics

from jaxtor.agent import (
    ActorCritic,
    Flow,
    FlowPolicy,
    Module,
    Value,
    combine,
    partition,
)
from jaxtor.env.wrapper import TanhEnv
from jaxtor.sampler import Imc, Mc, Roll, VecMc
from jaxtor.util import Minibatches


@static_dataclass(frozen=True)
class Config:
    """Command-line FPO configuration; defaults are the released recipe."""

    env_name: str = "CheetahRun"
    physics: Literal["mujoco", "warp"] = "mujoco"
    n_envs: int = 2048
    n_eval_envs: int = 128
    unroll_length: int = 30
    batch_size: int = 1024
    n_batches: int = 32
    n_epochs: int = 16
    num_timesteps: int = 60_000_000
    episode_length: int = 1000
    flow_steps: int = 10
    n_probes: int = 8
    time_dim: int = 8
    flow_scale: float = 0.25
    lr: float = 3e-4
    gamma: float | None = None
    gae_lambda: float = 0.95
    clip_eps: float = 0.05
    vf_coef: float = 0.25
    reward_scale: float = 10.0
    n_evals: int = 10
    seed: int = 0
    n_seeds: int = 1

    @property
    def collection_length(self) -> int:
        """Steps collected from each world per update."""
        return self.batch_size * self.n_batches * self.unroll_length // self.n_envs

    @property
    def iterations(self) -> int:
        """Number of updates within ``num_timesteps``."""
        return self.num_timesteps // (self.collection_length * self.n_envs)


@static_dataclass(frozen=True)
class ObservationNorm:
    """Observation normalizer whose variance sum restarts every update.

    The count and mean accumulate over all updates; the variance sum covers only
    the latest batch.

    Public dataclasses:
        State: Count, mean, batch variance sum, and standard deviation.
    """

    @dataclass
    class State:
        """Normalization statistics."""

        count: jax.Array
        mean: jax.Array
        var_sum: jax.Array
        std: jax.Array

    def init(self, size: int) -> ObservationNorm.State:
        """Start from zero mean and unit standard deviation."""
        return self.State(
            count=jnp.zeros((), dtype=jnp.float32),
            mean=jnp.zeros(size),
            var_sum=jnp.zeros(size),
            std=jnp.ones(size),
        )

    def apply(self, obs: jax.Array, state: State) -> tuple[jax.Array, State]:
        """Normalize observations."""
        return (obs - state.mean) / state.std, state

    def update(self, obs: jax.Array, state: State) -> ObservationNorm.State:
        """Update the statistics with a batch of observations."""
        axes = tuple(range(obs.ndim - state.mean.ndim))
        count = state.count + math.prod(obs.shape[: len(axes)])
        delta = obs - state.mean
        mean = state.mean + jnp.sum(delta, axis=axes) / count
        var_sum = jnp.sum(delta * (obs - mean), axis=axes)
        std = jnp.sqrt(jnp.clip(var_sum / count, 1e-12, 1e12))
        return self.State(count=count, mean=mean, var_sum=var_sum, std=std)


def mlp(key: jax.Array, sizes: tuple[int, ...]) -> eqx.nn.MLP:
    """SiLU MLP with LeCun-uniform weights and zero biases."""
    keys = jrd.split(key, len(sizes) - 1)
    net = eqx.nn.MLP(
        sizes[0], sizes[-1], sizes[1], len(sizes) - 2, jax.nn.silu, key=key
    )
    init = jax.nn.initializers.lecun_uniform()
    weights = [init(k, (a, b)).T for k, a, b in zip(keys, sizes[:-1], sizes[1:])]
    biases = [jnp.zeros(b) for b in sizes[1:]]
    return eqx.tree_at(
        lambda net: (
            [layer.weight for layer in net.layers]
            + [layer.bias for layer in net.layers]
        ),
        net,
        weights + biases,
    )


def cfm(flow: Flow, act: jax.Array, eps: jax.Array, t: jax.Array) -> jax.Array:
    """Return per-probe noise-prediction errors.

    ``eps`` is ``(..., probes, act)`` and ``t`` is ``(..., probes, 1)``; the
    result is ``(..., probes)``.
    """
    x = t * eps + (1.0 - t) * act[..., None, :]
    velocity = flow.velocity(t, x)
    x0 = x - t * velocity
    x1 = x0 + velocity
    return jnp.mean((eps - x1) ** 2, axis=-1)


@dataclass
class Batch:
    """Time-major transitions with fixed CFM probes.

    Attributes:
        obs: Observations.
        nobs: Next observations.
        act: Raw flow actions.
        rew: Rewards.
        term: Terminations.
        trun: Truncations.
        eps: Gaussian noise per probe.
        t: Flow time per probe.
        err: Behavior CFM error per probe.
    """

    obs: jax.Array
    nobs: jax.Array
    act: jax.Array
    rew: jax.Array
    term: jax.Array
    trun: jax.Array
    eps: jax.Array
    t: jax.Array
    err: jax.Array


@dataclass
class State:
    """Sampler, optimizer, update key, and optimizer step count.

    Attributes:
        sample: Interaction state, including the agent and environments.
        opt: Adam state for the marked agent parameters.
        key: Key for probes, minibatch shuffles, and evaluation resets.
        steps: Optimizer steps taken.
    """

    sample: Imc.State
    opt: optax.OptState
    key: jax.Array
    steps: jax.Array


def train(cfg: Config) -> State:
    """Construct the FPO recipe, train the seeds, and return their final states."""
    gamma = cfg.gamma
    if gamma is None:
        gamma = 0.95 if cfg.env_name in ("BallInCup", "FingerSpin") else 0.995
    name = f"playground/{cfg.env_name}"
    if cfg.physics == "mujoco":
        backend = physics.Mujoco
    else:
        recipe: Any = mjnax.env.recipe(name)
        naconmax = recipe.backend.keywords["naconmax"] * cfg.n_seeds
        backend = functools.partial(recipe.backend, naconmax=naconmax)
    task: Any = mjnax.env.make(name, restart="cached", backend=backend)
    env = TanhEnv(env=task)
    (obs_size,), (act_size,) = task.spec.obs.shape, task.spec.act.shape
    v_sizes = (obs_size, 256, 256, 256, 256, 256, 1)
    pi_sizes = (obs_size + act_size + cfg.time_dim, 32, 32, 32, 32, act_size)

    def networks(pi_key: jax.Array, v_key: jax.Array):
        """Split LeCun-initialized MLPs into modules and parameter states."""
        return Module.split(mlp(pi_key, pi_sizes)), Module.split(mlp(v_key, v_sizes))

    (pi_net, _), (v_net, _) = networks(jrd.key(0), jrd.key(0))
    norm = ObservationNorm()
    pi = FlowPolicy(
        net=pi_net,
        actsize=act_size,
        steps=cfg.flow_steps,
        time_dim=cfg.time_dim,
        scale=cfg.flow_scale,
        reverse=True,
    )
    v = Value(net=v_net)
    agent = ActorCritic(body=norm, policy=pi, value=v)
    mc = VecMc(mc=Mc(env=env, max_eps_len=cfg.episode_length))
    imc = Imc(agent=agent, mc=mc)
    roll = Roll(imc=imc, seq_len=cfg.collection_length)
    eval_roll = Roll(imc=imc, seq_len=cfg.episode_length)
    batches = Minibatches(count=cfg.n_batches)
    adam: Any = optax.scale_by_adam()

    def reset(key: jax.Array, n_envs: int):
        """Start worlds from fresh starts and return the chain and action key."""
        act_key, env_key = jrd.split(key)
        keys = jrd.split(env_key, n_envs)
        return mc.init(keys, jax.vmap(env.init)(keys)), act_key

    def targets(b: Batch, values: jax.Array, bootstrap: jax.Array):
        """λ-returns ``G`` and one-step advantages ``r + γG' - v``.

        A truncated step returns its own value, so nothing passes back across it.
        """
        rew = cfg.reward_scale * b.rew
        discount = gamma * (1.0 - b.term.astype(values.dtype))
        next_v = jnp.concatenate((values[1:], bootstrap), axis=0)
        returns = jax.vmap(rlax.lambda_returns, in_axes=(1, 1, 1, None), out_axes=1)
        ret: Any = returns(
            jnp.where(b.trun, values, rew),
            jnp.where(b.trun, 0.0, discount),
            next_v,
            cfg.gae_lambda,
        )
        next_ret = jnp.concatenate((ret[1:], bootstrap), axis=0)
        adv = jnp.where(b.trun, 0.0, rew + discount * next_ret - values)
        return jax.lax.stop_gradient((ret, adv))

    def loss(params, frozen, b: Batch):
        """Clipped FPO surrogate and value loss on one sequence minibatch."""
        state = combine(params, frozen)
        vp, _ = agent.vpi(b.obs, state)
        bootstrap, _ = agent.v(b.nobs[-1:], state)
        ret, adv = targets(b, vp.v, bootstrap)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        err = cfm(vp.pi, b.act, b.eps, b.t)
        ratio = jnp.exp(b.err.mean(-1) - err.mean(-1))
        pg = rlax.clipped_surrogate_pg_loss(ratio.ravel(), adv.ravel(), cfg.clip_eps)
        mask = 1.0 - b.trun.astype(vp.v.dtype)
        vf = cfg.vf_coef * jnp.mean(((ret - vp.v) * mask) ** 2)
        return pg + vf, dict(loss=pg + vf, pg=pg, vf=vf)

    @jax.jit
    @jax.vmap
    def init(key: jax.Array) -> State:
        """Start the worlds, agent, and optimizer from one seed key."""
        pi_key, v_key, update_key = jrd.split(key, 3)
        (_, pi_net_state), (_, v_net_state) = networks(pi_key, v_key)
        chain, act_key = reset(key, cfg.n_envs)
        agent_state = agent.init(
            act_key,
            body=norm.init(obs_size),
            policy=pi.init(pi_net_state),
            value=v.init(v_net_state),
        )
        return State(
            sample=imc.init(chain, agent_state),
            opt=adam.init(partition(agent_state).params),
            key=update_key,
            steps=jnp.zeros((), dtype=jnp.int32),
        )

    @jax.jit
    @jax.vmap
    def collect(state: State) -> tuple[State, Batch]:
        """Collect a rollout and attach its CFM probes and behavior errors."""
        seq, sample = roll.sample(state.sample)
        key, eps_key, t_key = jrd.split(state.key, 3)
        shape = (*seq.rew.shape, cfg.n_probes)
        eps = jrd.normal(eps_key, (*shape, act_size))
        grid = jnp.linspace(1.0, 0.0, cfg.flow_steps + 1)[:-1]
        t = grid[jrd.randint(t_key, (*shape, 1), 0, cfg.flow_steps)]
        behavior, _ = agent.vpi(seq.obs, state.sample.agent)
        batch = Batch(
            obs=seq.obs,
            nobs=seq.nobs,
            act=seq.act,
            rew=seq.rew,
            term=seq.term,
            trun=seq.trun,
            eps=eps,
            t=t,
            err=cfm(behavior.pi, seq.act, eps, t),
        )
        return replace(state, sample=sample, key=key), batch

    @jax.jit
    @jax.vmap
    def learn(
        agent_state: Any, opt: Any, key: jax.Array, steps: jax.Array, batch: Batch
    ):
        """Update observation statistics, then run the minibatch epochs."""
        agent_state = replace(
            agent_state, body=norm.update(batch.obs, agent_state.body)
        )
        parts = partition(agent_state)
        sequences = jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape(-1, cfg.unroll_length, *x.shape[2:]),
            batch,
        )

        def minibatch(carry, b: Batch):
            params, opt, steps = carry
            grads, metrics = jax.grad(loss, has_aux=True)(params, parts.frozen, b)
            updates, opt = adam.update(grads, opt)
            params = jax.tree.map(lambda p, u: p - cfg.lr * u, params, updates)
            return (params, opt, steps + 1), metrics

        def epoch(carry, _):
            shuffled = batches.shuffle(jrd.fold_in(key, carry[2]), sequences)
            return jax.lax.scan(
                minibatch, carry, jax.tree.map(lambda x: x.swapaxes(1, 2), shuffled)
            )

        (params, opt, steps), metrics = jax.lax.scan(
            epoch, (parts.params, opt, steps), None, length=cfg.n_epochs
        )
        metrics = jax.tree.map(jnp.mean, metrics)
        return metrics, combine(params, parts.frozen), opt, steps

    @jax.jit
    @functools.partial(jax.vmap, in_axes=(0, None))
    def evaluate(state: State, iteration: int) -> jax.Array:
        """Mean return of fresh-start episodes under the stochastic flow."""
        chain, act_key = reset(jrd.fold_in(state.key, iteration), cfg.n_eval_envs)
        start = imc.init(chain, replace(state.sample.agent, key=act_key))
        seq, _ = eval_roll.sample(start)
        return jnp.sum(seq.rew, axis=0).mean()

    collect_device = jax.devices("gpu" if cfg.physics == "warp" else "cpu")[0]
    learn_device = jax.devices()[0]

    def update(state: State):
        """Collect and learn, each on its own device."""
        state, batch = collect(state)
        inputs = (state.sample.agent, state.opt, state.key, state.steps, batch)
        metrics, *outputs = learn(*jax.device_put(inputs, learn_device))
        agent_state, opt, steps = jax.device_put(outputs, collect_device)
        sample = replace(state.sample, agent=agent_state)
        state = replace(state, sample=sample, opt=opt, steps=steps)
        return jax.tree.map(jnp.mean, metrics), state

    seeds = jnp.arange(cfg.seed, cfg.seed + cfg.n_seeds)
    state = init(jax.device_put(jax.vmap(jrd.key)(seeds), collect_device))
    evals = set(np.linspace(0, cfg.iterations - 1, cfg.n_evals, dtype=int).tolist())
    for iteration in range(cfg.iterations):
        if iteration in evals:
            ret = " ".join(f"{float(r):.1f}" for r in evaluate(state, iteration))
            print(f"iter={iteration:3d}  eval={ret}", flush=True)
        metrics, state = update(state)
        learned = (partition(state.sample.agent).params, state.sample.agent.body)
        if not all(
            jnp.isfinite(x).all() for x in jax.tree.leaves((learned, state.opt))
        ):
            raise FloatingPointError(f"nonfinite state after update {iteration + 1}")
        print(
            f"iter={iteration + 1:3d}  loss={float(metrics['loss']):+.3f}"
            f"  pg={float(metrics['pg']):+.4f}  vf={float(metrics['vf']):.3f}",
            flush=True,
        )
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
