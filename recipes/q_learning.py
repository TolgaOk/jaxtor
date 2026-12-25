"""Q-learning for tabular environments with explicit Jaxtor components.

Tabular Q-learning applies one epsilon-greedy update per sampled transition,
with a step size that decays as ``alpha_init / (1 + t / alpha_period) **
alpha_power``. Evaluation compares the Q-table with the exact optimal one and
evaluates its greedy policy exactly.

Components::

    Composition
    │
    ├── agent: Agent, an epsilon-greedy Q-table
    ├── imc: Imc
    │   ├── agent
    │   └── mc: Mc
    │       └── TabularEnv
    └── evaluator: TabularEval

Flow::

    Main loop ↻
    ├→ sample one transition
    ├→ compute the Q-learning TD error
    ├→ update one table entry
    └→ periodically report convergence and greedy-policy return

Paper::

    Q-learning (Watkins and Dayan, 1992)
    https://doi.org/10.1007/BF00992698
"""

from __future__ import annotations

from dataclasses import dataclass as static_dataclass
from dataclasses import replace
from typing import Literal

import jax
import jax.numpy as jnp
import jax.random as jrd
import rlax
import tyro
from chex import dataclass

from jaxtor.env import tabular
from jaxtor.eval import TabularEval, optimal_q
from jaxtor.sampler import Imc, Mc

Task = Literal[
    "mid-garnet", "graph", "cliffworld", "cliff-walking", "four-rooms", "frozen-lake"
]


@static_dataclass(frozen=True)
class Config:
    """Command-line Q-learning configuration."""

    env_id: Task = "mid-garnet"  # Tabular environment.
    n_steps: int = 1_000_000  # Sampled transitions.
    alpha_init: float = 0.5  # Initial step size.
    alpha_power: float = 0.25  # Step-size decay power.
    alpha_period: float = 10_000.0  # Step-size decay period.
    gamma: float = 0.99  # Discount factor.
    epsilon: float = 0.1  # Exploration probability.
    eval_freq: int = 10_000  # Steps between evaluations.
    seed: int = 0  # Random seed.


@dataclass
class Agent:
    """Epsilon-greedy finite-action Q-table agent.

    Attributes:
        state_size: Number of finite states.
        action_size: Number of finite actions.
        epsilon: Probability of selecting a uniformly random action.

    Public dataclasses:
        State: Q-table and action-selection key.

    Public methods:
        init: Initialize the Q-table and sampling key.
        q: Return ``Q(s, .)`` for arbitrary state indices.
        act: Select an epsilon-greedy action.
    """

    state_size: int
    action_size: int
    epsilon: float

    @dataclass
    class State:
        """Dynamic Q-table agent state.

        Attributes:
            key: Action-selection key.
            q: Action values with shape ``(A, S)``.
        """

        key: jax.Array
        q: jax.Array

    def __post_init__(self) -> None:
        """Validate the static table and exploration configuration."""
        if self.state_size < 1:
            raise ValueError("state_size must be positive")
        if self.action_size < 1:
            raise ValueError("action_size must be positive")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be between zero and one")

    def init(self, key: jax.Array) -> Agent.State:
        """Initialize a zero Q-table and action-selection key."""
        return self.State(
            key=key,
            q=jnp.zeros((self.action_size, self.state_size)),
        )

    def q(self, obs: jax.Array, state: Agent.State) -> jax.Array:
        """Return finite-action values for the supplied state indices."""
        return state.q[:, obs]

    def act(self, obs: jax.Array, state: Agent.State) -> tuple[jax.Array, Agent.State]:
        """Select an epsilon-greedy action and advance the sampling key."""
        key, random_key, explore_key = jrd.split(state.key, 3)
        greedy = jnp.argmax(self.q(obs, state))
        random = jrd.randint(random_key, (), 0, self.action_size)
        act = jnp.where(jrd.uniform(explore_key) < self.epsilon, random, greedy)
        return act, replace(state, key=key)


@dataclass
class State:
    """Q-learning training state."""

    sample: Imc.State  # Environment and the agent.
    eval: TabularEval.State  # Convergence diagnostics.


def train(cfg: Config) -> State:
    """Construct a Q-learning recipe, train it, and return its final state."""
    mc_key, env_key, agent_key = jrd.split(jrd.key(cfg.seed), 3)

    env = tabular.make(cfg.env_id)
    env_state = env.init(env_key)
    mdp = env_state.mdp
    agent = Agent(
        state_size=mdp.state_size,
        action_size=mdp.action_size,
        epsilon=cfg.epsilon,
    )
    mc = Mc(env=env, max_eps_len=env.config.max_eps_len)
    imc = Imc(agent=agent, mc=mc)
    opt_q = optimal_q(mdp, cfg.gamma)
    opt_rho = float(jnp.sum(mdp.initial * jnp.max(opt_q, axis=0)))
    evaluator = TabularEval(mdp=mdp, gamma=cfg.gamma, opt_q=opt_q)
    evaluate = jax.jit(evaluator.evaluate)

    @jax.jit
    def update(sample: Imc.State, step: int) -> Imc.State:
        """Sample one transition and update its Q-table entry."""
        transition, sample = imc.sample(sample)
        q = sample.agent.q
        alpha = cfg.alpha_init / (1.0 + step / cfg.alpha_period) ** cfg.alpha_power
        discount = jnp.where(transition.term, 0.0, cfg.gamma)
        td = rlax.q_learning(
            q[:, transition.obs],
            transition.act,
            transition.rew,
            discount,
            q[:, transition.nobs],
        )
        q = q.at[transition.act, transition.obs].add(alpha * td)
        return replace(sample, agent=replace(sample.agent, q=q))

    agent_state = agent.init(agent_key)
    state = State(
        sample=imc.init(mc=mc.init(mc_key, env_state), agent=agent_state),
        eval=evaluator.init(agent_state.q),
    )
    for step in range(1, cfg.n_steps + 1):
        state = replace(state, sample=update(state.sample, step - 1))
        if step % cfg.eval_freq == 0:
            metrics, evaluation = evaluate(state.sample.agent.q, state.eval)
            state = replace(state, eval=evaluation)
            print(
                f"step={step:7d}"
                f"  bellman={float(metrics.bellman_linf):.4f}"
                f"  value={float(metrics.value_norm):.4f}"
                f"  rho={float(metrics.pi_eval_rho):.3f}"
                f"  optimal={opt_rho:.3f}"
            )
    return state


if __name__ == "__main__":
    train(tyro.cli(Config))
