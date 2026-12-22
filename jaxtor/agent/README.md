# Agent components

Agent components assemble models, reinforcement-learning heads, and action distributions while keeping dynamic data in explicit `State` pytrees.

Composition is structural.
A parent accepts only the child capability it uses, then nests the child states under its own `State`:

```text
Module:              array       -> features
Value:               features    -> V(s)
SoftmaxPolicy:       features    -> softmax distribution
ActorCritic:         observation -> {V(s), distribution}
OuActor:             observation -> correlated bounded action
VPiNextVInference:   sequence    -> {V(s_t), pi(s_t), V(s_{t+1})}
```

## Action-value names

The names distinguish how an action-value is represented and evaluated.

| Name | Meaning |
| --- | --- |
| `Qvec` | The finite-action vector `[Q(s, a_1), ..., Q(s, a_A)]`. |
| `Q` / `q` | An evaluated scalar `Q(s, a)` that an agent's `q` method computes from observations and actions. |
| `Qsa` | A model that takes `(s, a)` directly and returns `q`. |

`Qsa` describes the input signature.
Continuous-action critics commonly use this signature, but it does not require a continuous action space.

## Components

### Models

| Component | Requires | Produces |
| --- | --- | --- |
| `Module` | A partitioned array callable and an array input. | The callable output and parameter state. |
| `NormModel` | A normalizer, `model: In -> Pred`, and `In`. | `Pred` and nested normalization/model state. |

### Agents

| Component | Requires | Produces |
| --- | --- | --- |
| `Actor` | An observation body and policy head. | A policy through `pi`, or a selected action. |
| `ActorCritic` | An observation body, policy head, and value head. | `ValuePolicy(v, pi)` through `vpi`, a value through `v`, or a selected action. |
| `Quadratic` | An observation body plus value, location, and precision heads. | An evaluated value through `v`, `Q(s, a)` through `q`, or the maximizing action. |
| `OuActor` | An action-selecting actor, key, and initial action-shaped noise. | A bounded action with temporally correlated exploration and nested state. |

### Heads

| Component | Requires | Produces |
| --- | --- | --- |
| `Value` | Features and a transform ending in one value. | `V(s)` with the feature axis removed. |
| `QValue` | Features and a transform ending in `nact` values. | `Q(s, .)` over the final action axis. |
| `QsaValue` | Features, actions with matching leading axes, and a scalar-value transform. | One `Q(s, a)` per input pair. |
| `SoftmaxPolicy` | Features and a logits transform. | A `Softmax` distribution. |
| `NormalPolicy` | Features and location and log-scale transforms. | A diagonal `Normal` distribution. |
| `QuadPolicy` | Features and value, location, and precision transforms. | `Quad` quadratic action values. |

### Distributions

| Component | Requires | Produces |
| --- | --- | --- |
| `Softmax` | Logits; a key for `sample` or action for `evaluate`. | A finite action, mode, or `Evaluation`. |
| `Normal` | Location and log scale; a key or continuous action. | A vector action, mode, or `Evaluation`. |
| `Quad` | Values, greedy actions, and precisions; an action for `q`. | `Q(s, a)` through `q`, `V(s)` as `v`, or the greedy action through `mode`. |
| `Evaluation` | Log-probability and entropy arrays. | A methodless result containing `logp` and `entropy`. |

### Sequence inference

| Component | Requires | Produces |
| --- | --- | --- |
| `VPiNextVInference` | A sequence with `obs`, `nobs`, `term`, and `trun`; an agent providing `vpi` and `v`. | `Inference(v_tm1, pi_tm1, v_t)` for policy-gradient returns. |
| `QNextVInference` | A sequence with actions; an agent providing `q` and `v`. | `Inference(q_t, v_t)` for RLax off-policy returns. |

### State helpers

| Component | Requires | Produces |
| --- | --- | --- |
| `Param` | A trainable array pytree. | A trainable-leaf marker. |
| `Partition` | Parameter and frozen state-shaped trees. | A methodless pair named `params` and `frozen`. |
| `partition` | A component state containing `Param` leaves. | Complementary `params` and `frozen` state-shaped trees. |
| `combine` | Complementary parameter and frozen trees. | The reconstructed component state. |

### Capability interfaces

| Interface | Requires | Produces |
| --- | --- | --- |
| `Function` | `In`. | `Out`. |
| `Transform` | `In` and `State`. | `Out` and updated `State`. |
| `Normalizer` | A value and normalization state. | A normalized value and state; `update` produces updated state. |
| `VPiAgent` | Observations and agent state. | Values through `v`, or joint values and policies through `vpi`. |
| `QVAgent` | Observations, actions, and agent state. | Action-values through `q`, or values through `v`. |

## Quickstart

Use `Actor` when acting requires only a policy:

```python
from jaxtor.agent import Actor, SoftmaxPolicy

pi = SoftmaxPolicy(logits=policy_net, nact=nact)
agent = Actor(body=body, policy=pi)
state = agent.init(key, body=body_state, policy=pi.init(policy_net_state))

policy, state = agent.pi(obs, state)
action, state = agent.act(obs, state)
```

Add a value head when the algorithm also predicts `V(s)`:

```python
from jaxtor.agent import ActorCritic, SoftmaxPolicy, Value

agent = ActorCritic(
    body=body,
    policy=SoftmaxPolicy(logits=policy_net, nact=nact),
    value=Value(net=value_net),
)

value_policy, state = agent.vpi(obs, state)
value, state = agent.v(obs, state)
action, state = agent.act(obs, state)
```

Use `Quadratic` for a diagonal normalized advantage function:

```python
action, state = agent.act(obs, state)
value, state = agent.v(obs, state)
q, state = agent.q(obs, action, state)
```

Wrap a deterministic agent when physical control benefits from persistent exploration:

```python
from jaxtor.agent import OuActor

behavior = OuActor(actor=deterministic_actor, sigma=0.1)
state = behavior.init(key, jnp.zeros((n_envs, actsize)), actor_state)
action, state = behavior.act(obs, state)
```

## Details

### Semantic endpoints

Agents expose the computations their algorithms request: `pi`, `v`, `q`, or a shared endpoint such as `vpi`.
`act` evaluates only the dependencies required to select an action.
Policy agents select a distribution sample or mode, while `Quadratic` selects its maximizing action.

### Trainable state

`Param` marks trainable leaves without changing their JAX behavior.
`partition` returns complementary trainable and frozen trees, and `combine` reconstructs the complete state after an optimizer update.

### Sequence inference

The inference components replay an agent over observations collected by `Roll`.
They return every stored successor value unchanged.
The consuming RLax calculation owns terminal discounting.
