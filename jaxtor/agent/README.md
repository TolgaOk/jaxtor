# Agent components

Agent components assemble models, value heads, and policy heads while keeping dynamic data in explicit `State` pytrees.

Composition is structural.
A parent accepts only the child capability it uses, then nests the child states under its own `State`:

```text
Module:              array       -> features
Value:               features    -> V(s)
SoftmaxPolicy:       features    -> softmax distribution
ActorCritic:         observation -> {V(s), distribution}
OuActor:             observation -> correlated bounded action
```

## Action-value names

`q` names action values in every form: `Q(s, .)` over a final action axis from `QValue` and `Greedy.q`, or one `Q(s, a)` per pair from `QsaValue` and `Quad.q`.
`Qsa` names the input signature: the component takes `(s, a)` directly.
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
| `ActorCritic` | An observation body, policy head, and value head. | `Out(v, pi)` through `vpi`, a value through `v`, or a selected action. |
| `OuActor` | An action-selecting actor, key, and initial action-shaped noise. | A bounded action with temporally correlated exploration and nested state. |

### Value heads

| Component | Requires | Produces |
| --- | --- | --- |
| `Value` | Features and a transform ending in one value. | `V(s)` with the feature axis removed. |
| `QValue` | Features and a transform ending in `nact` values. | `Q(s, .)` over the final action axis. |
| `QsaValue` | Features, actions with matching leading axes, and a scalar-value transform. | One `Q(s, a)` per input pair. |

### Policy heads

| Component | Requires | Produces |
| --- | --- | --- |
| `SoftmaxPolicy` | Features and a logits transform. | A `Softmax` distribution. |
| `NormalPolicy` | Features and location and log-scale transforms. | A diagonal `Normal` distribution. |
| `TanhPolicy` | Features and location and log-scale transforms. | A `TanhNormal` distribution. |
| `QuadPolicy` | Features and value, location, and precision transforms. | `Quad` quadratic action values. |
| `GreedyPolicy` | Features, a transform ending in finite-action values, and an exploration probability in its state. | A `Greedy` policy. |
| `UniformPolicy` | Features, used only for their batch shape, and action bounds. | A `Uniform` distribution over the bounds. |
| `DiracPolicy` | Features and an action transform. | A `Dirac` point mass. |
| `FlowPolicy` | Features and a parameter-only velocity `Module`. | A `Flow` policy. |

### Policy objects

| Component | Requires | Produces |
| --- | --- | --- |
| `Softmax` | Logits; a key for `sample` or action for `evaluate`. | A finite action, mode, or `Evaluation`. |
| `Normal` | Location and log scale; a key or continuous action. | A vector action, mode, or `Evaluation`. |
| `TanhNormal` | Pre-squash location and log scale; a key or an action in `(-1, 1)`. | A bounded vector action, mode, log-density, or both through `sample_logp`. |
| `Quad` | Values, greedy actions, and precisions; an action for `q`. | `Q(s, a)` through `q`, `V(s)` as `v`, or the greedy action through `mode`. |
| `Greedy` | Finite-action values and an exploration probability; a key for `sample`. | An epsilon-greedy action, the greedy action through `mode`, or `Q(s, .)` as `q`. |
| `Uniform` | Lower and upper bounds; a key for `sample`. | A vector action drawn uniformly between the bounds. |
| `Dirac` | An action. | The action through `mode`. |
| `Flow` | Features and bound velocity parameters; a key for `sample`, noise for `decode`. | A continuous action by Euler integration, or velocities through `velocity`. |
| `Evaluation` | Log-probability and entropy arrays. | A methodless result containing `logp` and `entropy`. |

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

out, state = agent.vpi(obs, state)
value, state = agent.v(obs, state)
action, state = agent.act(obs, state)
```

Use a deterministic `Actor` with `QuadPolicy` for a diagonal normalized advantage function:

```python
action, state = agent.act(obs, state)
quad, state = agent.pi(obs, state)
q, value = quad.q(action), quad.v
```

Use `FlowPolicy` for a continuous policy without a density:

```python
from jaxtor.agent import ActorCritic, FlowPolicy, Value

pi = FlowPolicy(net=velocity_net, actsize=actsize, steps=10)
agent = ActorCritic(body=body, policy=pi, value=Value(net=value_net))

out, state = agent.vpi(obs, state)
velocity = out.pi.velocity(t, noisy_action)
action, state = agent.act(obs, state)
```

A `Flow` has no `mode`, so it acts only stochastically.

Wrap a deterministic actor when physical control benefits from persistent exploration:

```python
from jaxtor.agent import OuActor

behavior = OuActor(actor=deterministic_actor, sigma=0.1)
state = behavior.init(key, jnp.zeros((n_envs, actsize)), actor_state)
action, state = behavior.act(obs, state)
```

## Details

### Semantic endpoints

Agents expose the computations their algorithms request: `pi`, `v`, or a shared endpoint such as `vpi`.
`act` evaluates only the dependencies required to select an action: a policy sample, or its mode when the agent is deterministic.

### Trainable state

`Param` marks trainable leaves without changing their JAX behavior.
`partition` returns complementary trainable and frozen trees, and `combine` reconstructs the complete state after an optimizer update.
