# Agents

An agent joins a body network with a policy head and, optionally, a value head.
Each component keeps its data in an explicit `State` and returns it with every call.

## Components

| Agent | Role |
| --- | --- |
| `Actor` | Body and policy head; `act` samples an action, or takes the mode with `deterministic=True`. |
| `ActorCritic` | Body shared by a policy head and a value head; `vpi` returns both. |
| `OuActor` | Adds bounded Ornstein–Uhlenbeck noise to an actor's actions. |

| Value head | Output |
| --- | --- |
| `Value` | `V(s)` |
| `QValue` | `Q(s, ·)` for `nact` actions |
| `QsaValue` | `Q(s, a)` for a given action |

| Policy head | Policy |
| --- | --- |
| `SoftmaxPolicy` | `Softmax` over `nact` actions |
| `NormalPolicy` | Diagonal `Normal` |
| `TanhPolicy` | `TanhNormal`: a `tanh`-squashed `Normal` |
| `QuadPolicy` | `Quad`: quadratic `Q(s, a)` with a closed-form greedy action |
| `GreedyPolicy` | `Greedy`: epsilon-greedy over `Q(s, ·)` |
| `UniformPolicy` | `Uniform` between action bounds |
| `DiracPolicy` | `Dirac`: one deterministic action |

Policies `sample`, give a `mode`, or both; `Softmax` and `Normal` also `evaluate` an action into `Evaluation(logp, entropy)`.

| Model and state | Role |
| --- | --- |
| `Module` | Wraps a network; `Module.split(net)` returns the component and its state. |
| `NormModel` | Normalizes inputs before a model. |
| `Param`, `partition`, `combine` | Mark trainable leaves, split them off for an optimizer, and rebuild the state. |

## Quickstart

```python
from jaxtor.agent import ActorCritic, Module, SoftmaxPolicy, Value, combine, partition

body, body_state = Module.split(body_net)          # e.g. an equinox MLP
logits, logits_state = Module.split(logits_net)
v, v_state = Module.split(value_net)

policy, value = SoftmaxPolicy(logits, nact), Value(v)
agent = ActorCritic(body=body, policy=policy, value=value)
state = agent.init(key, body_state, policy.init(logits_state), value.init(v_state))

action, state = agent.act(obs, state)              # sample an action
out, state = agent.vpi(obs, state)                 # out.v and out.pi from one body pass

p = partition(state)                               # trainable p.params, the rest p.frozen
state = combine(new_params, p.frozen)              # after an optimizer step
```
