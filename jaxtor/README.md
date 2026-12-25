# Jaxtor components

| Context | Components |
| --- | --- |
| Models | `Module`, `NormModel` |
| Value heads | `Value`, `QValue`, `QsaValue` |
| Policy heads | `SoftmaxPolicy`, `NormalPolicy`, `TanhPolicy`, `QuadPolicy`, `GreedyPolicy`, `UniformPolicy`, `DiracPolicy`, `FlowPolicy` |
| Agents | `Actor`, `ActorCritic`, `OuActor` |
| Policy objects | `Softmax`, `Normal`, `TanhNormal`, `Quad`, `Greedy`, `Uniform`, `Dirac`, `Flow`, `Evaluation` |
| Environments | `GymEnv`, `GymnaxEnv`, `TabularEnv`, `Scale`, `TanhEnv` |
| Sampling | `Mc`, `VecMc`, `Imc`, `Roll`, `EpisodeStats`, `Sweep`, `ExpSweep` |
| Evaluation | `McEval`, `TabularEval`, `optimal_q` |
| Utilities | `RunningStats`, `ObsNorm`, `RewardNorm`, `Minibatches`, `Replay`, `Prioritized` |
| State | `Param`, `Partition`, `partition`, `combine` |
