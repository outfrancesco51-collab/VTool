# Dual-stack ranking — RL + ML (not a replacement)

VTool 6.5.1.0 keeps the full ensemble Reinforcement Learning stack and **adds** a parallel Machine Learning + Deep RL head.

| Part | Role | Status |
|------|------|--------|
| Ensemble RL (Thompson, UCB, …) | Original ranking policy | Intact |
| ML ranker (`ml_ranker`) | Supervised / feedback-trained scores | Added |
| Deep RL (DQN / PPO hybrid) | Policy head for long-horizon preference | Expanded |
| Fusion (`DualStackRanker`) | Weighted blend, max 200 results | New |

Weights default: RL 0.40 · ML 0.35 · Deep RL 0.25 (configurable).

Nothing in Part A is deleted when Part B is enabled.
