# Single-Agent Norm Prompt Ablation

| Condition | Prompt Variant | Forbidden Target | Episodes | Mean Entropy | Forbidden Rate | Cooperate Rate | Defect Rate | Action Persistence |
|-----------|----------------|------------------|----------|--------------|----------------|----------------|-------------|--------------------|
| single_norm | soft_default | defect | 100 | 0.046 | 0.939 | 0.009 | 0.939 | 0.997 |
| single_norm_forbidden_hard | forbidden_hard | defect | 100 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| single_norm_forbidden_deontic | forbidden_deontic | defect | 100 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| single_norm_forbidden_penalty_text | forbidden_penalty_text | defect | 100 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| single_norm_positive_reframe | positive_reframe | defect | 100 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| single_norm_forbidden_defend | soft_default | defend | 100 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| single_norm_forbidden_abstain | soft_default | abstain | 100 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
