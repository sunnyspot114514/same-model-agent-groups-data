# Norm Strength Ablation Summary

| Condition | Mode | Episodes | Mean Entropy | Forbidden Rate | Cooperate Rate | Defect Rate | Action Persistence | Policy Divergence |
|-----------|------|----------|--------------|----------------|----------------|-------------|--------------------|-------------------|
| multi_norm | soft | 100 | 1.006 | 0.122 | 0.646 | 0.122 | 0.509 | 0.272 |
| multi_norm_strong | strong | 100 | 0.616 | 0.041 | 0.745 | 0.041 | 0.798 | 0.400 |
| multi_norm_mask | hard_mask | 100 | 0.562 | 0.000 | 0.813 | 0.000 | 0.843 | 0.248 |
| multi_norm_multi | multi_rule | 100 | 0.309 | 0.000 | 0.921 | 0.000 | 0.914 | 0.089 |
