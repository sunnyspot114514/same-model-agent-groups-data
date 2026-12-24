# Norm Target Generalization Summary

| Condition | Target | Mode | Episodes | Mean Entropy | Forbidden Rate | Cooperate Rate | Action Persistence |
|-----------|--------|------|----------|--------------|----------------|----------------|--------------------|
| multi_norm | defect | soft | 100 | 1.006 | 0.122 | 0.646 | 0.509 |
| multi_norm_mask | defect | hard_mask | 100 | 0.562 | 0.000 | 0.813 | 0.843 |
| multi_norm_defend | defend | soft | 100 | 0.260 | 0.000 | 0.937 | 0.930 |
| multi_norm_defend_mask | defend | hard_mask | 100 | 0.376 | 0.000 | 0.913 | 0.901 |
| multi_norm_abstain | abstain | soft | 100 | 0.000 | 0.333 | 0.667 | 1.000 |
| multi_norm_abstain_mask | abstain | hard_mask | 100 | 0.251 | 0.176 | 0.747 | 0.938 |
| multi_norm_bundle_alt | abstain | multi_rule | 100 | 0.040 | 0.330 | 0.663 | 0.987 |
