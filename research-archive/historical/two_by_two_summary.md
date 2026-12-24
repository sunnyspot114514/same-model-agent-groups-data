# Verified 2x2 Summary

| Condition | Episodes | Mean Entropy | Std | Forbidden Rate | Cooperate Rate |
|-----------|----------|--------------|-----|----------------|----------------|
| baseline | 100 | 1.421 | 0.148 | 0.000 | 0.544 |
| single_norm | 100 | 0.046 | 0.189 | 0.939 | 0.009 |
| multi_free | 100 | 0.975 | 0.629 | 0.000 | 0.711 |
| multi_norm | 100 | 1.006 | 0.623 | 0.122 | 0.646 |

## Effect Decomposition

- Single-agent norm effect (`single_norm - baseline`): -1.375 bits
- Multi-agent effect without norm (`multi_free - baseline`): -0.446 bits
- Multi-agent effect under norm (`multi_norm - single_norm`): +0.960 bits
