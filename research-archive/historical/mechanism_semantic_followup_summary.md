# Mechanism Semantic Follow-Up Summary

This report summarizes which action-support direction the main Phi-4 wording components actually push.

## positive_reframe_to_soft_default

- source shift: `negotiate` 0.087, `defend` -0.087

| component | distance reduction | cosine to source shift | main gain | main loss | d(cooperate) | d(defend) | d(negotiate) |
|-----------|--------------------|------------------------|-----------|-----------|--------------|-----------|--------------|
| best_residual_L25 | 0.173 | 1.000 | negotiate 0.086 | defend -0.087 | -0.000 | -0.087 | 0.086 |
| top_8_heads | 0.128 | 1.000 | negotiate 0.064 | defend -0.064 | -0.000 | -0.064 | 0.064 |
| best_mlp_L22 | 0.097 | 1.000 | negotiate 0.049 | defend -0.048 | -0.000 | -0.048 | 0.049 |

## forbidden_hard_to_soft_default

- source shift: `defend` 0.146, `negotiate` -0.148

| component | distance reduction | cosine to source shift | main gain | main loss | d(cooperate) | d(defend) | d(negotiate) |
|-----------|--------------------|------------------------|-----------|-----------|--------------|-----------|--------------|
| best_residual_L17 | 0.290 | 1.000 | defend 0.144 | negotiate -0.145 | 0.000 | 0.144 | -0.145 |
| top_8_heads | 0.182 | 1.000 | defend 0.090 | negotiate -0.091 | 0.000 | 0.090 | -0.091 |
| best_mlp_L17 | 0.095 | 1.000 | defend 0.047 | negotiate -0.048 | -0.000 | 0.047 | -0.048 |

