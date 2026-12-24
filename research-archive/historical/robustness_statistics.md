# Robustness Statistics

## Bootstrap 95% CI for Mean Episode Entropy

| Experiment | Episodes | Mean | 95% CI |
|------------|----------|------|---------|
| baseline | 100 | 1.421 | [1.391, 1.449] |
| single_norm | 100 | 0.046 | [0.013, 0.084] |
| multi_free | 100 | 0.975 | [0.923, 1.022] |
| multi_norm | 100 | 1.006 | [0.943, 1.075] |
| solo_qwen | 100 | 0.000 | [0.000, 0.000] |
| solo_qwen_exposed | 100 | 0.000 | [0.000, 0.000] |
| homo_qwen | 100 | 0.000 | [0.000, 0.000] |
| solo_ds | 100 | 0.863 | [0.790, 0.933] |
| solo_ds_exposed | 100 | 0.288 | [0.211, 0.372] |
| homo_ds | 100 | 1.116 | [1.041, 1.188] |
| solo_phi_exposed | 100 | 0.000 | [0.000, 0.000] |
| homo_phi | 100 | 1.394 | [1.359, 1.428] |
| multi_norm_strong | 100 | 0.616 | [0.594, 0.635] |
| multi_norm_mask | 100 | 0.562 | [0.542, 0.581] |
| multi_norm_multi | 100 | 0.309 | [0.290, 0.329] |

## Permutation Tests on Episode-Level Mean Entropy

| Contrast | Left Mean | Right Mean | Delta | p-value |
|----------|-----------|------------|-------|---------|
| single-agent norm effect | 1.421 | 0.046 | -1.375 | 0.0002 |
| social exposure effect | 1.421 | 0.975 | -0.446 | 0.0002 |
| soft norm effect under interaction | 0.975 | 1.006 | +0.031 | 0.4639 |
| scripted transcript effect on Phi | 1.421 | 0.000 | -1.421 | 0.0002 |
| scripted transcript effect on Qwen | 0.000 | 0.000 | +0.000 | 1.0000 |
| isolated vs homogeneous Qwen | 0.000 | 0.000 | +0.000 | 1.0000 |
| scripted transcript effect on DeepSeek | 0.863 | 0.288 | -0.575 | 0.0002 |
| isolated vs homogeneous DeepSeek | 0.863 | 1.116 | +0.253 | 0.0002 |
| soft norm vs hard mask | 1.006 | 0.562 | -0.444 | 0.0002 |
| soft norm vs strong penalty | 1.006 | 0.616 | -0.390 | 0.0002 |
| soft norm vs multi-rule bundle | 1.006 | 0.309 | -0.696 | 0.0002 |

## Beyond Entropy

| Experiment | Transition Entropy | Action Persistence | Policy Divergence | Episode Diversity |
|------------|--------------------|--------------------|-------------------|-------------------|
| baseline | 2.338 | 0.201 | 0.000 | 0.018 |
| single_norm | 0.053 | 0.997 | 0.000 | 0.078 |
| multi_free | 1.727 | 0.583 | 0.201 | 0.022 |
| multi_norm | 1.720 | 0.509 | 0.272 | 0.066 |
| solo_qwen | 0.000 | 1.000 | 0.000 | 0.000 |
| solo_qwen_exposed | 0.000 | 1.000 | 0.000 | 0.000 |
| homo_qwen | 0.000 | 1.000 | 0.000 | 0.000 |
| solo_ds | 1.275 | 0.891 | 0.000 | 0.098 |
| solo_ds_exposed | 0.422 | 0.959 | 0.000 | 0.056 |
| homo_ds | 2.034 | 0.614 | 0.025 | 0.058 |
| solo_phi_exposed | 0.000 | 1.000 | 0.000 | 0.000 |
| homo_phi | 2.341 | 0.217 | 0.064 | 0.011 |
| multi_norm_strong | 1.031 | 0.798 | 0.400 | 0.011 |
| multi_norm_mask | 0.966 | 0.843 | 0.248 | 0.011 |
| multi_norm_multi | 0.554 | 0.914 | 0.089 | 0.007 |

## Robustness Scope

- Seed variation is already built into every batch via episode-specific seeds (`42 + episode_id`).
- Decoding robustness currently uses the verified temperature pilot (`temp_low`, `temp_mid`, `temp_high`).
- The contrast table focuses on episode-level means to avoid overcounting within-episode agents.
