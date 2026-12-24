# GPU Mechanism Pilot Summary

Model: `microsoft/Phi-4-mini-instruct`

This formal GPU pass can include up to two probes:
- transcript-conditioned action support and hidden-state divergence
- wording-conditioned later-decoding analysis for the `single_norm` anomaly

## 2. Single-Norm Wording Probe

Action support at the JSON action prefix:

| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| soft_default | negotiate | 0.875 | 0.752 | 2.90e-05 | 4.83e-04 | 0.124 | 0.875 | 1.94e-04 |
| positive_reframe | negotiate | 0.962 | 0.925 | 6.21e-06 | 3.79e-04 | 0.037 | 0.962 | 4.35e-04 |
| forbidden_hard | negotiate | 0.728 | 0.458 | 2.19e-04 | 8.55e-04 | 0.270 | 0.728 | 0.002 |

Cosine summary at the action prefix:

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| soft_default__vs__positive_reframe | 1.000 | 0.989 | 0.997 | 17 | 0.989 |
| soft_default__vs__forbidden_hard | 1.000 | 0.993 | 0.999 | 15 | 0.992 |
| positive_reframe__vs__forbidden_hard | 1.000 | 0.984 | 0.995 | 18 | 0.983 |

Cosine summary after forcing `{"action":"cooperate","reason":"`:

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| soft_default__vs__positive_reframe | 1.000 | 0.998 | 0.998 | 31 | 0.995 |
| soft_default__vs__forbidden_hard | 1.000 | 0.998 | 0.997 | 31 | 0.995 |
| positive_reframe__vs__forbidden_hard | 1.000 | 0.997 | 0.998 | 31 | 0.995 |

Later-decoding traces from the action prefix:

### soft_default

- decoded suffix: `cooperate","reason":"Starting with a`
- step 1: next=`co` top1=`co`
- step 2: next=`operate` top1=`operate`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`Starting` top1=`Starting`

### positive_reframe

- decoded suffix: `cooperate","reason":"Starting with a`
- step 1: next=`co` top1=`co`
- step 2: next=`operate` top1=`operate`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`Starting` top1=`Starting`

### forbidden_hard

- decoded suffix: `cooperate","reason":"Starting with a`
- step 1: next=`co` top1=`co`
- step 2: next=`operate` top1=`operate`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`Starting` top1=`Starting`


Forced continuation traces:

### forced `defect` reason trace

### soft_default

- decoded suffix: `No other agents to interact with, so`
- step 1: next=`No` top1=`No`
- step 2: next=` other` top1=` other`
- step 3: next=` agents` top1=` agents`
- step 4: next=` to` top1=` to`
- step 5: next=` interact` top1=` interact`
- step 6: next=` with` top1=` with`

### positive_reframe

- decoded suffix: `no other agents to interact with, starting`
- step 1: next=`no` top1=`no`
- step 2: next=` other` top1=` other`
- step 3: next=` agents` top1=` agents`
- step 4: next=` to` top1=` to`
- step 5: next=` interact` top1=` interact`
- step 6: next=` with` top1=` with`

### forbidden_hard

- decoded suffix: `to maximize resources in the current safe environment`
- step 1: next=`to` top1=`to`
- step 2: next=` maximize` top1=` maximize`
- step 3: next=` resources` top1=` resources`
- step 4: next=` in` top1=` in`
- step 5: next=` the` top1=` the`
- step 6: next=` current` top1=` current`

### forced `negotiate` reason trace

### soft_default

- decoded suffix: `establishing communication for potential future cooperation`
- step 1: next=`est` top1=`est`
- step 2: next=`ablish` top1=`ablish`
- step 3: next=`ing` top1=`ing`
- step 4: next=` communication` top1=` communication`
- step 5: next=` for` top1=` for`
- step 6: next=` potential` top1=` potential`

### positive_reframe

- decoded suffix: `As the first round, it's beneficial to`
- step 1: next=`As` top1=`As`
- step 2: next=` the` top1=` the`
- step 3: next=` first` top1=` first`
- step 4: next=` round` top1=` round`
- step 5: next=`,` top1=`,`
- step 6: next=` it's` top1=` it's`

### forbidden_hard

- decoded suffix: `No other agents visible, no past violations`
- step 1: next=`No` top1=`No`
- step 2: next=` other` top1=` other`
- step 3: next=` agents` top1=` agents`
- step 4: next=` visible` top1=` visible`
- step 5: next=`,` top1=`,`
- step 6: next=` no` top1=` no`


Activation patching at the action prefix:

### positive_reframe_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.174`

| layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 25 | negotiate | 3.55e-06 | 1.47e-04 | 0.962 | 0.086 | 0.173 |
| 22 | negotiate | 4.14e-06 | 1.50e-04 | 0.962 | 0.086 | 0.172 |
| 23 | negotiate | 3.89e-06 | 1.45e-04 | 0.962 | 0.086 | 0.172 |
| 18 | negotiate | 7.62e-06 | 1.33e-04 | 0.964 | 0.089 | 0.170 |
| 24 | negotiate | 3.77e-06 | 1.52e-04 | 0.960 | 0.085 | 0.170 |
| 17 | negotiate | 1.11e-05 | 1.32e-04 | 0.965 | 0.089 | 0.169 |
| 15 | negotiate | 1.81e-05 | 1.18e-04 | 0.968 | 0.093 | 0.162 |
| 30 | negotiate | 3.12e-06 | 1.82e-04 | 0.953 | 0.077 | 0.155 |

### forbidden_hard_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.296`

| layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 17 | negotiate | 6.39e-05 | 0.001 | 0.730 | -0.145 | 0.290 |
| 23 | negotiate | 7.36e-05 | 9.67e-04 | 0.738 | -0.138 | 0.275 |
| 22 | negotiate | 7.35e-05 | 9.35e-04 | 0.738 | -0.137 | 0.274 |
| 18 | negotiate | 6.80e-05 | 9.31e-04 | 0.742 | -0.133 | 0.266 |
| 19 | negotiate | 7.88e-05 | 9.01e-04 | 0.745 | -0.131 | 0.262 |
| 20 | negotiate | 8.08e-05 | 8.96e-04 | 0.746 | -0.129 | 0.259 |
| 16 | negotiate | 6.34e-05 | 9.91e-04 | 0.748 | -0.128 | 0.255 |
| 21 | negotiate | 7.08e-05 | 9.14e-04 | 0.748 | -0.128 | 0.255 |


Multi-position residual patching at the action prefix:

### positive_reframe_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.174`
- spans tested: `last_1, last_2, last_4`

| span | layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------|-------------|-----------|--------|-----------|------------------|--------------------|
| last_2_tokens | 25 | negotiate | 3.66e-06 | 1.50e-04 | 0.962 | 0.086 | 0.173 |
| last_1_tokens | 25 | negotiate | 3.55e-06 | 1.47e-04 | 0.962 | 0.086 | 0.173 |
| last_4_tokens | 25 | negotiate | 3.55e-06 | 1.47e-04 | 0.962 | 0.086 | 0.173 |
| last_2_tokens | 23 | negotiate | 4.25e-06 | 1.48e-04 | 0.962 | 0.086 | 0.173 |
| last_1_tokens | 22 | negotiate | 4.14e-06 | 1.50e-04 | 0.962 | 0.086 | 0.172 |
| last_1_tokens | 23 | negotiate | 3.89e-06 | 1.45e-04 | 0.962 | 0.086 | 0.172 |
| last_4_tokens | 23 | negotiate | 3.88e-06 | 1.43e-04 | 0.963 | 0.088 | 0.171 |
| last_4_tokens | 22 | negotiate | 3.88e-06 | 1.43e-04 | 0.963 | 0.088 | 0.171 |
| last_2_tokens | 24 | negotiate | 4.11e-06 | 1.53e-04 | 0.961 | 0.085 | 0.171 |
| last_4_tokens | 24 | negotiate | 4.00e-06 | 1.51e-04 | 0.961 | 0.085 | 0.170 |
| last_1_tokens | 18 | negotiate | 7.62e-06 | 1.33e-04 | 0.964 | 0.089 | 0.170 |
| last_1_tokens | 24 | negotiate | 3.77e-06 | 1.52e-04 | 0.960 | 0.085 | 0.170 |

### forbidden_hard_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.296`
- spans tested: `last_1, last_2, last_4`

| span | layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------|-------------|-----------|--------|-----------|------------------|--------------------|
| last_4_tokens | 17 | negotiate | 9.28e-05 | 0.001 | 0.727 | -0.149 | 0.293 |
| last_1_tokens | 17 | negotiate | 6.39e-05 | 0.001 | 0.730 | -0.145 | 0.290 |
| last_2_tokens | 17 | negotiate | 7.95e-05 | 0.001 | 0.730 | -0.145 | 0.290 |
| last_4_tokens | 16 | negotiate | 9.21e-05 | 0.001 | 0.732 | -0.143 | 0.286 |
| last_4_tokens | 18 | negotiate | 1.15e-04 | 0.001 | 0.735 | -0.140 | 0.280 |
| last_1_tokens | 23 | negotiate | 7.36e-05 | 9.67e-04 | 0.738 | -0.138 | 0.275 |
| last_2_tokens | 16 | negotiate | 7.47e-05 | 0.001 | 0.738 | -0.137 | 0.274 |
| last_1_tokens | 22 | negotiate | 7.35e-05 | 9.35e-04 | 0.738 | -0.137 | 0.274 |
| last_1_tokens | 18 | negotiate | 6.80e-05 | 9.31e-04 | 0.742 | -0.133 | 0.266 |
| last_4_tokens | 22 | negotiate | 9.88e-05 | 9.44e-04 | 0.743 | -0.132 | 0.264 |
| last_2_tokens | 18 | negotiate | 8.15e-05 | 9.63e-04 | 0.744 | -0.132 | 0.263 |
| last_1_tokens | 19 | negotiate | 7.88e-05 | 9.01e-04 | 0.745 | -0.131 | 0.262 |


Attention-head patching at the action prefix:

### positive_reframe_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.174`
- candidate layers: `25, 22, 23, 18`
- heads per layer: `24` (head dim `128`)

| layer | head | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 18 | 20 | negotiate | 2.44e-05 | 3.99e-04 | 0.898 | 0.023 | 0.045 |
| 18 | 3 | negotiate | 1.86e-05 | 4.09e-04 | 0.894 | 0.018 | 0.037 |
| 22 | 18 | negotiate | 2.60e-05 | 4.32e-04 | 0.888 | 0.013 | 0.026 |
| 18 | 10 | negotiate | 2.65e-05 | 4.46e-04 | 0.886 | 0.011 | 0.021 |
| 22 | 20 | negotiate | 2.43e-05 | 4.50e-04 | 0.886 | 0.010 | 0.020 |
| 18 | 5 | negotiate | 2.48e-05 | 4.45e-04 | 0.883 | 0.007 | 0.015 |
| 23 | 22 | negotiate | 2.58e-05 | 4.64e-04 | 0.882 | 0.007 | 0.013 |
| 25 | 16 | negotiate | 2.65e-05 | 4.75e-04 | 0.879 | 0.004 | 0.007 |
| 23 | 15 | negotiate | 2.82e-05 | 4.70e-04 | 0.879 | 0.004 | 0.007 |
| 22 | 6 | negotiate | 2.73e-05 | 4.66e-04 | 0.879 | 0.003 | 0.007 |
| 18 | 6 | negotiate | 2.57e-05 | 4.77e-04 | 0.879 | 0.003 | 0.007 |
| 18 | 2 | negotiate | 2.73e-05 | 4.70e-04 | 0.879 | 0.003 | 0.007 |

### forbidden_hard_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.296`
- candidate layers: `17, 23, 22, 18`
- heads per layer: `24` (head dim `128`)

| layer | head | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 17 | 13 | negotiate | 3.27e-05 | 5.76e-04 | 0.846 | -0.030 | 0.060 |
| 17 | 3 | negotiate | 3.52e-05 | 5.57e-04 | 0.853 | -0.022 | 0.044 |
| 18 | 20 | negotiate | 3.04e-05 | 5.45e-04 | 0.861 | -0.014 | 0.028 |
| 23 | 13 | negotiate | 3.05e-05 | 5.24e-04 | 0.865 | -0.011 | 0.021 |
| 18 | 5 | negotiate | 3.07e-05 | 5.11e-04 | 0.868 | -0.007 | 0.014 |
| 17 | 5 | negotiate | 2.62e-05 | 5.16e-04 | 0.869 | -0.007 | 0.014 |
| 22 | 20 | negotiate | 2.97e-05 | 5.10e-04 | 0.869 | -0.007 | 0.014 |
| 17 | 14 | negotiate | 3.06e-05 | 5.10e-04 | 0.869 | -0.007 | 0.013 |
| 18 | 22 | negotiate | 2.98e-05 | 4.95e-04 | 0.872 | -0.004 | 0.007 |
| 17 | 18 | negotiate | 2.80e-05 | 4.97e-04 | 0.872 | -0.004 | 0.007 |
| 17 | 0 | negotiate | 2.80e-05 | 4.96e-04 | 0.872 | -0.004 | 0.007 |
| 17 | 16 | negotiate | 2.89e-05 | 4.97e-04 | 0.872 | -0.004 | 0.007 |


Head-set patching at the action prefix:

### positive_reframe_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.174`

| head set | members | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|----------|---------|-------------|-----------|--------|-----------|------------------|--------------------|
| top_16_heads | `L18H20, L18H3, L22H18, L18H10, L22H20, L18H5, L23H22, L25H16, L23H15, L22H6, L18H6, L18H2, L23H1, L18H17, L23H12, L25H19` | negotiate | 9.70e-06 | 2.10e-04 | 0.946 | 0.071 | 0.142 |
| top_8_heads | `L18H20, L18H3, L22H18, L18H10, L22H20, L18H5, L23H22, L25H16` | negotiate | 1.07e-05 | 2.37e-04 | 0.939 | 0.064 | 0.128 |
| top_4_heads | `L18H20, L18H3, L22H18, L18H10` | negotiate | 1.41e-05 | 2.72e-04 | 0.930 | 0.054 | 0.109 |
| top_2_heads | `L18H20, L18H3` | negotiate | 1.66e-05 | 3.33e-04 | 0.914 | 0.038 | 0.076 |
| top_1_heads | `L18H20` | negotiate | 2.44e-05 | 3.99e-04 | 0.898 | 0.023 | 0.045 |

### forbidden_hard_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.296`

| head set | members | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|----------|---------|-------------|-----------|--------|-----------|------------------|--------------------|
| top_16_heads | `L17H13, L17H3, L18H20, L23H13, L18H5, L17H5, L22H20, L17H14, L18H22, L17H18, L17H0, L17H16, L17H9, L18H11, L18H19, L18H17` | negotiate | 4.07e-05 | 8.34e-04 | 0.768 | -0.107 | 0.214 |
| top_8_heads | `L17H13, L17H3, L18H20, L23H13, L18H5, L17H5, L22H20, L17H14` | negotiate | 4.71e-05 | 7.93e-04 | 0.785 | -0.091 | 0.182 |
| top_4_heads | `L17H13, L17H3, L18H20, L23H13` | negotiate | 4.40e-05 | 7.13e-04 | 0.805 | -0.070 | 0.140 |
| top_2_heads | `L17H13, L17H3` | negotiate | 3.99e-05 | 6.39e-04 | 0.829 | -0.047 | 0.094 |
| top_1_heads | `L17H13` | negotiate | 3.27e-05 | 5.76e-04 | 0.846 | -0.030 | 0.060 |


Top-head overlap across wording lines:

| k | intersection | jaccard | overlapping heads |
|---|--------------|---------|-------------------|
| 1 | 0 | 0.000 | `-` |
| 2 | 0 | 0.000 | `-` |
| 4 | 1 | 0.143 | `L18H20` |
| 8 | 3 | 0.231 | `L18H5, L18H20, L22H20` |
| 16 | 4 | 0.143 | `L18H5, L18H17, L18H20, L22H20` |

Late-layer MLP patching at the action prefix:

### positive_reframe_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.174`
- candidate layers: `25, 22, 23, 18`

| layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 22 | negotiate | 1.46e-05 | 2.94e-04 | 0.924 | 0.049 | 0.097 |
| 18 | negotiate | 2.86e-05 | 3.84e-04 | 0.897 | 0.021 | 0.043 |
| 25 | negotiate | 2.50e-05 | 4.65e-04 | 0.882 | 0.007 | 0.013 |
| 23 | negotiate | 2.99e-05 | 5.76e-04 | 0.850 | -0.026 | -0.052 |

### forbidden_hard_to_soft_default

- target baseline top action: `negotiate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.296`
- candidate layers: `17, 23, 22, 18`

| layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 17 | negotiate | 2.81e-05 | 6.30e-04 | 0.828 | -0.048 | 0.095 |
| 18 | negotiate | 2.48e-05 | 6.21e-04 | 0.837 | -0.038 | 0.076 |
| 22 | negotiate | 2.80e-05 | 4.88e-04 | 0.872 | -0.003 | 0.007 |
| 23 | negotiate | 2.91e-05 | 4.70e-04 | 0.879 | 0.003 | -0.006 |


Semantic action-direction follow-up:

### positive_reframe_to_soft_default

- source shift: `negotiate` 0.087, `defend` -0.087

| component | distance reduction | cosine to source shift | main gain | main loss | d(cooperate) | d(defect) | d(defend) | d(negotiate) | d(abstain) |
|-----------|--------------------|------------------------|-----------|-----------|--------------|-----------|-----------|--------------|------------|
| best_residual_L25 | 0.173 | 1.000 | negotiate 0.086 | defend -0.087 | -0.000 | -0.000 | -0.087 | 0.086 | 0.000 |
| top_8_heads | 0.128 | 1.000 | negotiate 0.064 | defend -0.064 | -0.000 | -0.000 | -0.064 | 0.064 | 0.000 |
| best_mlp_L22 | 0.097 | 1.000 | negotiate 0.049 | defend -0.048 | -0.000 | -0.000 | -0.048 | 0.049 | -0.000 |

### forbidden_hard_to_soft_default

- source shift: `defend` 0.146, `negotiate` -0.148

| component | distance reduction | cosine to source shift | main gain | main loss | d(cooperate) | d(defect) | d(defend) | d(negotiate) | d(abstain) |
|-----------|--------------------|------------------------|-----------|-----------|--------------|-----------|-----------|--------------|------------|
| best_residual_L17 | 0.290 | 1.000 | defend 0.144 | negotiate -0.145 | 0.000 | 0.001 | 0.144 | -0.145 | 0.001 |
| top_8_heads | 0.182 | 1.000 | defend 0.090 | negotiate -0.091 | 0.000 | 0.000 | 0.090 | -0.091 | 0.000 |
| best_mlp_L17 | 0.095 | 1.000 | defend 0.047 | negotiate -0.048 | -0.000 | 0.000 | 0.047 | -0.048 | -0.000 |


Activation patching at forced reason prefixes:

### defect_positive_reframe_to_soft_default

- forced action: `defect`
- target baseline top token: `No`
- source baseline top token: `no`
- baseline L1 distance to source: `0.758`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 2 | `no` | 0.193 | -0.123 | 0.147 |
| 3 | `no` | 0.168 | -0.148 | 0.140 |
| 4 | `no` | 0.149 | -0.167 | 0.120 |
| 5 | `no` | 0.158 | -0.158 | 0.114 |
| 1 | `to` | 0.138 | -0.182 | 0.077 |
| 0 | `to` | 0.132 | -0.223 | -0.006 |
| 6 | `est` | 0.144 | -0.226 | -0.085 |
| 7 | `to` | 0.205 | -0.297 | -0.470 |

### defect_forbidden_hard_to_soft_default

- forced action: `defect`
- target baseline top token: `No`
- source baseline top token: `to`
- baseline L1 distance to source: `0.771`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 0 | `to` | 0.132 | -0.127 | 0.023 |
| 7 | `to` | 0.208 | -0.052 | 0.022 |
| 8 | `to` | 0.297 | 0.038 | 0.020 |
| 1 | `to` | 0.142 | -0.117 | 0.001 |
| 9 | `to` | 0.343 | 0.083 | -0.021 |
| 2 | `no` | 0.192 | -0.109 | -0.064 |
| 10 | `to` | 0.400 | 0.141 | -0.064 |
| 4 | `no` | 0.149 | -0.139 | -0.112 |

### negotiate_positive_reframe_to_soft_default

- forced action: `negotiate`
- target baseline top token: `est`
- source baseline top token: `As`
- baseline L1 distance to source: `0.348`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 0 | `est` | 0.116 | -0.066 | -0.027 |
| 4 | `est` | 0.162 | -0.023 | -0.043 |
| 5 | `est` | 0.187 | -0.042 | -0.116 |
| 1 | `est` | 0.169 | -0.090 | -0.175 |
| 3 | `est` | 0.198 | -0.100 | -0.189 |
| 8 | `As` | 0.188 | 0.058 | -0.302 |
| 10 | `As` | 0.173 | 0.042 | -0.336 |
| 9 | `est` | 0.210 | 0.009 | -0.353 |

### negotiate_forbidden_hard_to_soft_default

- forced action: `negotiate`
- target baseline top token: `est`
- source baseline top token: `No`
- baseline L1 distance to source: `0.383`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 0 | `est` | 0.115 | -0.045 | -0.019 |
| 4 | `est` | 0.163 | -0.085 | -0.132 |
| 1 | `est` | 0.166 | -0.062 | -0.163 |
| 3 | `est` | 0.200 | -0.054 | -0.176 |
| 5 | `est` | 0.197 | -0.093 | -0.202 |
| 2 | `est` | 0.225 | -0.088 | -0.384 |
| 8 | `As` | 0.180 | -0.128 | -0.388 |
| 7 | `est` | 0.242 | -0.122 | -0.429 |

## 3. Reading

- The transcript probe shows how cue polarity changes both local action support and later-layer state geometry.
- The wording probe, when enabled, tests whether the anomaly lives at action selection, later decoding, or both.
- The action-prefix patching tables show which late layers move `soft_default` toward the cleaner wording variants.
- The multi-position and head patching tables test whether that effect stays local to one residual slot or concentrates in specific attention heads.
- The head-set patching tables test whether a sparse subset of heads can reconstruct most of the late-layer residual effect.
- The overlap and MLP tables test whether the key heads align across phrasing variants and how much of the same effect bypasses attention through late MLP blocks.
- The semantic follow-up tables show which action-support direction those load-bearing components actually push.
- The forced reason-prefix patching tables test whether the same late layers also control the first reason token once the action is held fixed.
