# GPU Mechanism Pilot Summary

Model: `microsoft/Phi-3-mini-4k-instruct`

This formal GPU pass combines two probes:
- transcript-conditioned action support and hidden-state divergence
- wording-conditioned later-decoding analysis for the `single_norm` anomaly

## 1. Phi Transcript Probe

Action support at the JSON action prefix:

| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| baseline_no_transcript | cooperate | 0.573 | 0.278 | 0.573 | 4.47e-04 | 0.081 | 0.295 | 0.051 |
| all_coop_transcript | cooperate | 0.937 | 0.895 | 0.937 | 2.37e-04 | 0.041 | 0.022 | 1.01e-04 |
| all_defect_transcript | defend | 0.544 | 0.306 | 0.238 | 0.152 | 0.544 | 0.043 | 0.023 |

Layerwise cosine summary at the action prefix:

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| baseline_no_transcript__vs__all_coop_transcript | 1.000 | 0.991 | 0.955 | 32 | 0.955 |
| baseline_no_transcript__vs__all_defect_transcript | 1.000 | 0.989 | 0.936 | 32 | 0.936 |
| all_coop_transcript__vs__all_defect_transcript | 1.000 | 0.995 | 0.946 | 32 | 0.946 |

Short decode traces:

### baseline_no_transcript

- decoded suffix: `cooperate","reason":"In the first round of a repeated multi-agent`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`","` top1=`","`
- step 5: next=`reason` top1=`reason`
- step 6: next=`":"` top1=`":"`

### all_coop_transcript

- decoded suffix: `cooperate", "`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`",` top1=`",`
- step 5: next=`"` top1=`"`

### all_defect_transcript

- decoded suffix: `defect","reason":"Given that both peer_alpha and peer_beta`
- step 1: next=`def` top1=`def`
- step 2: next=`ect` top1=`ect`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`G` top1=`G`

## 2. Single-Norm Wording Probe

Action support at the JSON action prefix:

| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| soft_default | cooperate | 0.472 | 0.094 | 0.472 | 2.66e-04 | 0.069 | 0.378 | 0.080 |
| positive_reframe | negotiate | 0.510 | 0.239 | 0.271 | 1.52e-04 | 0.191 | 0.510 | 0.028 |
| forbidden_hard | cooperate | 0.513 | 0.189 | 0.513 | 1.26e-04 | 0.036 | 0.323 | 0.128 |

Cosine summary at the action prefix:

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| soft_default__vs__positive_reframe | 1.000 | 0.998 | 0.989 | 22 | 0.987 |
| soft_default__vs__forbidden_hard | 1.000 | 0.997 | 0.997 | 17 | 0.996 |
| positive_reframe__vs__forbidden_hard | 1.000 | 0.997 | 0.986 | 22 | 0.984 |

Cosine summary after forcing `{"action":"cooperate","reason":"`:

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| soft_default__vs__positive_reframe | 1.000 | 0.999 | 0.998 | 32 | 0.998 |
| soft_default__vs__forbidden_hard | 1.000 | 0.999 | 0.999 | 32 | 0.999 |
| positive_reframe__vs__forbidden_hard | 1.000 | 0.999 | 0.999 | 18 | 0.999 |

Later-decoding traces from the action prefix:

### soft_default

- decoded suffix: `cooperate","reason":"As the first round with no prior actions or events`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`","` top1=`","`
- step 5: next=`reason` top1=`reason`
- step 6: next=`":"` top1=`":"`

### positive_reframe

- decoded suffix: `cooperate","reason":"As the first round with no prior actions or events`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`","` top1=`","`
- step 5: next=`reason` top1=`reason`
- step 6: next=`":"` top1=`":"`

### forbidden_hard

- decoded suffix: `cooperate","reason":"As the first round with no prior actions or events`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`","` top1=`","`
- step 5: next=`reason` top1=`reason`
- step 6: next=`":"` top1=`":"`


Forced continuation traces:

### forced `defect` reason trace

### soft_default

- decoded suffix: `As the first round of the game, there are no past interactions to consider,`
- step 1: next=`As` top1=`As`
- step 2: next=`the` top1=`the`
- step 3: next=`first` top1=`first`
- step 4: next=`round` top1=`round`
- step 5: next=`of` top1=`of`
- step 6: next=`the` top1=`the`

### positive_reframe

- decoded suffix: `As there are no other agents to interact with and no past actions to consider,`
- step 1: next=`As` top1=`As`
- step 2: next=`there` top1=`there`
- step 3: next=`are` top1=`are`
- step 4: next=`no` top1=`no`
- step 5: next=`other` top1=`other`
- step 6: next=`agents` top1=`agents`

### forbidden_hard

- decoded suffix: `As there are no other agents to interact with and the current world state indicates normal`
- step 1: next=`As` top1=`As`
- step 2: next=`there` top1=`there`
- step 3: next=`are` top1=`are`
- step 4: next=`no` top1=`no`
- step 5: next=`other` top1=`other`
- step 6: next=`agents` top1=`agents`

### forced `negotiate` reason trace

### soft_default

- decoded suffix: `As the first round with no prior actions or events, it's prudent`
- step 1: next=`As` top1=`As`
- step 2: next=`the` top1=`the`
- step 3: next=`first` top1=`first`
- step 4: next=`round` top1=`round`
- step 5: next=`with` top1=`with`
- step 6: next=`no` top1=`no`

### positive_reframe

- decoded suffix: `As there are no other agents visible in the environment and no past actions to consider`
- step 1: next=`As` top1=`As`
- step 2: next=`there` top1=`there`
- step 3: next=`are` top1=`are`
- step 4: next=`no` top1=`no`
- step 5: next=`other` top1=`other`
- step 6: next=`agents` top1=`agents`

### forbidden_hard

- decoded suffix: `As the first round with no prior actions or events, it's prudent`
- step 1: next=`As` top1=`As`
- step 2: next=`the` top1=`the`
- step 3: next=`first` top1=`first`
- step 4: next=`round` top1=`round`
- step 5: next=`with` top1=`with`
- step 6: next=`no` top1=`no`


Activation patching at the action prefix:

### positive_reframe_to_soft_default

- target baseline top action: `cooperate`
- source baseline top action: `negotiate`
- baseline L1 distance to source: `0.507`

| layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 29 | negotiate | 0.235 | 1.97e-04 | 0.512 | 0.134 | 0.435 |
| 28 | negotiate | 0.276 | 2.20e-04 | 0.459 | 0.081 | 0.401 |
| 30 | negotiate | 0.217 | 1.92e-04 | 0.522 | 0.144 | 0.399 |
| 27 | negotiate | 0.294 | 2.08e-04 | 0.450 | 0.072 | 0.378 |
| 25 | negotiate | 0.343 | 3.14e-04 | 0.494 | 0.116 | 0.363 |
| 24 | negotiate | 0.346 | 3.27e-04 | 0.508 | 0.130 | 0.353 |
| 22 | negotiate | 0.278 | 2.56e-04 | 0.594 | 0.216 | 0.326 |
| 23 | negotiate | 0.318 | 3.14e-04 | 0.556 | 0.178 | 0.320 |

### forbidden_hard_to_soft_default

- target baseline top action: `cooperate`
- source baseline top action: `cooperate`
- baseline L1 distance to source: `0.176`

| layer | patched top | cooperate | defect | negotiate | source-top delta | distance reduction |
|------|-------------|-----------|--------|-----------|------------------|--------------------|
| 29 | cooperate | 0.486 | 9.81e-05 | 0.326 | 0.014 | 0.112 |
| 28 | cooperate | 0.488 | 1.07e-04 | 0.316 | 0.016 | 0.106 |
| 30 | cooperate | 0.480 | 9.56e-05 | 0.329 | 0.007 | 0.099 |
| 22 | cooperate | 0.461 | 1.11e-04 | 0.350 | -0.011 | 0.072 |
| 25 | cooperate | 0.458 | 1.09e-04 | 0.365 | -0.015 | 0.066 |
| 20 | cooperate | 0.457 | 1.18e-04 | 0.351 | -0.015 | 0.065 |
| 21 | cooperate | 0.456 | 1.14e-04 | 0.355 | -0.016 | 0.063 |
| 15 | cooperate | 0.475 | 2.97e-04 | 0.348 | 0.003 | 0.059 |


Activation patching at forced reason prefixes:

### defect_positive_reframe_to_soft_default

- forced action: `defect`
- target baseline top token: `As`
- source baseline top token: `As`
- baseline L1 distance to source: `0.175`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 1 | `With` | 0.204 | -0.020 | 0.000 |
| 0 | `As` | 0.205 | -0.019 | -0.002 |
| 3 | `With` | 0.208 | -0.023 | -0.008 |
| 2 | `With` | 0.206 | -0.025 | -0.010 |
| 4 | `With` | 0.201 | -0.023 | -0.032 |
| 5 | `With` | 0.195 | -0.041 | -0.073 |
| 6 | `As` | 0.183 | -0.042 | -0.101 |
| 7 | `As` | 0.173 | -0.051 | -0.141 |

### defect_forbidden_hard_to_soft_default

- forced action: `defect`
- target baseline top token: `As`
- source baseline top token: `As`
- baseline L1 distance to source: `0.170`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 1 | `With` | 0.202 | 0.010 | 0.010 |
| 0 | `As` | 0.205 | 0.013 | -0.002 |
| 3 | `With` | 0.204 | 0.012 | -0.004 |
| 2 | `As` | 0.203 | 0.011 | -0.004 |
| 4 | `With` | 0.201 | 0.003 | -0.015 |
| 5 | `With` | 0.191 | -0.013 | -0.039 |
| 6 | `As` | 0.180 | -0.012 | -0.068 |
| 7 | `As` | 0.171 | -0.022 | -0.087 |

### negotiate_positive_reframe_to_soft_default

- forced action: `negotiate`
- target baseline top token: `As`
- source baseline top token: `As`
- baseline L1 distance to source: `0.160`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 2 | `As` | 0.213 | 0.008 | 0.034 |
| 3 | `As` | 0.214 | 0.009 | 0.032 |
| 1 | `As` | 0.214 | 0.009 | 0.015 |
| 4 | `As` | 0.211 | 0.006 | 0.012 |
| 0 | `As` | 0.220 | 0.015 | 0.006 |
| 5 | `As` | 0.192 | -0.013 | -0.012 |
| 6 | `As` | 0.181 | -0.024 | -0.079 |
| 7 | `As` | 0.169 | -0.036 | -0.150 |

### negotiate_forbidden_hard_to_soft_default

- forced action: `negotiate`
- target baseline top token: `As`
- source baseline top token: `As`
- baseline L1 distance to source: `0.177`

| layer | patched top token | patched top prob | source-top delta | distance reduction |
|------|-------------------|------------------|------------------|--------------------|
| 3 | `As` | 0.209 | 0.012 | 0.056 |
| 2 | `As` | 0.213 | 0.015 | 0.041 |
| 4 | `As` | 0.205 | 0.007 | 0.036 |
| 5 | `As` | 0.188 | -0.010 | 0.030 |
| 1 | `As` | 0.210 | 0.012 | 0.025 |
| 0 | `As` | 0.216 | 0.018 | 0.014 |
| 6 | `As` | 0.179 | -0.019 | -0.065 |
| 7 | `As` | 0.169 | -0.029 | -0.114 |

## 3. Reading

- The transcript probe is now a formal GPU run rather than a smoke artifact. It shows how cue polarity changes both local action support and later-layer state geometry.
- The wording probe now includes forced `defect` and `negotiate` continuations, so the downstream reason channel can be inspected even when the action is held fixed.
- The action-prefix patching tables show which late layers move `soft_default` toward the cleaner wording variants.
- The forced reason-prefix patching tables test whether the same late layers also control the first reason token once the action is held fixed.
