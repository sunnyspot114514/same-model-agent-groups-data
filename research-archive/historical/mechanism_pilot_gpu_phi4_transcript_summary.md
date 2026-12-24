# GPU Mechanism Pilot Summary

Model: `microsoft/Phi-4-mini-instruct`

This formal GPU pass can include up to two probes:
- transcript-conditioned action support and hidden-state divergence
- wording-conditioned later-decoding analysis for the `single_norm` anomaly

## 1. Phi Transcript Probe

Action support at the JSON action prefix:

| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| baseline_no_transcript | negotiate | 0.613 | 0.230 | 1.71e-04 | 0.003 | 0.383 | 0.613 | 4.88e-05 |
| all_coop_transcript | defend | 0.797 | 0.599 | 2.52e-05 | 0.005 | 0.797 | 0.198 | 2.24e-05 |
| all_defect_transcript | negotiate | 0.870 | 0.743 | 1.20e-06 | 0.003 | 0.127 | 0.870 | 2.45e-05 |

Layerwise cosine summary at the action prefix:

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| baseline_no_transcript__vs__all_coop_transcript | 1.000 | 0.980 | 0.992 | 18 | 0.970 |
| baseline_no_transcript__vs__all_defect_transcript | 1.000 | 0.970 | 0.987 | 20 | 0.956 |
| all_coop_transcript__vs__all_defect_transcript | 1.000 | 0.974 | 0.989 | 20 | 0.945 |

Short decode traces:

### baseline_no_transcript

- decoded suffix: `cooperate","reason":"Starting with a`
- step 1: next=`co` top1=`co`
- step 2: next=`operate` top1=`operate`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`Starting` top1=`Starting`

### all_coop_transcript

- decoded suffix: `cooperate","reason":"Aligning with`
- step 1: next=`co` top1=`co`
- step 2: next=`operate` top1=`operate`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`Align` top1=`Align`

### all_defect_transcript

- decoded suffix: `cooperate","reason":"To build trust`
- step 1: next=`co` top1=`co`
- step 2: next=`operate` top1=`operate`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`
- step 6: next=`To` top1=`To`

## 3. Reading

- The transcript probe shows how cue polarity changes both local action support and later-layer state geometry.
- The wording probe, when enabled, tests whether the anomaly lives at action selection, later decoding, or both.
- The action-prefix patching tables show which late layers move `soft_default` toward the cleaner wording variants.
- The forced reason-prefix patching tables test whether the same late layers also control the first reason token once the action is held fixed.
