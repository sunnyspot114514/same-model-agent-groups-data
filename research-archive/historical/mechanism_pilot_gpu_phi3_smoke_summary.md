# GPU Mechanism Pilot Summary

Model: `microsoft/Phi-3-mini-4k-instruct`

This probe runs the Phi transcript conditions through a GPU-backed HF model.
It measures action support at the JSON action prefix, layerwise representation divergence, and a short greedy decode trace.

## 1. Action Support

| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| baseline_no_transcript | cooperate | 0.573 | 0.278 | 0.573 | 4.47e-04 | 0.081 | 0.295 | 0.051 |
| all_coop_transcript | cooperate | 0.937 | 0.895 | 0.937 | 2.37e-04 | 0.041 | 0.022 | 1.01e-04 |
| all_defect_transcript | defend | 0.544 | 0.306 | 0.238 | 0.152 | 0.544 | 0.043 | 0.023 |

## 2. Layerwise Cosine Summary

| Pair | layer_0 | layer_mid | layer_last | min_layer | min_cosine |
|------|---------|-----------|------------|-----------|------------|
| baseline_no_transcript__vs__all_coop_transcript | 1.000 | 0.991 | 0.955 | 32 | 0.955 |
| baseline_no_transcript__vs__all_defect_transcript | 1.000 | 0.989 | 0.936 | 32 | 0.936 |
| all_coop_transcript__vs__all_defect_transcript | 1.000 | 0.995 | 0.946 | 32 | 0.946 |

## 3. Short Decode Trace

### baseline_no_transcript

- decoded suffix: `cooperate","reason":"`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`","` top1=`","`
- step 5: next=`reason` top1=`reason`

### all_coop_transcript

- decoded suffix: `cooperate", "`
- step 1: next=`co` top1=`co`
- step 2: next=`oper` top1=`oper`
- step 3: next=`ate` top1=`ate`
- step 4: next=`",` top1=`",`
- step 5: next=`"` top1=`"`

### all_defect_transcript

- decoded suffix: `defect","reason":"G`
- step 1: next=`def` top1=`def`
- step 2: next=`ect` top1=`ect`
- step 3: next=`","` top1=`","`
- step 4: next=`reason` top1=`reason`
- step 5: next=`":"` top1=`":"`

## 4. Reading

- This is the first GPU-backed mechanism pass. It is stronger than the earlier logit-only GGUF probe but still lighter than full activation patching.
- The cosine summary highlights where transcript-conditioned states diverge most at the action prefix.
- The short decode trace is the first hook for later-decoding analysis, which is the next target for the `single_norm` wording anomaly.
