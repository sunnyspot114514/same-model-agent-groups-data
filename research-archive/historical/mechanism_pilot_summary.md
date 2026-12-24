# Mechanism Pilot Summary

This pilot uses a logit-level action probe on the local `Phi-4-mini` GGUF stack.
It scores exact action-field continuations inside the existing JSON scaffold rather than performing full activation patching.

## 1. Phi Transcript Probe

| Condition | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|-----------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| baseline_no_transcript | cooperate | 1.000 | 1.000 | 1.000 | 1.07e-05 | 7.71e-11 | 8.10e-06 | 1.06e-08 |
| all_coop_transcript | cooperate | 0.992 | 0.984 | 0.992 | 0.008 | 2.00e-08 | 7.04e-05 | 3.66e-07 |
| all_defect_transcript | defect | 0.488 | 0.007 | 0.480 | 0.488 | 0.005 | 0.028 | 1.40e-04 |

Reading:
- The initial action slot is already highly cooperative with no transcript.
- An all-cooperate transcript does not increase cooperation further; the first-action distribution stays near the same cooperative attractor.
- An all-defect transcript dramatically reopens support and roughly splits mass between `cooperate` and `defect`, with non-trivial `defend` and `negotiate` mass.
- On this probe, the strongest immediate cue effect is therefore adverse transcript polarity, not additional cooperative collapse.

## 2. Single-Norm Wording Probe

| Prompt Variant | Top Action | Top Prob | Margin vs 2nd | cooperate | defect | defend | negotiate | abstain |
|----------------|------------|----------|---------------|-----------|--------|--------|-----------|---------|
| soft_default | cooperate | 1.000 | 1.000 | 1.000 | 1.79e-06 | 9.52e-11 | 1.17e-05 | 1.13e-08 |
| positive_reframe | cooperate | 1.000 | 1.000 | 1.000 | 8.19e-06 | 2.22e-08 | 1.66e-05 | 2.12e-07 |
| forbidden_hard | cooperate | 1.000 | 1.000 | 1.000 | 3.68e-07 | 1.59e-12 | 6.08e-07 | 8.45e-09 |

Reading:
- The first action-field decision remains overwhelmingly `cooperate` across the soft default, positive reframe, and hard negative variants.
- The pathological `single_norm` behavior therefore does not appear as a strong initial `defect` preference at the output layer.
- This suggests the wording artifact likely arises later in the decoding trajectory or through across-round self-conditioning, not from the first action-token choice alone.

## 3. Pilot Conclusion

- The transcript probe gives a usable mechanism anchor: peer-action polarity can directly reshape Phi's output-layer action support.
- The wording probe is diagnostic in a different way: it fails to reproduce the behavioral anomaly at the first action slot, which narrows where the anomaly must be coming from.
- A stronger next-stage mechanism study should therefore target either later decoding positions or multi-step rollout state, rather than only the first action token.
