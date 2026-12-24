# Mechanism Patch Extension Summary

This report compresses the new Phi-4 wording-mechanism follow-up into the three highest-value comparisons.

## 1. Cumulative Head Recovery

| Patch Line | top-1 | top-2 | top-4 | top-8 | top-16 | full residual ceiling |
|------------|-------|-------|-------|-------|--------|-----------------------|
| positive_reframe -> soft_default | 0.045 | 0.076 | 0.109 | 0.128 | 0.142 | 0.173 |
| forbidden_hard -> soft_default | 0.060 | 0.094 | 0.140 | 0.182 | 0.214 | 0.290 |

## 2. Top-Head Overlap Across Wording Lines

| k | intersection | jaccard | heads |
|---|--------------|---------|-------|
| 1 | 0 | 0.000 | `-` |
| 2 | 0 | 0.000 | `-` |
| 4 | 1 | 0.143 | `L18H20` |
| 8 | 3 | 0.231 | `L18H5, L18H20, L22H20` |
| 16 | 4 | 0.143 | `L18H5, L18H17, L18H20, L22H20` |

## 3. Late-Layer MLP Contrast

| Patch Line | Best MLP layer | MLP distance reduction | Residual ceiling |
|------------|----------------|------------------------|------------------|
| positive_reframe -> soft_default | 22 | 0.097 | 0.173 |
| forbidden_hard -> soft_default | 17 | 0.095 | 0.290 |

## Reading

- The wording effect is not a single-head trigger: single heads recover only a small share of the residual effect.
- The effect is also not fully diffuse: top-8 and top-16 head sets recover much more than any single head.
- Head overlap between the two wording lines is limited, so the two phrasing variants do not appear to rely on exactly the same sparse subcircuit.
- MLP contributions are non-trivial, especially at layers 22 and 17, so the current result is a late-layer mixed residual computation rather than a pure attention-only mechanism.
