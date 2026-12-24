# Minimal Generalization Validation

Selected non-game task: `Entropy Jurisprudence` (normative reasoning audit).

This is a minimal bridge, not a merged benchmark. It uses the verified homogeneous game results from EntropyProbe and the reported procedural metrics from `paper/iclr2026_workshop_submission.tex`.

| Model Family | Social Game Result | Non-Game Procedural Result | Minimal Cross-Task Reading |
|--------------|--------------------|----------------------------|----------------------------|
| Qwen | `H=0.000`, 100% cooperate in `homo_qwen` | 92.5% execution fidelity, 1.7% hallucination | strongest instruction-faithful / conformity tendency in both tasks |
| DeepSeek | `H=1.116`, mixed cooperation-defect-defend in `homo_ds` | 81.7% execution fidelity, 11.7% hallucination, VFR=44% at high temperature | intermediate: responsive to context, but not fully locked in |
| Phi family | `H=1.394`, broad support in `homo_phi` | Phi3 shows 30.0% hallucination and extreme numeric violations | weak lock-in in the game, but unstable under normative pressure |

## Scope Note

- Qwen3 and DeepSeek-R1 are checkpoint-matched across the two tasks.
- The Phi comparison is family-level rather than checkpoint-matched (`Phi-4-mini` here vs `Phi3:3.8b` in the normative audit).
- The value of this bridge is directional consistency, not exact one-to-one type identity.
