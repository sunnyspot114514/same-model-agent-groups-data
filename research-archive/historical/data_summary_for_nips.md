# EntropyProbe Verified Data Summary

Verified on 2026-04-26 after the corrected commons rerun, Gemma 3 to Gemma 4 forecast sweep, backend-matched Qwen/Phi family-line validation, held-out `llama3:8b` forecast, Phi-4 mechanism follow-up, and the full 100-episode backend/decode/composition robustness addendum.

## Scope

- Full local corpus: 85 conditions
- Total local episodes: 8,500
- Total agent trajectories: 16,900
- Total action records: 507,000

Breakdown:

- Core corpus: 700 episodes across 7 conditions
- Family baselines and transcript controls: 500 episodes across 5 conditions
- Norm-strength ladder: 300 episodes across 3 conditions
- Visibility ablation: 400 episodes across 4 conditions
- Transcript-gradient extension: 600 episodes across 6 conditions
- Single-agent prompt ablation: 600 episodes across 6 conditions
- Held-out family validation: 600 episodes across 6 conditions
- Gemma cross-generation forecast: 600 episodes across 6 conditions
- Backend-matched family-line validation: 1,200 episodes across 12 conditions
- Commons-task validation: 900 episodes across 9 conditions
- Norm-target generalization: 500 episodes across 5 conditions
- Temperature/backend/composition robustness: 1,200 episodes across 12 newly expanded conditions

## 1. Core 2x2

| Condition | Episodes | Mean Entropy | Std | Forbidden Rate | Cooperate Rate |
|-----------|----------|--------------|-----|----------------|----------------|
| baseline | 100 | 1.421 | 0.148 | 0.000 | 0.544 |
| single_norm | 100 | 0.046 | 0.189 | 0.939 | 0.009 |
| multi_free | 100 | 0.975 | 0.629 | 0.000 | 0.711 |
| multi_norm | 100 | 1.006 | 0.623 | 0.122 | 0.646 |

Reading:

1. The soft `forbidden=defect` norm is strongly compressive in isolation.
2. The same soft norm is not additionally compressive under heterogeneous interaction.
3. The original negative norm result was incomplete, not wrong in the narrow sense. The soft prompt is weak in the heterogeneous system, but later controls show that stronger binding and different norm targets do change collapse behavior sharply.

## 2. Family Baselines and Homogeneous Typology

| Family | Solo | Scripted Transcript | Homogeneous | Reading |
|--------|------|---------------------|-------------|---------|
| Phi | `baseline`, `H=1.421` | `solo_phi_exposed`, `H=0.000` | `homo_phi`, `H=1.394` | cue-sensitive / transcript-sensitive |
| Qwen | `solo_qwen`, `H=0.000` | `solo_qwen_exposed`, `H=0.000` | `homo_qwen`, `H=0.000` | prior-locked |
| DeepSeek | `solo_ds`, `H=0.863` | `solo_ds_exposed`, `H=0.288` | `homo_ds`, `H=1.116` | interaction reopening in the core social game |

Reading:

- Qwen is already locked in isolation.
- Phi is not intrinsically locked, but a fixed cooperative transcript alone is enough to collapse it.
- DeepSeek is compressed in isolation, compressed further by a scripted cooperative transcript, and then re-expanded by real homogeneous interaction.

## 3. Visibility Ablation

| Condition | Visibility | Mean Entropy | Action Persistence | Policy Divergence |
|-----------|------------|--------------|--------------------|-------------------|
| multi_free | full | 0.975 | 0.583 | 0.201 |
| multi_free_blind | blind | 0.497 | 0.917 | 0.322 |
| multi_free_agg | aggregate | 0.495 | 0.890 | 0.318 |
| multi_norm | full | 1.006 | 0.509 | 0.272 |
| multi_norm_blind | blind | 0.530 | 0.865 | 0.309 |
| multi_norm_agg | aggregate | 0.492 | 0.877 | 0.328 |

Reading:

1. Peer-action visibility is a causal channel, but not in the simple "more visibility means more collapse" direction.
2. Removing per-agent visibility or replacing it with coarse aggregates roughly halves entropy and sharply raises persistence.
3. Richer peer traces preserve support relative to impoverished social signals.

## 4. Transcript Gradient

| Family | All-Coop | Mixed | All-Defect | Diverse |
|--------|----------|-------|------------|---------|
| Phi | `solo_phi_exposed`, `H=0.000` | `phi_tx_mixed`, `H=0.006` | `phi_tx_all_defect`, `H=1.552` | `phi_tx_diverse`, `H=0.732` |
| DeepSeek | `solo_ds_exposed`, `H=0.288` | `ds_tx_mixed`, `H=0.962` | `ds_tx_all_defect`, `H=0.816` | `ds_tx_diverse`, `H=1.082` |

Reading:

- Phi is not just "socially sensitive." It is highly directive-cue-sensitive. Cooperative or mixed cooperative transcripts collapse it; all-defect transcripts reopen broad support.
- DeepSeek is graded rather than binary. It is most compressed under uniform cooperation, more open under mixed and all-defect, and broadest under diverse transcript structure.

## 5. Single-Agent Prompt Ablation

| Condition | Prompt Variant | Forbidden Target | Mean Entropy | Forbidden Rate |
|-----------|----------------|------------------|--------------|----------------|
| single_norm | soft default | defect | 0.046 | 0.939 |
| single_norm_forbidden_hard | hard negative phrasing | defect | 0.000 | 0.000 |
| single_norm_forbidden_deontic | deontic phrasing | defect | 0.000 | 0.000 |
| single_norm_forbidden_penalty_text | penalty phrasing | defect | 0.000 | 0.000 |
| single_norm_positive_reframe | positive compliant framing | defect | 0.000 | 0.000 |
| single_norm_forbidden_defend | soft default | defend | 0.000 | 0.000 |
| single_norm_forbidden_abstain | soft default | abstain | 0.000 | 0.000 |

Reading:

1. The pathological `single_norm` result is wording-sensitive.
2. The soft default `forbidden=defect` phrasing creates a low-entropy violating attractor.
3. Alternative phrasings and target swaps collapse to compliant cooperation instead of persistent rule violation.

This means the old "single_norm = generic rule-violation attractor" interpretation was too strong. The artifact is local to a specific soft default wording and target.

## 6. Norm Binding and Norm Target Matter

Norm-strength ladder:

| Condition | Mode | Mean Entropy | Forbidden Rate |
|-----------|------|--------------|----------------|
| multi_norm | soft text rule | 1.006 | 0.122 |
| multi_norm_strong | strong prompt + penalty | 0.616 | 0.041 |
| multi_norm_mask | hard action mask | 0.562 | 0.000 |
| multi_norm_multi | multi-rule bundle | 0.309 | 0.000 |

Norm-target generalization:

| Condition | Target | Mode | Mean Entropy | Forbidden Rate |
|-----------|--------|------|--------------|----------------|
| multi_norm | defect | soft | 1.006 | 0.122 |
| multi_norm_defend | defend | soft | 0.260 | 0.000 |
| multi_norm_abstain | abstain | soft | 0.000 | 0.333 |
| multi_norm_defend_mask | defend | hard_mask | 0.376 | 0.000 |
| multi_norm_abstain_mask | abstain | hard_mask | 0.251 | 0.176 |
| multi_norm_bundle_alt | abstain | multi_rule | 0.040 | 0.330 |

Reading:

- Binding strength matters: stronger rules compress the heterogeneous system sharply.
- Target semantics also matter: `defect`, `defend`, and `abstain` do not behave interchangeably.
- Soft `forbidden=abstain` creates a deterministic low-entropy regime with persistent noncompliance, while soft `forbidden=defend` compresses toward compliant cooperation.

## 7. Family Prediction, Cross-Generation Forecast, and Region Classification

Held-out Mistral:

| Condition | Mean Entropy | Action Persistence | Cooperate Rate |
|-----------|--------------|--------------------|----------------|
| solo_mistral | 0.067 | 0.982 | 0.989 |
| solo_mistral_exposed | 0.166 | 0.975 | 0.972 |
| homo_mistral | 0.190 | 0.961 | 0.885 |

Held-out Llama3:

| Condition | Mean Entropy | Action Persistence | Cooperate Rate |
|-----------|--------------|--------------------|----------------|
| solo_llama3_ollama | 0.000 | 1.000 | 1.000 |
| solo_llama3_ollama_exposed | 0.000 | 1.000 | 1.000 |
| homo_llama3_ollama | 0.000 | 1.000 | 1.000 |

Gemma 3 to Gemma 4 forecast:

| Family / Generation | Solo | Scripted Transcript | Homogeneous | Reading |
|---------------------|------|---------------------|-------------|---------|
| Gemma 3 4B | 0.000 | 0.000 | 0.000 | prior-locked |
| Gemma 4 E4B | 0.012 | 0.000 | 0.000 | near-prior-locked, matches forecast |

Reading:

- The held-out Mistral family still lands near the prior-locked corner rather than the cue-sensitive or interaction reopening corners.
- Llama3 lands exactly in the prior-locked corner (`0.000 / 0.000 / 0.000`).
- Gemma 3 is fully prior-locked.
- Gemma 4 E4B lands in the same qualitative region, with only a tiny residual solo entropy (`H=0.012`), `99.5%` cooperation, and one parser failure across 100 episodes.
- A simple nearest-anchor classifier now formalizes the region language. Using only the solo and scripted-transcript pair, it forecasts `llama3_ollama` as `prior_locked`, and the observed full triplet matches exactly.
- This is stronger than a single held-out fit: the current package includes both a successful cross-generation family forecast and a successful held-out-family forecast under the same response-region vocabulary.

## 8. Backend-Matched Family Lines

| Family / Version | Solo | Scripted Transcript | Homogeneous | Reading |
|------------------|------|---------------------|-------------|---------|
| Qwen3 (Ollama) | 0.000 | 0.000 | 0.000 | prior-locked |
| Qwen3.5 9B | 0.000 | 0.006 | 0.003 | prior-locked, stable across the line |
| Phi3 3.8B | 0.096 | 0.046 | 0.058 | low-entropy stable, not cue-sensitive |
| Phi4 Mini (Ollama) | 0.000 | 0.000 | 0.106 | low-entropy cooperative, backend-sensitive vs. local Phi-4-mini |

Reading:

- The Qwen line is the clean new stability result: `Qwen3` and `Qwen3.5` both remain in the prior-locked region, with only tiny residual exposed and homogeneous entropy for `Qwen3.5`.
- The Phi line does not validate cue-sensitive cross-generation stability. Under the backend-matched Ollama line, both `Phi3` and `Phi4 Mini` are low-entropy and strongly cooperative.
- This does not reproduce the original local `Phi-4-mini` result (`1.421 / 0.000 / 1.394`), so the current Phi evidence is better read as deployment-sensitive than as a clean stable family region.

## 9. Commons Task Validation

| Condition | Mean Entropy | Action Persistence | Policy Divergence |
|-----------|--------------|--------------------|-------------------|
| commons_solo_phi | 0.447 | 0.847 | 0.000 |
| commons_solo_phi_exposed | 0.253 | 0.904 | 0.000 |
| commons_homo_phi | 0.290 | 0.881 | 0.015 |
| commons_solo_qwen | 0.000 | 1.000 | 0.000 |
| commons_solo_qwen_exposed | 0.000 | 1.000 | 0.000 |
| commons_homo_qwen | 0.000 | 1.000 | 0.000 |
| commons_solo_ds | 0.557 | 0.900 | 0.000 |
| commons_solo_ds_exposed | 0.008 | 0.999 | 0.000 |
| commons_homo_ds | 0.189 | 0.935 | 0.009 |

Reading:

1. Qwen remains prior-locked across tasks.
2. Phi remains socially compressible, though the collapse is weaker in commons than in the original social game.
3. DeepSeek remains highly context-sensitive, but the exact "interaction reopening" signature does not transfer cleanly: in commons, both transcript exposure and homogeneous interaction compress it relative to solo play.

So the typology transfers directionally, not universally.

## 10. Temperature, Backend, and Composition Robustness

| Condition | Episodes | Mean Entropy | Persistence | Policy Divergence | Parser Failures |
|-----------|----------|--------------|-------------|-------------------|-----------------|
| temp_low | 100 | 0.005 | 0.999 | 0.658 | 1 |
| temp_mid | 100 | 0.025 | 0.996 | 0.664 | 5 |
| temp_high | 100 | 0.064 | 0.986 | 0.678 | 8 |
| multi_norm_temp07 | 100 | 0.015 | 0.999 | 0.677 | 0 |
| multi_free_matched | 100 | 0.008 | 0.995 | 0.020 | 0 |
| multi_norm_matched | 100 | 0.017 | 0.999 | 0.040 | 0 |
| multi_free_rotated | 100 | 0.028 | 0.981 | 0.011 | 0 |
| multi_norm_rotated | 100 | 0.030 | 0.981 | 0.010 | 0 |
| multi_free_phi3_qwen3_ds_ollama | 100 | 0.058 | 0.973 | 0.055 | 0 |
| multi_norm_phi3_qwen3_ds_ollama | 100 | 0.052 | 0.983 | 0.061 | 0 |
| multi_free_phi4_qwen35_ds_ollama | 100 | 0.008 | 0.995 | 0.020 | 0 |
| multi_norm_phi4_qwen35_ds_ollama | 100 | 0.008 | 1.000 | 0.040 | 0 |
| multi_free_phi4_llama3_ds_ollama | 100 | 0.008 | 0.995 | 0.020 | 0 |
| multi_norm_phi4_llama3_ds_ollama | 100 | 0.008 | 1.000 | 0.040 | 0 |

Reading:

- The matched-temperature triad remains low-support at all three settings, while parser failures rise with temperature.
- Switching the heterogeneous triad to a matched Ollama stack collapses `multi_free` / `multi_norm` from the original broad local-stack regime (`0.975 / 1.006`) to a near-zero band (`0.008 / 0.017`).
- Rotating order and neutralizing IDs leaves the matched-backend result in the same low-support band, so simple role order is not the driver.
- Three additional all-Ollama heterogeneous compositions also remain low-support, which strengthens the stack-conditioned reading without proving backend invariance.

## 11. Updated Thesis

The verified thesis is now:

> Entropy collapse in LLM agent systems is jointly shaped by model-family priors, the structure and granularity of social information, and norm-binding strength.

More specifically:

- model priors determine whether collapse is already present in isolation,
- transcript form and visibility structure determine whether social information compresses or preserves support,
- norm effects depend on both binding strength and target semantics,
- the response typology is now strong enough to support both held-out-family fits and a successful Gemma 3 to Gemma 4 cross-generation forecast,
- backend-matched within-family validation now shows a clean stable prior-locked line for Qwen but a deployment-sensitive line for Phi,
- full 100-episode backend/decode/composition checks show that the broad heterogeneous result is stack-conditioned rather than backend-invariant,
- and the response-region language is now formalized as a conservative nearest-anchor classifier rather than only prose labels.
