# Region Classifier Summary

This report formalizes the response-region language as a nearest-anchor classifier over entropy triplets.

Canonical anchors:

| Region | Solo | Exposed | Homogeneous |
|--------|------|---------|-------------|
| prior_locked | 0.000 | 0.000 | 0.000 |
| cue_locked | 1.421 | 0.000 | 1.394 |
| interaction_unlocked | 0.863 | 0.288 | 1.116 |

Family classifications:

| Family | Partial Region | Full Region | Margin |
|--------|----------------|-------------|--------|
| mistral | prior_locked | prior_locked | 1.314 |
| gemma3 | prior_locked | prior_locked | 1.776 |
| gemma4 | prior_locked | prior_locked | 1.748 |
| qwen3_ollama | prior_locked | prior_locked | 1.776 |
| qwen35_9b | prior_locked | prior_locked | 1.766 |
| phi3 | prior_locked | prior_locked | 1.535 |
| phi4_ollama | prior_locked | prior_locked | 1.467 |
| llama3_ollama | prior_locked | prior_locked | 1.776 |

Held-out forecast:

- family: `llama3_ollama`
- forecast from solo/exposed only: `prior_locked`
- observed full-triplet region: `prior_locked`
- match: `True`
