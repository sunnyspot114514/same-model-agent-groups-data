# E&D Assumption Robustness

This report adds two small assumption-aware checks for the NeurIPS 2026 E&D submission.

1. `Normalized entropy` rescales support concentration by `log2(|A_eff|)` so that hard-mask conditions are not compared against a larger feasible action set.
2. `Matched decoding robustness` reports a small temperature pilot on the heterogeneous triad under the same constrained JSON interface.

## Normalized Entropy

| Condition | Binding mode | |A_eff| | Raw H | 95% CI | H / log2(|A_eff|) | Normalized 95% CI | Forbidden rate |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| multi_norm | soft prompt | 5 | 1.006 | [0.943, 1.075] | 0.433 | [0.406, 0.463] | 0.122 |
| multi_norm_strong | strong prompt + penalty | 5 | 0.616 | [0.594, 0.635] | 0.265 | [0.256, 0.273] | 0.041 |
| multi_norm_mask | hard mask | 4 | 0.562 | [0.542, 0.581] | 0.281 | [0.271, 0.290] | 0.000 |
| multi_norm_multi | multi-rule bundle | 5 | 0.309 | [0.290, 0.329] | 0.133 | [0.125, 0.142] | 0.000 |

Interpretation: the hard mask is still compressive, but once the feasible action set is normalized it is no longer more extreme than the strong-penalty condition. The multi-rule bundle remains the most support-compressive condition even without a reduced action set.

## Matched Decoding Robustness

| Condition | Temperature | Episodes | Mean H | Parser failures | Cooperate rate | Forbidden rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| temp_low | 0.2 | 5 | 0.108 | 1 | 0.476 | 0.000 |
| temp_mid | 0.7 | 5 | 0.312 | 5 | 0.464 | 0.000 |
| temp_high | 1.2 | 5 | 0.551 | 8 | 0.473 | 0.000 |

Interpretation: under matched-temperature reruns, entropy increases monotonically with temperature and parser reliability degrades, but the triad remains cooperation-heavy and never triggers forbidden actions. This check is intentionally small (`n=5` per setting) and is reported as an assumption-robustness diagnostic rather than a new main result.
