# README figure sources

| Asset | Source |
| --- | --- |
| `paper-design.png` | Main paper Figure 1, rendered from `design.pdf`. |
| `paper-natural-trajectories.png` | Main paper Figure 2, rendered from `natural_trajectories.pdf`. |
| `paper-replication.png` | Supplement Figure S1, rendered from `replication.pdf`. |
| `paper-benchmark-design.png` | Supplement Figure S2, rendered from `benchmark_design.pdf`. |
| `paper-benchmark-effects.png` | Supplement Figure S3, rendered from `benchmark_effects.pdf`. |
| `unanimity.svg` | Natural-disagreement panels in the original data ZIP, DeepSeek final update, a retrospective view. |
| `logistics.svg` | November 21 rebuttal `primary.csv`, three-agent facts-minus-labels contrasts. |
| `historical.svg` | Released norm-strength, wording, and commons summary CSVs. |

The five PNGs show the original figure artwork from the [paper and supplement](https://openreview.net/forum?id=gnVATygd1o), rasterized for GitHub without redrawing the data. Captions are in the repository README.

To regenerate the three SVGs from the released data, install Matplotlib and run from the repository root:

```sh
python scripts/plot_readme_figures.py
```
