# Same-Model Agent Groups

[🇺🇸 English](README.md) | [🇨🇳 中文说明](README.zh-CN.md)

**AAMAS 2027 Findings · #1714** · [Paper & reviews](https://openreview.net/forum?id=gnVATygd1o) · [Original data ZIP](aamas-1714-analysis-data-v1.zip) · [Supplementary data](supplementary-experiments/README.md)

**If three agents agree, do we have three pieces of evidence, or one tendency repeated three times?** This study separates agreement without peer information, additional agreement after peer exposure, and correctness against a reference answer.

## Paper results

### 1. Separate shared tendencies from peer effects

![Paper Figure 1. Independent, live and replay observation regimes](figures/paper-design.png)

*Paper Figure 1.* Independent agents receive only their own history; live agents see earlier decisions from their current peers; replay agents see recorded peer decisions with no return path to the donors. Only prior-round labels travel along the edges.

In the five-action setup, Opus 4.6 was a clear case with room to move. The original divergent-history sample went from **43.3% independent to 96.7% live** late agreement (replay: 96.7%). A separate 60-block replication went from **40.3% to 89.7%** (replay: 90.0%; paired live-minus-independent effect **+49.4 pp**, 95% interval **[41.9, 56.4]**). This is agreement, not a correctness result. Other tested cells were often already near ceiling.

![Paper Supplement Figure S1. Opus 4.6 original and replication trajectories](figures/paper-replication.png)

*Paper Supplement Figure S1.* Original and follow-up samples have 20 and 60 matched blocks respectively. Follow-up bands are pointwise.

### 2. Agreement rises, but accuracy need not

![Paper Figure 2. Agreement and accuracy trajectories for GLM and DeepSeek](figures/paper-natural-trajectories.png)

*Paper Figure 2.* In the natural-disagreement study, agreement rose even in the independent arm. The primary comparison is the **final live-minus-independent difference**, not the rise from the initial sample.

| Model | Selected questions | Agreement Δ [95% interval] | Accuracy Δ [95% interval] | Wrong unanimity: independent → live |
| --- | ---: | ---: | ---: | ---: |
| GLM-5.3-Flash | 100 | +12.0 pp [4.0, 20.0] | +5.0 pp [−1.3, 11.3] | 11 → 19 |
| DeepSeek V4.1 Flash | 100 | +13.7 pp [5.0, 22.0] | 0.0 pp [−6.3, 6.0] | 21 → 31 |

*Paper Table 3 and endpoint counts.* The planned agreement tests pass Holm correction (GLM **.045**, DeepSeek **.027**); neither accuracy test does. GLM remains directionally positive but loses adjusted significance in post-hoc missing-answer checks. Wrong unanimity is descriptive. The GLM and DeepSeek samples were selected separately; this is a within-deployment comparison, not a model ranking.

<details>
<summary>Earlier fixed-set MMLU-Pro benchmark (Paper Supplement Figures S2–S3)</summary>

![Paper Supplement Figure S2. Shared starts and matched comparison](figures/paper-benchmark-design.png)

![Paper Supplement Figure S3. Live-minus-independent benchmark contrasts](figures/paper-benchmark-effects.png)

The earlier fixed-set benchmark is distinct from the selected natural-disagreement study. None of its eight primary agreement/accuracy tests passed Holm correction at .05. The plotted intervals are marginal; an individual bar excluding zero does not settle the corrected test. These are experimental results on [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) items, not official leaderboard scores.

</details>

## Archive findings

These analyses add context to the paper. The historical pilots, retrospective analysis of existing paper data, and new rebuttal tasks are not pooled with the paper’s primary sample.

### A. A unanimity gate accepts more errors too

![Unanimity admits 20 correct and 21 wrong independent answers versus 30 correct and 31 wrong live answers; both directions of answer change increase](figures/unanimity.svg)

On the **same 100 initially split DeepSeek questions** as Figure 2, a retrospective rule accepting only unanimous answers would accept **41** independent answers versus **61** live answers. Ten more correct answers and ten more wrong answers pass on net. Accuracy among accepted answers moves from **48.8% to 49.2%**. At the agent-answer level, live interaction changes more wrong answers to correct (**46 → 62**) and more correct answers to wrong (**47 → 63**); each arm finishes at **137/300 correct**. These are descriptive counts from the paper’s released panels, **not** the separate 120-question-per-model November batch.

### B. Sharing facts improves payoff in the logistics task

![Facts minus labels: DeepSeek +3.79, GLM +2.56, and MiniMax +2.14 net payoff points](figures/logistics.svg)

In the **November 21 rebuttal** logistics task, sharing verifiable facts rather than only proposal labels increased mean team payoff by **+3.79** (DeepSeek), **+2.56** (GLM), and **+2.14** (MiniMax) net points. Each model’s primary comparison uses the same **48 three-agent worlds**; all three Holm-adjusted p-values were below .001 in the nine-test family. The export has 240 world × roster/design cases, not 240 distinct worlds. The five-agent and mixed-roster analyses reuse a 24-world subset. This is a result for this scored logistics task, not a claim that discussion or voting generally reduces accuracy.

The [rebuttal tables](supplementary-experiments/rebuttal-20261121/) also preserve the public-reason and feedback contrasts and the separate GLM identity/channel ablation. All nine primary **point estimates** were independently recomputed from the released derived outcomes; that verification did not rerun models, rescore raw outputs, or recheck p-values and intervals.

### C. Norm wording can concentrate behavior

![Historical norm and commons pilots: cooperation, forbidden actions, and action entropy by condition](figures/historical.svg)

In the 100-episode-per-condition historical pilot, recorded cooperation rose from **64.6% to 92.1%** across soft, strong, hard-mask and multi-rule settings; mean action entropy fell from **1.006 to 0.309 bits**. In the single-agent Phi-4-mini wording pilot, the default condition recorded **0.9%** cooperation, compared with **100%** under each of four alternative phrasings for the same forbidden action. Qwen also recorded **100%** cooperation in all three commons conditions, including solo.

Hard masks change which actions can be taken, and the multi-rule condition changes the rules; this is not a pure dose-response curve. The commons pilot tests a change in task framing, not whether sustained cooperation harms resource welfare. These data show behavioral concentration, not intentional over-compliance or goal sabotage.

## Data & figure provenance

| Material | Contents |
| --- | --- |
| [Original submission supplement](aamas-1714-analysis-data-v1.zip) | 16 unchanged analysis CSVs and SHA-256 manifest. Three blocks: five-action core, assigned-divergence replication / fixed-set benchmark, and natural-disagreement benchmark. |
| [Additional release](supplementary-experiments/README.md) | 17 de-identified files: historical summaries and action sequences, paired question/world outcomes, and rebuttal contrasts. Its own checksum manifest is separate. |
| [Figure sources](figures/README.md), [Python plot script](scripts/plot_readme_figures.py) | Five figures reused from the paper or official supplement; three new plots generated from the released tables. |

Rows can repeat a question, world, group, or agent across arms and time points. These are data releases, not an end-to-end reproduction package. The additional release omits raw prompts, full answers and reasoning, benchmark text and original item IDs, raw provider logs, SQLite, credentials, and weights.

## Extended research archive

The [research archive](research-archive/README.md) provides original prospective plans, experiment design and runtime code, historical pilot reports, numerical tables, rebuttal implementations, tests and reproduction documentation. This incremental release is separate from the original data supplement and is not yet an independently verified end-to-end reproduction package.
