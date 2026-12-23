# Same-Model Agent Groups | 同模型智能体小组

Analysis data for AAMAS 2027 submission #1714, [Shared Tendencies, Peer Effects, and Correctness in Same-Model LLM Agent Groups](https://openreview.net/forum?id=gnVATygd1o).

Does agreement between agents using the same model count as independent corroboration? The study separates agreement without peer information, additional agreement after peer exposure, and answer correctness.

## Data

- `aamas2027_core/`: five-action experiment, with episode summaries, condition cells, and contrasts.
- `aamas2027_v2/`: assigned-divergence replication and the earlier MMLU-Pro study (panel records, voting, and analysis).
- `aamas2027_v3/`: prospective MMLU-Pro natural-disagreement study (panel records, voting, and analysis).

The 16 CSVs are byte-for-byte exports from the submitted supplement. The ZIP contains a SHA-256 manifest. This is a **data-only subset**, not the full reproducibility package or a recorder for new model calls. Rows may represent different arms or time points of the same group or question; row counts are not independent sample sizes. The ZIP excludes provider logs, raw prompts and answers, credentials, model weights, and benchmark question text. MMLU-Pro question IDs and categories refer to [the source benchmark](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro); results are not official MMLU-Pro scores.

Additional exploratory and rebuttal data are available under [Supplementary experiments](supplementary-experiments/README.md). These exports are separate from the original 16 tables.

## 中文

这份数据来自 AAMAS 2027 #1714 的投稿补充包，对应论文对三件事的区分：不看同伴时的一致性、看到同伴决策后新增的一致性，以及答案正确率。

压缩包包含三组实验的 16 张原始分析 CSV，以及逐文件 SHA-256。它是实验数据子集，不是完整复现包。不同实验条件和时间点可能重复记录同一题或同一小组，不能把 CSV 行数当成独立样本数。没有公开原始提示词、模型完整回答、运行日志、密钥、权重或题目文本。

另有[脱敏补充实验数据](supplementary-experiments/README.md)，包含历史规范和公共资源任务，以及 11 月 21 日答辩补充实验。
