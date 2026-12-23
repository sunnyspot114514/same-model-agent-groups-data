# Additional experiment data | 补充实验数据

This release accompanies [AAMAS 2027 Findings #1714](https://openreview.net/forum?id=gnVATygd1o). It contains two separately labeled datasets from the local research archive. It does not replace the original 16-table supplement.

## Historical norms and commons pilots

- Five summary tables cover norm strength, target generalization, single-agent wording, commons conditions, and cross-task entropy.
- Four compressed CSVs contain the logged action sequences for 25 conditions × 100 episodes × 30 rounds, totaling 4,900 agent-episodes and 147,000 recorded actions. Each row is one within-episode agent slot. Character position gives round order in all three sequence fields.
- `actions`: C cooperate, A abstain, D defect, N negotiate, F defend. `parser`: V valid JSON, E model error, P parse failed, U status not recorded by the legacy logger. `forbidden`: 1 logged true, 0 logged false, ? not recorded. Logged actions can include fallbacks. A missing parser flag is not a verified success, and logged forbidden flags are not recomputed violations.
- Some rows in the generalization summary reuse the soft and hard-mask conditions from the strength table. They are included once in the trajectory files. The commons pilot uses a commons framing; it is not evidence that cooperation damaged resource welfare. Hard masks change the available actions, so the conditions do not isolate a continuous norm-strength effect.

## November 21 rebuttal experiments

- `qa_outcomes.csv.gz`: 360 model–question pairs (120 per model), with five recorded arms/time points per pair. Slot correctness is derived from the original answer label and gold label; blank means no valid A–J label. Neither label is redistributed. The question aliases preserve matching where the source identifiers match.
- `feedback_outcomes.csv.gz`: actual and yoked follow-ups for the 300 model–question pairs with a recorded feedback fork. The aliases join to the QA table; use the recorded `informative` and missingness fields for that analysis.
- `world_outcomes.csv.gz`: scores for 240 world × roster/design cases observed under three arms. World aliases preserve matching across rosters. The three stratum columns preserve the two archived flags and binary stratum index; they are not outcome variables.
- `glm_identity_outcomes.csv.gz`: 98 questions by 3 identity/channel conditions, 2 arms, and 2 steps. Includes the archived completeness flags, bounds, invalidity and explicit-field scores; its question aliases belong to a separate namespace.
- The four small CSVs contain the archived consensus counts, primary effects with Holm correction, roster-size contrasts, and GLM identity contrasts. Row counts across conditions, steps, or models are not independent sample sizes. Use the denominators in each result table. These are follow-up experiments, not pooled headline estimates.

## Privacy and integrity

The export uses an explicit allowlist of fields and categorical values. It excludes raw prompts, full answers and reasoning, benchmark text and original item IDs, raw provider logs, SQLite databases, credentials, host/account identifiers, request identifiers, and timestamps. Alias mappings are not included. No original data was modified. `SHA256SUMS` covers all 17 data files as distributed, including compressed bytes.

## 中文

这份补充数据与原有 16 张表分开。第一部分是历史规范和公共资源任务的五张汇总表及四组脱敏逐轮动作序列；第二部分是 11 月 21 日答辩补充实验，包括三模型问答、反馈对照、物流世界收益及 GLM 身份消融。保留逐题或逐世界的配对、正确性、收益及缺失标记，不公开原始提示词、完整回复、推理、原题、数据库或服务标识。不要把重复观测当作独立样本，也不要把历史探索结果与正式主结果合并。
