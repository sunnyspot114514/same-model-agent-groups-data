# Research archive | 研究档案

This incremental archive accompanies [AAMAS 2027 Findings #1714](https://openreview.net/forum?id=gnVATygd1o). The original submission supplement and November supplementary release remain separate and unchanged.

## Contents

- [Prospective plans](protocols/): v1 five-action study, v2 replication and fixed-set benchmark, v3 natural-disagreement study. These are locally dated plans, not public preregistrations.
- [Experimental design](experiments/): original design modules for all three versions, plus v1 data dictionary and amendments. These modules include prompt construction; they are not a complete executable environment.
- [Historical studies](historical/): archived exploratory reports, including norm wording, visibility, temperature, commons, family prediction, robustness and mechanistic intervention pilots.
- [Historical numerical tables](historical/tables/): machine-readable archived statistics.
- [Historical analysis code](historical/code/): selected original analysis modules. Dependencies and input data may not yet be distributed.

## Interpretation and release status

Historical pilots and retrospective analyses must not be pooled with the paper's primary samples. Archived reports preserve their original terminology and may overlap with previously released summaries. They are not independent replications merely because they appear in separate files. Mechanistic pilots do not establish intentional rule sabotage or autonomous goals.

This is an incremental release, not a complete reproduction package. Files have undergone basic sensitive-information screening; a comprehensive security review and end-to-end reproduction have not yet been completed. Raw provider logs, credentials, private identifiers and unreviewed raw records are not included in this increment.

## 中文说明

本目录是原始投稿数据之外的增量研究档案，包含三代实验预分析计划与设计代码、历史探索报告、数值表格及部分统计分析代码。历史实验与正式论文结果必须分开解释，重复报告不能视为独立复现。保留负面结果和实验修订记录。目前尚未完成完整执行框架、原始轨迹脱敏、依赖整理和端到端复现验证。

## Extended source and documentation index

- [Formal experiment runners and rebuttal implementations](experiments/)
- [Formal analysis, audit and export scripts](scripts/aamas2027_setup/)
- [Regression tests](tests/)
- [Formal numerical outputs and diagnostics](results/)
- [Original artifact documentation](paper/aamas2027_v3/ARTIFACT_README.md), [data sheet](paper/aamas2027_v3/DATASHEET.md), [source and rights notice](paper/aamas2027_v3/NOTICE.md), [AI assistance disclosure](paper/aamas2027_v3/AI_ASSISTANCE.md)

The historical runtime is under `historical/code/`. The rebuttal MiniMax transport uses the `MINIMAX_BASE_URL` environment variable instead of the archived hard-coded endpoint. Original artifact instructions refer to files that may not yet be included here; do not interpret their presence as successful reproduction of this release.
