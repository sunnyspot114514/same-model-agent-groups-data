# Sources, changes and rights

The MMLU-Pro dataset is by Yubo Wang and colleagues / TIGER-Lab. Source:
https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro
Pinned revision: `b189ec765aa7ed75c8acfea42df31fdae71f97be`.
Paper: https://arxiv.org/abs/2406.01574 .

The pinned dataset card declares `license: mit`. Its original README and source
metadata are retained under `results/aamas2027_v2/setup/`. The revision's file
inventory contains no separate LICENSE file. This notice preserves the source
license declaration and attribution; it does not invent an upstream copyright
notice or replace the source's terms. Selected question text and options are
retained, with fixed sampling, removal of literal N/A padding, option permutation
and remapped answer labels documented in `provenance.json`. Model-generated
responses and new experimental controls are separate from the source dataset.
The additional natural-disagreement queue instead preserves original option
positions and letter identities, excludes earlier/validation questions and
normalized question-text duplicates, and screens for valid initial disagreement.
Its transformations are documented in `experiments/aamas2027_v3/data/provenance.json`.

The upstream MMLU-Pro evaluation repository declares Apache-2.0. Its evaluator
code is not copied into our intervention runner. Cite the source benchmark and
describe the adaptation; these experiments do not produce official benchmark
scores and imply no endorsement by the benchmark authors.

The official AAMAS class and bibliography style retain their original notices.
The historical experiment's existing MIT license is retained in `legacy/LICENSE`.
This artifact does not claim a newly approved
public release or grant rights to model weights. Credentials and weights are
excluded. Authors must confirm final distribution rights and licensing for the
complete artifact before publication.
