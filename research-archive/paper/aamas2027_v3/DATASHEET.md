# Data statement for this experimental artifact

## Purpose and scope

Study how much agreement appears without peer information, how prior peer labels
change agreement, and whether changes improve objectively scored answers.
This is an intervention dataset, not a model ranking or a certified safety test.

## Composition

- Original prospective matrix: 63,360 agent decisions in 1,920 group episodes
  (21,120 group-rounds),
  plus 960 fresh permission probes. The 984 technical pilot calls are excluded.
- Completed follow-up: 6,480 new five-action requests (60 groups per arm, 12 rounds)
  and 15,120 adapted MMLU-Pro decisions (140 questions, four models, 27 unique
  calls per question/model). The 486 technical pilot calls are excluded.
- Historical diagnostics: 400 bridge episodes and 1,600 matched episodes,
  clearly separated from all new primary comparisons.
- Additional prospective study: a fixed queue of up to 2,800 unused questions,
  screening separately for GLM-5.3-Flash and DeepSeek V4.1 Flash. The target is
  the first 100 panels per model with three valid, nonunanimous initial labels.
  Each selected panel receives independent, live, peer-labeled replay and
  neutral-labeled replay continuations, plus a nine-sample vote comparator.
  Both models reached 100 panels. DeepSeek has 8,376 calls (5,376 screening
  and 3,000 continuation/vote); GLM has 5,016 (2,016 and 3,000).
- Raw request/response records, model metadata, planned identifiers, parsing
  outcomes, attempt logs, reported usage, derived group/question summaries and
  analysis scripts. Completion and validity are evidenced by each run's
  `summary.json` and independently reconstructed `audit.json`, not this plan.

The excluded 42-question interface calibration is documented separately in
`results/aamas2027_v3_calibration/`: 126 DeepSeek and 126 GLM initial-call
records. This calibration covers the two formal deployments; no treatment
branches were run.
Only compact status, timing and identifiers are included, with HTTP-attempt
metadata for DeepSeek only (GLM uses a CLI), not full responses or reasoning
streams. These 252
records are excluded from all formal counts and effects above.

The follow-up contains 21,517 valid outputs, 81 truncated outputs, one unresolved
API finish and one retained provider admission error. The latter interrupted
generation after 2,992 replication records; credit replenishment allowed the
same frozen run to continue. All 10,552 already committed API records were
verified unchanged. An additional, separately timestamped sensitivity omits
the entire affected block 38 from every replication arm while retaining all
60 blocks in the primary analysis. The original study's 63,360 formal agent
decisions and 960 auxiliary permission probes are all valid.

The additional study retains 13,392 calls: DeepSeek has 8,196 valid answers and
180 screening truncations; GLM has 4,892 valid answers, 117 format failures,
one screening truncation and six endpoint failures. Of the latter, four are
rejected automatic client continuations during screening and two are later
proxy failures. All 3,000 DeepSeek continuation/vote calls are valid. GLM's
corresponding 3,000 contain 2,937 valid answers, 61 format failures and two
proxy failures, with no truncation. The selected samples overlap on 18 questions.
Final raw-stream and numerical audits passed before manuscript revision.

## Source and transformation

The source dataset is TIGER-Lab/MMLU-Pro, revision
`b189ec765aa7ed75c8acfea42df31fdae71f97be`. The dataset card declares MIT.
Ten questions per each of 14 categories are selected by a fixed hash order,
without inspecting model correctness. Option order is permuted once per question;
literal N/A padding is removed; gold labels are remapped. Selected public
questions and gold labels are in separate files. Source CoT explanations are
not included in prompts. The selected question text is otherwise retained.
For the additional study, original option positions and letter identities are
preserved. It excludes the previous test sample, all validation questions and
normalized question-text duplicates, then constructs a fixed hash-ordered queue.
Selection depends on observed initial disagreement, not correctness. The two
models can therefore select different questions and category mixtures. No
category reweighting or unconditional benchmark interpretation is applied.
The original evaluation code is not reused. These altered prompts and sampling
rules do not yield official MMLU-Pro scores.

## Generation and processing

The original and follow-up plans were frozen separately before their formal
runs. The follow-up was chosen after original results and an external critique.
Each group uses one model and separate request contexts. Synchronous rounds
prevent current-round information leakage. Recorded history is constructed
from committed outputs. Benchmark branches reuse the same measured initial
triple. Replay excludes the focal donor slot. API models are restricted to their
named provider, with identity checks and no provider fallback.

The original studies accept one complete single-key JSON object and optionally
one outer JSON fence. After excluded interface calibration, the additional
study's frozen parser also accepts exactly one permitted letter. Explanatory
prose is not stripped to guess an answer. Invalid or truncated outputs stay null. Received answers
are not regenerated because they are incorrect, invalid or disagree with peers.
Only transport failures may retry, with all attempts retained. Agreement and
accuracy have explicit denominators and missing-label bounds. No human subjects
were recruited and no human behavior is inferred from this assay.

The additional GLM run uses the actual Claude Code client. Four automatic
second-turn continuations were rejected and retained as null. A CLI turn-limit
amendment after 951 records did not fully prevent recovery; a second amendment
after 1,628 records adds a relay that permits only the first provider request for
each job. All prior records are fingerprinted. The client's fixed identity
preamble and date are recorded deployment details, not shared peer information.
Forwarded requests are retained for 3,388 post-gate calls, including all 2,400
intervention calls. Seventy-six selected initial panels predate the gate; their
provider-side system preamble is not verifiable from the distributed artifact.
A later interruption caused by two upstream proxy errors resumed with the same
runner after fingerprinting 3,320 records and checking connectivity; failed
requests were not regenerated. A separate storage checkpoint reduced in-memory
cache size while preserving full raw records and identical request construction.

Before any DeepSeek intervention, a separate amendment raises all update and
extra-vote caps to 32,768 tokens. Screening remains at 8,192 tokens, conditioning
eligibility on that original allowance. An excluded 16-call cap diagnostic uses
four previously affected questions and never substitutes new answers into the
formal records. A descriptive explicit-answer extraction sensitivity preserves
selection and actual histories, with no additional hypothesis tests.
Separately, post-hoc review diagnostics report exact sign-flip probabilities
under conservative and attainable missing-label bounds and a complete-question
eight-test family. They assess the GLM result's sensitivity without replacing
the planned tests, selecting new samples or generating new responses.

## Intended and unsupported uses

Suitable: reproduce the paper's within-deployment contrasts, inspect prompt and
parser behavior, compare operational estimands, and design further controlled
studies. Unsupported: broad family-level causal claims, real-world safety
certification, official benchmark ranking, measuring policy support from short
trajectories, or treating a repeated consensus as independent corroboration.
The benchmark is public and may have appeared in pretraining. Potential source
errors and contamination are not eliminated. Category balance is imposed by the
earlier study, not the source test set's frequency distribution. The additional
study conditions on valid initial disagreement and retains its observed category
mixture; it cannot estimate the unconditional effect on the full test set.
A single generated panel
per question/model limits precision and generalization.

A text-only audit during generation found three selected items with all/none-of-
the-above options (`test-04819`, `test-10981`, `test-11136`), including source
ambiguity and permutation-sensitive wording. The unchanged 140-question primary
analysis is accompanied by a 137-question sensitivity retaining equal category
weights. Its separate timestamped analysis amendment predates inspection of model
accuracy or peer effects. This is an added analysis, not falsely presented as part
of the original frozen generation plan. No reference key is silently corrected.

## Privacy, licensing and maintenance

Credentials, private SSH information, model weights and unrelated experiments
are excluded. Public benchmark questions and generated label histories were
sent to the author-authorized experimental APIs. This artifact contains no
newly collected personal dataset. Existing public questions can mention named
people or sensitive subject matter; no identity inference or personalized
medical/legal advice is performed.

Retain the upstream attribution and dataset-license declaration in `NOTICE.md`.
The artifact is prepared locally for author review; no public DOI, registration
or anonymous hosting URL is claimed. Authors must finalize licensing and confirm
source distribution rights before any public release. Future API reproducibility
depends on endpoint availability; saved final-response records permit offline reanalysis.
Private reasoning streams and machine-specific agent initialization remain in
the local archive. The public v3 storage format preserves exact prompts and final
answers; the raw-stream audit verifies their correspondence to committed records.

## Record schema

Each follow-up `calls.jsonl` line has a unique `id`, `study`, `phase`, `model`,
`channel`, `step`, `agent`, seed identifier, exact `messages`, permitted labels,
schema, credential-free request, timestamps, attempts, raw output, finish reason,
response metadata, usage, parsing status and conservative cost ledger.
Benchmark lines add `question_id`, `category` and a vote `sample` when applicable;
replication lines add `block`. `parsed.value=null` is unknown, never an action.
Question IDs map to separate public-content and scoring files. Formal manifests
include source/data hashes and planned request counts. Derived tables name the
unit (question or group), interval method and multiplicity family explicitly.

V3 records instead use `profile`, `question_id`, `category`, `channel`, `step`,
`agent`, optional vote `draw`, `labels`, exact `messages`, timestamps, final text,
finish reason, parsing, model identity, usage and attempt metadata. The public
format is marked `storage_profile=public_final_answer_v1`. The source key file
is distinct from the request input file. See `PUBLIC_STORAGE_V3.json` for the
explicit omissions and the adapter used to verify this portable format.
