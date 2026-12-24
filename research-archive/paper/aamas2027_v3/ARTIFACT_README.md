# Reproducing Shared Tendencies, Peer Effects, and Correctness

This artifact contains the original five-action study, the Opus replication and
140-question benchmark study, a separately frozen natural-disagreement study
with GLM-5.3-Flash and DeepSeek V4.1 Flash, and historical protocol diagnostics.
The current manuscript and supplement are `paper/aamas2027_v3/main.pdf` and
`paper/aamas2027_v3/supplementary.pdf`. Sources, data definitions, attribution and
AI assistance records accompany them. Earlier tables remain under
`paper/aamas2027_v2/tables` for numerical reproduction; they are not a second
current manuscript. No completed submission or external preregistration is claimed.

## Offline reproduction

Use Python 3.12 and `requirements-analysis.txt`. No GPU, model installation,
Claude Code executable, API credential or external network request is needed for these
commands. Unpack into two directories: keep one untouched reference and run the
commands below in the other. Audits and analyses write derived files in place,
including the distributed results and generated tables; their paths are not
all redirected to `reproduced/`. The request-gate tests start a local test server:
loopback networking must remain enabled even in a network-isolated environment.
They do not contact an external provider.

```sh
python scripts/aamas2027_setup/verify_package.py
python scripts/aamas2027_setup/restore_historical_logs.py
python scripts/aamas2027_setup/public_v3.py
python scripts/aamas2027_setup/verify_v3_numeric.py
python scripts/aamas2027_setup/describe_v3.py
python scripts/aamas2027_setup/format_sensitivity_v3.py
python scripts/aamas2027_setup/review_diagnostics_v3.py
python scripts/aamas2027_setup/calibration_record_v3.py
python scripts/aamas2027_setup/export_v3.py
python scripts/aamas2027_setup/design_figure_v3.py
python scripts/aamas2027_setup/audit_core.py results/aamas2027_core/formal_qwen results/aamas2027_core/formal_gemma results/aamas2027_core/formal_api
python scripts/aamas2027_setup/audit_followup.py results/aamas2027_v2/formal_qwen35_4b results/aamas2027_v2/formal_qwen35_9b results/aamas2027_v2/formal_api
python scripts/aamas2027_setup/analyze_core.py results/aamas2027_core/formal_qwen results/aamas2027_core/formal_gemma results/aamas2027_core/formal_api --output reproduced/core
python scripts/aamas2027_setup/analyze_followup.py results/aamas2027_v2/formal_qwen35_4b results/aamas2027_v2/formal_qwen35_9b results/aamas2027_v2/formal_api --output reproduced/followup
python scripts/aamas2027_setup/verify_numeric_outputs.py results/aamas2027_core/analysis reproduced/core
python scripts/aamas2027_setup/verify_numeric_outputs.py results/aamas2027_v2/analysis reproduced/followup
python scripts/aamas2027_setup/audit_previous_studies.py
```

Compare the regenerated v3 `primary.csv`, `secondary.csv`, `cells.csv`,
`panels.csv`, `votes.csv`, `transitions.csv` and `cost.csv` with the untouched
reference using `verify_numeric_outputs.py REFERENCE ACTUAL --names ...`.
It permits absolute/relative numerical error up to `1e-9`. The v3 analysis JSON
contains regenerated audit timestamps, so the complete JSON is not expected to
be byte-identical. `verify_v3_numeric.py` independently reconstructs outcomes
from final labels and validates Monte Carlo test probabilities against exact
integer sign-flip distributions; this check does not replace the planned tests.
PDF renderer metadata is not a numerical result.

The original and follow-up suites can be run with:

```sh
python -m pytest tests/test_aamas2027_design.py tests/test_aamas2027_analysis.py tests/test_aamas2027_v2.py tests/test_aamas2027_followup_analysis.py tests/test_aamas2027_artifact.py tests/test_aamas2027_v3.py tests/test_aamas2027_v3_public.py tests/test_aamas2027_v3_single_turn.py tests/test_aamas2027_provider_pilot.py tests/test_glm_calibration_assembly.py -q
python -m pytest tests/test_aamas2027_v3_gate.py tests/test_aamas2027_v3_completion_cap.py tests/test_aamas2027_v3_format_audit.py tests/test_aamas2027_v3_memory_store.py -q
python -m pytest tests/test_aamas2027_v3_review_diagnostics.py -q
```

## New study and storage adapter

`experiments/aamas2027_v3/PREANALYSIS.md` fixes screening, selection, treatment
construction, outcomes, the eight-test Holm family and stopping rules before
formal generation. `manifest.json` and `freeze.json` fingerprint that plan and
its scientific code. Screening requires three valid initial labels with at
least two distinct answers; reference keys and treatment outcomes play no part
in selection. Each model selects its own first 100 eligible panels from the
same queue, subject to a 2,800-question cap. This is a conditional study, not an
unconditional benchmark score or a causal comparison of model families.

The public `calls.jsonl` files retain exact experimental messages, received final
text, parsing, finish reasons, model identifiers, usage, timestamps and attempt
metadata. They omit private reasoning streams and machine-specific CLI
initialization. `PUBLIC_STORAGE_V3.json` states these omissions. The private raw
streams were checked against the committed SQLite records, and each exported
final answer was checked against its raw stream; `raw_stream_audit.json` records
that audit. This is not a claim that the full private streams are distributed.

`public_v3.py` replaces only the frozen analyzer's private-stream loader and its
requirement for an installed online CLI binary. Metrics, contrasts, bootstrap,
sign-flip testing and Holm correction use the unchanged frozen functions. It
reconstructs prompts, initial panels, donor histories, selection and round
barriers from the distributed records. It never generates a model response.
Its JSONL reader uses physical line boundaries so Unicode paragraph separators
inside public question text remain part of that record. This storage fix is
covered by a regression test and does not alter the frozen statistical code.

Both profiles completed 100 selected panels. The eight-test family finds
live-minus-independent agreement differences of 12.0 percentage points for GLM
and 13.7 for DeepSeek (Holm p=.04494 and .02736); the accuracy and source-label
contrasts do not meet the corrected .05 threshold. These are conditional
within-deployment findings. GLM's corrected significance does not survive the
post-hoc missing-answer and complete-question diagnostics. The independent
diagnostic script writes `analysis/review_diagnostics.json` and a supplement
table; it does not overwrite the frozen primary analysis or repair histories.
All original non-rejections remain in the artifact. The descriptive first-update
diagnostic reuses `analyze_followup.bootstrap` and records its seed tags; its GLM
interval is [-7.0,10.0] percentage points. This does not change a primary test.

`results/aamas2027_v3_calibration/` contains a compact status/timing record for
the excluded 42-question, initial-answer-only interface calibration. DeepSeek
and GLM each have 126 records (126 and 124 valid). GLM's first two responses
were reassembled from saved CLI events without new calls; the remaining 124
were generated after the event-assembly fix. HTTP-attempt metadata is available
for DeepSeek only; GLM uses a CLI. No treatment branches or interaction effects
were run. Only calibration of the two formal deployments
is included here.
The offline checker recomputes this summary from the compact records. Full
calibration responses and reasoning streams are not distributed, and these
records do not enter formal analyses.

`experiments/aamas2027_provider_pilot/run.py` is retained for frozen source-hash
verification, as a shared import dependency of the public loader and diagnostics,
and as the runner used for the excluded provider calibration.
`experiments/aamas2027_nvidia_pilot/run.py` is also an import dependency;
`scripts/aamas2027_setup/nvidia_stream_probe.py` is retained for frozen
source-hash verification. The calibration runner's original input file
`experiments/aamas2027_nvidia_pilot/data/questions.json` is not distributed,
so this package supports checking the saved compact calibration records,
not regenerating those calibration calls.
Earlier NVIDIA-hosted feasibility pilots did run, but involved initial answers
only, not peer-exposure branches. Their results and call records are excluded
from this submission. Registry entries alone do not define reported experiments.

The GLM forwarded-request record covers 3,388 post-gate calls, including all
2,400 intervention calls. Seventy-six selected initial panels predate the gate;
their task messages and answers are retained, but their provider-side system
preamble is not verifiable from this artifact. Initial answers are copied into
all arms. `review_diagnostics.json` independently checks these coverage counts.

After 951 GLM records, two requests triggered automatic second-turn continuation
inside Claude Code and failed the original one-turn check. Both null records are
retained. `glm_single_turn_amendment.json` fingerprints all prior records and
documents the addition of `--max-turns 1` before resuming screening, before any
GLM intervention calls. That flag proved insufficient: by 1,628 records, two
more automatic continuations had occurred. All four remain null.
`glm_request_gate_amendment.json` then freezes a local relay that forwards the
real client's first request unchanged and blocks additional requests for that
job. It validates the task, model, tools and cap, captures the provider stream,
and requires a successful matching single-turn terminal answer except that a
provider token-limit finish remains a truncated null. The fixed client identity
preamble ("You are a Claude agent, built on Anthropic's Claude Agent SDK.")
and date are part of that deployment profile, shared across all four arms. Public wire requests omit
private client metadata. These corrections are post-launch amendments.
`glm_transport_resumption.json` additionally fingerprints 3,320 committed
records at a later interruption caused by two upstream proxy-connection errors.
Connectivity checks succeeded before the unchanged runner resumed; both failed
requests remain null and are not generated again.

`completion_cap_amendment.json` records a pre-intervention increase of DeepSeek's
cap from 8,192 to 32,768 for all four update arms and extra vote draws. Screening
stays at 8,192, and its population remains conditional on three valid initial
answers within that allowance. An excluded 16-call stress diagnostic precedes
this change; its CNY .69928384 cost counts toward the authorized CNY 120 total.
See `results/aamas2027_v3_token_cap_diagnostic`. Original failed answers are never
replaced, and the eight-test primary family is unchanged.

`memory_cache_amendment.json` records a later batch-boundary storage checkpoint.
`resume_low_memory_v3.py` keeps DeepSeek's scheduling fields in memory and full
token streams in the original SQLite schema and complete JSONL exports. Tests
verify byte-identical exports and identical continuation requests, including
null histories. Both profiles' pre-checkpoint records are fingerprinted. This
changes storage memory use, not model requests, concurrency, parsing or statistics.

`format_sensitivity_v3.py` is an added descriptive check for unambiguous final
answers outside the strict output format. It accepts an exact answer marker or
a leading letter accompanied by that exact option text. It preserves actual
selection and histories, does not reinterpret truncated or conflicting answers,
and does not simulate a counterfactual run under a different online parser.
`format_sensitivity_amendment.json` records its scope and hashes after GLM
interventions began, before any primary-effect analysis; the extraction rules
were developed in the initial-response audit. It is an added descriptive check,
not an originally planned primary analysis.

Usage and costs are reported by deployment. DeepSeek's ledger uses conservative
peak token rates, not a verified invoice. The original CNY 80 cap and no-top-ups
rule were explicitly amended to CNY 120 after 2,742 screening calls and before
any interventions. The CNY 109.38 formal ledger would exceed the original cap;
the frozen plan is preserved alongside the dated authorization. GLM uses the existing Coding Plan;
Claude Code's unknown-pricing estimate is not provider billing. A zero GLM ledger
does not mean zero cost. `descriptive.json` separates uncached input, cache read,
cache creation and output tokens where reported. The generic frozen `cost.csv`
GLM `prompt_tokens` field counts `input_tokens` only; it is not total cached input.

## Benchmark provenance

Pinned MMLU-Pro test/validation Parquet files, the dataset card and metadata are
under `results/aamas2027_v2/setup`. The earlier 140-question study uses a fixed
option permutation; its three positional meta-option cases have an explicitly
documented sensitivity, with no silent answer-key corrections. The new queue
preserves source option positions and letter identities, removes literal N/A
padding, and excludes earlier test items, all validation items and normalized
question-text duplicates. Gold keys are separate from public inputs. Neither
online runner reads the gold file or source explanations.

```sh
python scripts/aamas2027_setup/prepare_followup_data.py
python scripts/aamas2027_setup/prepare_v3_data.py
```

Run reconstruction in a working copy. Both scripts verify deterministic output
bytes, including the recorded line-ending conventions. These protocols adapt
MMLU-Pro content and do not yield official leaderboard scores. See `NOTICE.md`.

## Earlier interruption and historical evidence

The Opus replication retains its one HTTP 402 null at block 38, live round 9,
agent 3. All 10,552 records committed before replenishment were fingerprinted;
`results/aamas2027_v2/resumption_provenance.json` verifies unchanged continuation.
The primary analysis keeps all 60 blocks. Its separately timestamped 59-block
sensitivity omits the entire affected block and is not another primary test.

To keep one supplement below 25 MB, the 400 bridge and 1,600 matched historical
logs are bundled losslessly in `historical/historical_raw_logs.tar.xz`. The
restoration command above validates destinations and refuses to overwrite a
different existing file. The original per-record hashes remain available.

```sh
python historical/bridge_experiment/analyze_bridge.py --logs-root legacy/bridge/raw_logs --output-dir reproduced/bridge
python scripts/aamas2027_setup/verify_numeric_outputs.py historical/bridge_experiment/analysis reproduced/bridge --names bridge_cells.csv bridge_contrasts.csv
```

Historical fallback actions remain only in those historical records. All new
invalid answers remain null. Historical evidence is never pooled into new
primary tests. Earlier local BF16 models, Ollama quantized models and hosted APIs
have distinct deployment profiles and do not provide a matched capability ranking.

## Regeneration and manuscript compilation

The main-text example is the first selected DeepSeek question in the archived
screening order, chosen for exposition after the study without filtering on
outcomes. Its complete question, option list, source hashes and call identifiers
are in `paper/aamas2027_v3/tables/case_example.json`. Check the displayed answers,
metrics and TeX without model access:

```sh
python scripts/aamas2027_setup/case_example_v3.py --check
```

Saved responses permit offline reanalysis. Regeneration is a new run requiring
the recorded model artifacts or authorized API access; it can incur costs.
Copy to a new experiment/output version before changing prompts, sampling,
software or provider settings. Do not modify frozen source and claim the old
audit applies. API aliases and timestamps do not guarantee future identical
responses or immutable provider weights.

From `paper/aamas2027_v3`, with an existing TeX installation:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
```

The official class is unchanged. The registered submission number is 1714. `AI_ASSISTANCE.md` distinguishes experimental model calls
from research assistance. Four redacted consultation prompts and selected Codex
instructions are retained. Exact inputs to six later supplied critiques are
not included in this artifact; this does not assert that they do not exist
elsewhere, and they are not reconstructed. Reproduction commands do not submit
or update an OpenReview record.

`SHA256_MANIFEST.json` fingerprints every distributed entry except itself.
Credentials, `.env`, weights, local SQLite files and unrelated experiments are
excluded. `PACKAGING_SANITIZATION.json` documents path redactions and public
storage changes without claiming that underlying scientific answers changed.
