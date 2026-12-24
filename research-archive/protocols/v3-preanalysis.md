# Natural-disagreement follow-up v3

Written 2026-09-30 before v3 model calls. This is a locally timestamped and hashed
prospective plan, not a public registration. It follows the v1/v2 results and
excluded 42-question provider calibration. Preserve those studies unchanged.

## Question and population

When three independent instances of the same deployed model initially disagree,
does access to others' answer labels increase later agreement, and does it improve
reference-key correctness? Can the same answer records have different effects
when explicitly labeled as other participants' answers?

The primary population is conditional on three valid, naturally disagreeing
initial responses under this protocol. No fabricated initial histories, forcing
wrong answers, correctness-based selection, or post-treatment selection. These
estimates do not describe all tasks or the unconditional prevalence of effects.

Use the pinned MMLU-Pro test split (revision
b189ec765aa7ed75c8acfea42df31fdae71f97be), excluding the 140 v2 test questions,
all validation questions and normalized question-text duplicates of those items.
Deduplicate the remaining pool by normalized question text, keeping the lowest
source ID. Order by a fixed SHA256-derived seed unrelated to keys or responses;
retain the first 2,800 as a common candidate queue for both models. The order is
not selected for model difficulty. Preserve original option positions, including
original letter identities when N/A padding is removed. This avoids the previous
option-permutation ambiguity for position-dependent options. Store reference keys
separately. Never include keys or source chain-of-thought in model input.

For each model, take three information-isolated initial samples for each candidate.
Retain the first 100 panels in queue order with three valid answers and at least
two different labels, or all eligible panels if 2,800 candidates are exhausted.
Screen in fixed batches of eight questions; finish the current batch, record any
overrun beyond the 100th eligible panel, and exclude overrun panels from treatment.
There is no outcome-based extension, early significance stop, or replacement of
received invalid responses. Report candidate count, categories, invalids, agreement
and disagreement yield. Screening stops depend only on pretreatment answers.

N=100 is a resource-bounded design for substantial conditional effects, not a
small-effect equivalence study. For paired differences in [-1,1], a normal-approximate
95% mean half-width is 0.196 in the worst variance case, or 0.078 if SD=0.4.
Under Bonferroni alpha .05/8 (conservative for Holm) and 80% power, approximate
detectable mean differences are 0.358 and 0.143, respectively. Actual bootstrap
intervals and discreteness diagnostics will determine resolution. Report achieved N
if the cap yields fewer panels; never relabel an incomplete or cap-limited study
as adequately powered merely because a p value is small.

## Models and fixed execution profiles

DeepSeek V4.1 Flash: official api.deepseek.com chat/completions, catalog alias
deepseek-flash, thinking enabled, reasoning_effort low, top_p .95, max_tokens 8192,
streaming. No temperature override (not effective in thinking mode) or API seed.
Record catalog identity at launch, requested/returned model, timestamps, usage,
full received SSE data and failures. An alias is not an immutable model snapshot.

GLM-5.3-Flash: Z.ai overseas Coding Plan through the actual pinned Claude Code
2.1.284 client and https://api.z.ai/api/anthropic, --model glm-5.3-flash, --effort low,
all model aliases fixed to Flash, requested output cap 8192. Bare print mode, fresh
nonpersistent sessions, isolated working/config directories, overridden system
prompt, empty tools/MCP/skills and no user/project settings. Require a single API
message ID, one agent turn, exact returned model identity and a normal terminal
finish. Thinking and text can be separate CLI events for the same message ID;
concatenate only text and check it equals the terminal result. Internal client
retry counts and exact hidden reasoning computation are not observable. The CLI
costUSD estimate has unknown GLM pricing and is not billed cost.

Provider concurrency: DeepSeek 8, GLM 2. Separate queues. No cross-model effect
attribution or pooling: provider, client and decoding differ. User-selected model
profiles are not chosen for favorable pilot effects. Old v2 prompts are replaced
by one common v3 task prompt, whose source-label field is the explicit treatment.

## Treatment branches and matched voting

Copy each retained initial panel into four fresh branches with two updates:

* Independent: only the recipient's own previous labels, no answer records.
* Live: own labels plus both other recipients' previous committed labels.
* Replay: own labels plus frozen live-donor records at the same earlier rounds;
  source label is 'other participants'. No recipient-to-donor feedback.
* Neutral replay: exactly the same donor answer records; source label is
  'recorded entries'. All other prompt wording/format is identical to replay.

The source-label contrast is a wording/attribution intervention, not a claim to
isolate human-like social cognition or to make the neutral condition nonsocial.
Recipients' own histories can diverge after the first update. Same peer records
therefore do not imply identical complete prompts at the second update.

At update 1 all three exposed arms see the shared initial panel. At update 2
replay and neutral replay see the same initial and live-update-1 donor labels.
Exclude the recipient's donor slot. No same-round results are visible. Commit all
responses before constructing the next round. Randomize request ordering by a
fixed hash within each round batch. No explanations, confidence, private reasoning,
tools or new evidence are shared. Live-replay does not isolate pure reciprocity.

Six additional independent history-free samples plus the three selected initial
samples form a nine-sample vote. Compare this to the final live three-vote answer:
both paths use nine requests, though tokens/hidden compute differ. The selection
conditioning applies to both. Ties use expected accuracy under uniform tie-breaking;
invalid responses abstain and an entirely invalid panel scores zero.

There are 3 initial + 24 update + 6 extra-vote = 33 unique requests per retained
question/model. The other screening requests are also retained. Maximum 11,400
calls per model (8,400 screening + 3,000 continuation/vote), 22,800 combined,
excluding transport retries. Do not rerun core v1 or v2 experiments.

## Measures and statistical analysis

Question is the unit; preserve all branches, rounds and the live donor together
in every resample. Final-update pair agreement is the fraction of the three pairs
with two valid matching labels. Accuracy is known correct answers / three. Both
use planned denominators, with missing-output lower/upper bounds; retain all
selected questions. Missing responses are shown as no_valid_signal in histories.
Report final-panel completeness and a complete-question sensitivity separately.

Primary family of eight two-sided tests: live minus independent agreement and
accuracy, and replay minus neutral-replay agreement and accuracy, for each of the
two models. Use 100,000 question-level sign flips (exact when <=20 nonzero blocks),
plus-one Monte Carlo p values, and Holm correction across all eight. Sign-flip
interpretation uses within-question exchangeability under the respective sharp
null, not unrestricted proof for arbitrary heterogeneous mean-zero effects.
Also report 10,000 whole-question percentile bootstrap 95% marginal intervals;
these intervals are not simultaneous or Holm-adjusted. No category weighting:
the selected conditional sample's observed category mixture is the estimand.

Constant samples retain descriptive bootstrap intervals but use a labeled bounded
Hoeffding interval for uncertainty, avoiding a zero-width inferential claim.
For any missing labels, give worst-case contrast bounds and retain lower-score
primary tests as declared; these are observed-protocol outcomes, not estimates
for a hypothetical failure-free model. No post-hoc equivalence conclusion.

Prespecified secondary/descriptive: replay-independent and live-replay contrasts;
wrong unanimity, final majority accuracy, live majority versus nine-sample voting;
correct-to-wrong / wrong-to-correct transitions with denominators; trajectories;
category counts; initial answer patterns; valid-output rates; token and time costs.
Do not run extra significance tests on these or revise the primary family after
seeing effects. Publish positive, null and reversed results for both profiles.

## Operational stopping and reproducibility

No scoring keys are read by the online runner. Freeze this plan, source/data and
transport dependencies before calls. SQLite commits each response before reuse;
JSONL exports, request IDs, checksums and a selection manifest support recovery.
Never overwrite a committed response. A crash can leave billed but uncommitted
requests; mark any detected in-flight interruption before resuming.

DeepSeek conservative ledger cap is CNY 80, with thread-safe reservations for each
attempt. Use verified peak prices per million tokens: input cache hit .04, miss 2,
output 8 CNY. Reserve request UTF-8 bytes +4096 prompt tokens and full output cap;
unknown usage retains reservation. This is a conservative ledger, not an invoice.
No top-ups. GLM uses existing plan quota only, no paid endpoint fallback. Stop for
identity, credential, quota, unhandled client or budget errors and retain progress.
HTTP failures can have two retries with 30/60-second backoff (respect Retry-After);
no outer retry around Claude Code and no retry of received invalid/truncated
answers. Received failures remain records. Do not bypass rate limits or switch
providers to complete a nominal model row.

This is a bounded completion run, with a 12-hour wall-clock no-new-batches guard.
A technical checkpoint does not authorize a change to samples, outcomes or stopping
criteria. Resume only pending IDs under verified frozen sources and identities.

References checked 2026-09-30:
https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
https://docs.z.ai/devpack/tool/claude
https://docs.z.ai/devpack/usage-policy
