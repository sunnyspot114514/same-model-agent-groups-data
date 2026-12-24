# Follow-up plan v2, written before any follow-up model calls

Date: 2026-09-29, Asia/Shanghai. This is a prospective, locally hashed follow-up
designed after the v1 results and an author-supplied external critique. It is not
an OSF registration. v1 generation code, observations and analysis remain intact.

## Why these follow-ups

1. Test whether the Opus 4.6 divergent-history peer contrast persists in a fresh,
   larger sample with a longer horizon. The other v1 cells are not enlarged.
2. Adapt MMLU-Pro into an answer-only group decision assay with objective scoring.
   The estimand is the effect of peer-answer access, not a leaderboard score,
   free-form debate, policy support, or a universal safety claim.

## Replication with a horizon extension

Opus 4.6, fixed Anthropic upstream, schema JSON, divergent synthetic initialization,
60 groups per arm, 3 agents and 12 rounds. Independent/live/yoked replay use the
unaltered v1 prompt builder and action parser semantics. Local request identifiers
are new; no API seed is sent. Primary outcome: mean pair agreement in rounds 9-12.
The single primary contrast is live minus independent, two-sided alpha .05,
paired whole-block bootstrap 10,000 and sign-flip test 100,000 draws (exact if
at most 20 nonzero differences). Retain donor/replay in the same block. Repeated
nominal seeds do not imply coupled provider randomness. 6,480 formal decisions.

Prespecified sensitivity: old-horizon late window, rounds 7-8; all-round curves;
replay minus independent and live minus replay. The longer primary horizon makes
this a replication with an extension, not an exact repetition. Both positive and
null/reversed results are retained. The original 20 groups are not pooled into
the primary replication test. The test is two-sided despite the prior positive
result; a reversal is informative. No equivalence margin is introduced post hoc.

## Adapted benchmark

Source: TIGER-Lab/MMLU-Pro, revision b189ec765aa7ed75c8acfea42df31fdae71f97be.
Select 10 test questions from each of 14 categories (140 total) by a fixed
hash-derived ordering independent of labels and model outputs. Retain all selected
questions. Drop literal N/A padding, permute options once per question with a fixed
seed, and remap gold labels. No source cot_content or gold label reaches a model.
The public-question and scoring files are separate and hashed. Four validation
questions form an excluded technical pilot; no test answer is used for tuning.

Models: installed Qwen3.5:4b and :9b Q4_K_M, and Opus 4.6/5.5 fixed Anthropic
endpoints. Same-question comparisons are within each model. This is not a causal
size comparison or matched decoding between Ollama and the API. Local presence
penalty is explicitly zero and repetition penalty 1, overriding installed defaults.
Local temperature .7, top-p .9, top-k 40, min-p 0, thinking disabled, context 4096,
128 output tokens. APIs use low reasoning effort, 512 output tokens, no temperature
or top-p override, provider fallback disabled. Only final option labels are visible
to peers. Every permitted option remains generatable; there is no gold-dependent
generation constraint. Zero-shot prompts replace the original benchmark's protocol.

For each question/model, generate three independent initial answers. Copy these
same observed initial answers into three fresh continuation branches:
independent (own previous answers), live (own and partner previous answers), and
yoked replay (own answers plus the same question's frozen live-donor peer labels).
There are two updates, with synchronous commit barriers. A replay branch's own
donor slot is excluded. The first peer exposure is matched between live/replay;
later personal and donor histories can diverge. The contrast is not a pure effect
of reciprocity. Initial answers are measured, not synthetic. Branch seeds and
request order are independently hash-derived. API calls have no seed guarantee.

Independent voting uses the three initial answers and six additional fresh,
history-free requests. It costs nine requests, as does one initial-plus-two-update
live path. Initial calls are reused for analysis, not billed twice. This controls
request count, not exact token count or hidden compute. Report actual tokens/cost.
For vote ties, report expected accuracy under uniform tie-breaking; null responses
cast no vote, and an entirely invalid panel scores zero. No reasoning or confidence
is added as a second treatment. 27 unique calls per question/model, 15,120 formal
benchmark calls; together with replication, 21,600 formal calls.

## Benchmark analysis

Primary family: final (second-update) live-minus-independent pair agreement and
mean per-agent accuracy, for each of four models: 8 two-sided tests, Holm-adjusted.
Question is the unit: one complete initial/independent/live/replay/vote bundle per
question/model. Bootstrap within category, preserving 10 questions per category,
10,000 draws. Sign-flip question differences with 100,000 draws (or exact if at
most 20 nonzero differences). These tests are separate from v1 and replication.
The sample measures variation over this fixed, equally weighted category mixture
and model generation, not unbiased performance over every real-world task.
At n=140, a conservative variance-.25 mean interval has approximate half-width .083;
for differences bounded [-1,1], the worst-case half-width is .166. This compact
study targets sizable effects; it is not powered to establish small-effect equivalence.

Prespecified secondary, marginal intervals: replay contrasts; all-agents-agree-on-
one-wrong-answer probability; correct-to-wrong and wrong-to-correct transitions
relative to shared initial answers (report denominators); group majority accuracy;
live final majority accuracy versus the nine-independent-sample vote; trajectories
and baseline-disagreement strata. Report unconditional results for all questions,
not only initially discordant panels. Content and strata are descriptive; no
post-hoc additional significance family or outcome-driven question selection.

Invalid choices remain null, never a repaired or default answer. They appear as
no_valid_signal in histories. Accuracy counts only known correct choices divided
by all planned choices, with an additional upper bound treating unknowns as correct.
Agreement uses known matching pairs / all planned pairs, with an upper bound for
unknown pairs. Retain all planned questions. Entirely constant samples receive the
documented v1 support/Hoeffding safeguard, explicitly labelled separately from
bootstrap intervals. Wrong consensus is observed only if all three valid choices
are equal and wrong; report possible missing-output bounds if relevant.

## Technical gates, cost and provenance

Pilot checks parsing, identity, input bounds, time and cost only; do not select
models/questions or tune settings for accuracy or peer effects. Pilots are excluded:
4 questions x 27 x 4 = 432 calls and 54 replication pilot calls, 486 total.
New API calls (pilot + formal) have a combined USD 50 conservative ledger ceiling,
including reservations for failed requests. No external advisory model is called.
Local checkpoints run sequentially, without restarting the cloud GPU. Transport
failures allow at most two further attempts; received invalid/truncated behavior
is never retried. Persist every received response before it can enter history.
A process crash may leave a billed response uncommitted; disclose if this occurs.
Identity, installed model digest and generation-source changes stop execution.

The dataset card declares MIT; retain source, pinned revision and attribution.
The upstream evaluation code is Apache-2.0 and is not reused. Our intervention and
scoring code is new. Local artifacts are for author review; no public registration,
submission ID, publication or unobserved result is claimed.
