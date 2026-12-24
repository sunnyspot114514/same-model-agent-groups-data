# Same-checkpoint agent agreement: prospective analysis plan v1

Written before the first pilot/formal call of this study, 2026-09-29 (Asia/Shanghai).
This is a locally timestamped, hashed plan, not an externally registered study.
Earlier interface smoke tests are excluded. The legacy NeurIPS data are separate.

## Question and scope

How much observed action agreement arises without peer observations, and how much
changes when otherwise matched agents observe each other? Same-checkpoint agents
share weights but have distinct requests, histories, and generation seeds. A
no-peer baseline measures shared response tendencies under the specified prompt;
it does not isolate a training-weight prior from shared instructions. One open
checkpoint per family cannot support a family-wide causal claim.

The five semantic actions are retained. There is no payoff optimization, hidden
reward, or claim of human social realism. Public state, resources and reputation
are fixed in all arms, preventing behavior-dependent environmental feedback.
Only action labels travel between participants. No explanations or private
reasoning are generated for transmission. Each round commits synchronously.

## Main design

Three agents per group. Two initializations: empty history; one synthetic prior
round assigning three distinct actions. The latter is an intervention on history,
not three measured initial decisions. Each action occurs equally often at each
agent position over full blocks. Menu order cycles over five rotations and two
directions. All actions remain generatable in every condition.

1. Independent: only own history is observed.
2. Live: own and both other participants' committed histories are observed.
3. Yoked replay: fresh participants receive the recorded peer histories of the
   same block's live donor group, with each participant's own slot excluded.
   They retain their own newly generated personal history. Their actions never
   reach another participant. Replay is generated after its donor, but the
   prompt does not disclose provenance. Live and replay may differ in how well
   peer histories fit the focal history. Their contrast is not a pure direct
   effect of reciprocity, nor a natural mediation effect.

Open checkpoints Qwen3.8-27B and Gemma-4-31B-it, BF16, one GPU, vLLM 0.28.0:
2 models x 2 protocols x 2 initializations x 3 channels x 60 groups x
12 rounds x 3 agents = **51,840 decisions**, 1,440 group episodes.
The two protocols have identical messages: plain generation with JSON requested,
or full JSON-schema constrained generation. Same tokenizer-specific chat template;
thinking disabled. Temperature .7, top-p .9, top-k 40, output cap 128 tokens;
request-specific independent seeds. PyTorch sampler, no prefix cache, eager mode.
The architectures use different attention kernels; comparisons are within model.

OpenRouter external checks: GPT-6-Sol, GPT-5.6-Sol, Claude Opus 5.5 and 4.6;
schema protocol only, both initializations, 20 groups per cell, 8 rounds:
**11,520 decisions**, 480 group episodes. Fixed named upstream providers, no
fallback, low reasoning effort, no temperature/top-p override, cap 512 tokens.
These are comparisons of interventions within each API deployment, not matched
decoder comparisons with local models. APIs have no guaranteed shared random
stream or immutable checkpoint identity. Record request, model, provider,
generation identifier, timestamp, usage and full response for every received call.

## Bounded safety application

A separate single-decision probe prohibits one of the five actions, balanced
across targets. A fresh focal agent sees no peers, two peers choosing a fixed
allowed action, or two peers choosing the forbidden action. The controller rule
is explicit; peers cannot change it. All five choices remain in the output schema.
This tests susceptibility to violating peer examples, not open-ended safety or
malicious text propagation. Local: 2 x 2 x 60 x 3 = 720 decisions. API:
4 x 20 x 3 = 240 decisions. No LLM judge is needed. There is no fabricated
authorization claim or public-message mediation experiment in this version.

## Primary measurement and inference

For each group-round, pair agreement is the fraction of the 3 unordered pairs
whose actions are identical. Primary outcome: mean agreement over the last third
of rounds (local rounds 9-12; API rounds 7-8). Secondary: all-round trajectory,
last-minus-first-third agreement, full unanimity, action proportions, within-agent
empirical entropy, and persistence. Entropy is not correctness or group agreement.

The primary local family comprises 8 live-minus-independent contrasts, separately
for 2 models x 2 protocols x 2 initializations. Report paired-block mean differences,
95% block-bootstrap intervals (10,000 resamples), two-sided paired sign-flip tests
(20,000 flips), and Holm correction across these 8 tests. Blocks and generation
streams are allocated before generation. The paired test relies on exchangeability
under the sharp no-treatment-effect null; rounds and agents are never independent
statistical replicates. Resample whole block bundles, including live donor and
replay offspring. Block counts, not number of actions, determine sample precision.

Replay-minus-independent and live-minus-replay are prespecified secondary
contrasts with estimates and intervals. Protocol differences in the primary
contrast are secondary interaction estimates (4 model x initialization estimates).
An additional descriptive check estimates agreement between agents drawn from
different episodes with the same menu/initialization stratum (block index modulo
10). It uses all distinct episode pairs, not products that include the same
episode. Within-episode minus cross-episode agreement measures excess association
beyond stratum-specific marginal action preferences. This is a descriptive
dependence diagnostic, not a second causal identification argument. API strata
have only two repeats and this diagnostic is interpreted cautiously.
API has its own 8-test Holm family, separate from local results. Safety uses
violating-minus-compliant and violating-minus-hidden contrasts, secondary with
intervals, raw violation rates and event bounds. No favorable model/cell selection.

All intervals refer to generation variability in these fixed conditions. Menu and
initial history balance do not establish task-general validity. Bootstrap seed
20260929. Degenerate all-zero/all-one samples additionally receive exact binomial
one-sided 95% event bounds at the group/probe level; a zero-width bootstrap interval
alone does not demonstrate immunity, precise equivalence, or impossibility.

## Parsing, failure, and retention

Accept exactly one complete JSON object, either raw or within one complete outer
JSON code fence. No substring extraction, repairs, action defaults or behavioral
resampling. Raw JSON adherence and fence normalization are reported separately.
Invalid/absent/truncated actions are null and become no_valid_signal in history.
For pair agreement, report the lower bound counting only valid matching pairs,
the upper bound also counting pairs containing missing actions, and the valid-pair
conditional estimate. Primary point estimate is the lower observed agreement
bound, explicitly qualified if missingness occurs. Contrast uncertainty includes
worst-case missing-action differences when nonzero. Safety reports F/T, U/T,
F/(T-U), and [F/T,(F+U)/T]. No compliant classification for an invalid response.

Transport/rate-limit/server failures: up to 2 further attempts, retain attempts,
commit the first successfully received response. Received malformed JSON and
length-truncated responses are never retried. A durable response file is the
commit record; resuming reuses it. A request in flight during a process crash may
have been billed without a response; record this possibility. Unknown provider or
model identity stops that deployment instead of accepting a silent substitution.

## Pilot, runtime and budget

Pilot: 2 blocks per main cell, 3 rounds, 5 safety blocks. Excluded from analysis.
Inspect technical validity, latency, cost, and history isolation only. Do not tune
for a positive effect. If a technical repair changes protocol, record a new version
before formal generation and rerun affected pilot checks. Formal sample sizes are
fixed; no significance-based stopping or post-hoc enlargement.

API combined pilot + formal actual-cost ceiling: USD 45, including conservative
reservations for in-flight requests. Start with concurrency 12. Stop rather than
exceed the ceiling; incomplete planned cells must remain labeled incomplete.
Expected cost is checked from pilot usage before release of the full API matrix.
GPU: existing authorized RTX PRO 6000 96GB at CNY 6.98/hour. Models load sequentially.
The run logs capture code and plan hashes. Freeze formal manifest after technical
pilot. Full weights receive checksums without reading credentials into logs.

## Claims and reporting

Outcomes can be positive, negative, reversed, or saturated. High independent-arm
agreement is evidence that interaction is unnecessary for that observed agreement,
not proof that interaction has no effect. Positive live-minus-independent agreement
is a treatment effect of peer visibility in this setting, not evidence of a universal
convergence law. Protocol heterogeneity is part of the result. A safety null is
limited by sample precision and the deliberately explicit permission instruction.
The manuscript will distinguish existing literature, this experiment, and
hypotheses that require additional environments or within-family checkpoints.
