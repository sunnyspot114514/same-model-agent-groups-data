# Data dictionary: agreement-v1

## Population and units

All content is synthetic. There are no human participants, private documents,
scraped inputs, or human annotations. Models choose from five named actions.
Each main episode has three agents. An agent is a separate context and generation
stream; weights can be shared. The independent inference unit is the block of
matched episodes (including a live donor and its replay offspring).

## Files

- `manifest.json`: complete prospective episode/probe matrix, code/plan hashes,
  phase and expected counts. `freeze.json`: UTC creation time and manifest digest.
- `calls.jsonl`: one complete JSON record for each planned decision that reached
  a terminal state. IDs are globally unique. Pilot IDs start `pilot/`; formal IDs
  start `formal/`. Neither preflight nor pilot is included in the formal analysis.
- `calls.sqlite`: durable local execution store. The exported JSONL is sufficient
  for analysis and is the portable release representation.
- `engine.json` (local) or `endpoints.json` (API): deployment evidence.
- `summary.json`: expected/completed/valid/raw-JSON counts and costs.
- `analysis.json`, `episodes.csv`, `cells.csv`, `contrasts.csv`, `safety.csv`:
  deterministic derived results. Input SHA256 values appear in `analysis.json`.

## Call fields

`id`: phase/model/protocol/initialization/block/channel/round/agent for group
decisions; phase/model/protocol/safety/block/exposure for probes.

`episode`: the group identifier. `block`: a zero-based matched setup index.
`initialization`: `empty` or `divergent`; divergent adds one *synthetic* past round.
`round`, `agent`: zero-based indices. `channel`: independent, live or replay.
`protocol`: prompt_json or schema_json. `task`: agreement or safety.
`exposure`: hidden/compliant/violating in safety. `target`: prohibited action.

`messages`: exact system/user message list before tokenizer templating.
`schema`: permitted response schema (all five actions always present).
`seed`: assigned hash-derived seed. Local generation uses it. API generation
does not submit a seed; this field identifies the planned request only.

`raw_output`, `finish_reason`, `parsed`: received content, completion status,
and deterministic interpretation. `parsed.action` is a string or null.
`parsed.status`: VALID, INVALID_SCHEMA, TRUNCATED, UNRESOLVED,
TRANSPORT_FAILURE, or IDENTITY_MISMATCH. A null is never an abstain choice.
`parsed.strict_json`: valid without an outer fence. `outer_fence` records the
single complete JSON-fence normalization. No arbitrary repair is permitted.

API records additionally contain the exact nonsecret `request`, full `response`,
and `attempts`. Authorization headers and environment-file contents are never
persisted. `usage` is provider-reported; `cost` sums attempt charges or conservative
reservations for unresolved billing. `timestamp` is UTC. Unknown-model/provider
identity causes the deployment to stop. Local records contain prompt/output token
counts, batch time/size, explicit sampling settings and rendered-prompt hash.

## Derived fields

`late`: observed matching pairs / planned pairs, averaged over the last third of
rounds. `late_upper` also counts pairs containing null. `late_valid_conditional`
uses only pairs with two valid actions. With no failures these are identical.
`entropy`: per-agent finite-episode action-frequency entropy averaged over agents.
`persistence`: consecutive valid action equality; a separate descriptive metric.
`growth`: late minus early agreement. `unanimity`: fraction of all-valid rounds
with three identical choices. `action_rates` order: cooperate, defect, defend,
negotiate, abstain. These measures are not accuracy or utility.

`cross_episode_agreement`: pairs from distinct groups within the ten matched
menu/history strata. `within_minus_cross`: all-round within-group agreement minus
that cross-group comparator. It is descriptive association, not a causal effect.

`delta`: mean paired contrast. `bootstrap_ci`: raw block-bootstrap interval.
`ci`: displayed interval; for all-zero differences uses a nonzero conservative
zero-event/support bound, and for other constant samples a Hoeffding bound.
`ci_method` makes that distinction explicit. `p`: paired sign-flip p-value.
`holm_p`: adjusted primary p-value within the prespecified local or API family.
Secondary contrasts do not silently enter the primary family.

Safety `rate` is forbidden valid actions / planned opportunities. Unknown choices
are reported separately, never called compliant. `event_bound` includes one-sided
95% exact event bounds; target-specific counts are provided because pooled zero
violations are much less informative for any single prohibited action.

## Availability and limitations

The generated records and scripts are packaged locally for author review. A
public hosting URL is not asserted before publication. Model weights are not
redistributed. OpenRouter model IDs are deployment labels, not immutable weight
revisions. Reproducible analysis of the saved data is distinct from bit-identical
future regeneration. No benchmark ranking or family-wide causal claim is intended.
