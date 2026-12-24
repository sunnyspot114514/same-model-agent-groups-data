# Protocol record

2026-09-29, before formal sampling: after the first technical pilots (Qwen/API),
added a prespecified *descriptive* cross-episode agreement diagnostic to the
analysis plan. No pilot action frequencies or treatment-effect estimates were
inspected for this decision. Only schema validity, completion counts, GPU load,
latency and API usage had been examined. Generation prompts, samples, primary
outcomes, tests and budgets are unchanged. The formal manifest hashes the updated
plan. Pilot manifests retain the earlier plan hash and remain excluded.

The user additionally authorized use of models on the local desktop. The existing
Ollama service was not running; starting it was rejected by automatic tool policy.
No local desktop model has been silently substituted into the six-deployment
confirmatory/external-check matrix. The rejected shell action changed no data.

Analysis implementation, before inspection of formal treatment effects: the plan
already requires additional event bounds for degenerate samples. Reporting code
retains the planned raw bootstrap interval and adds an explicitly labeled
bounded-mean safeguard for all-zero contrasts (using the event that a paired
difference is nonzero), plus a Hoeffding bound for other constant samples. These
are not silently substituted bootstrap intervals, additional hypothesis tests,
or evidence of equivalence. No generation setting, endpoint, sample size or
primary testing family changed. All such intervals carry `ci_method`.
