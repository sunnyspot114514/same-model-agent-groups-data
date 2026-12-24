# AAMAS 1714 November experiments

The formal protocol is in `protocol.md`. Public stimuli, the preselected question IDs, and the offline dispatch oracle are in `output/aamas2027_v3/rebuttal_20261121/three_model_design/`. The original submitted supplementary ZIP supplies the pinned QA question text and separate reference keys.

The prospective local freeze and separate pilot/formal records are under `results/aamas2027_response_20261121/`. Each phase has its own SQLite database. A slot is reserved before the outbound request and committed on return. Research counts refer to planned behavioral slots rather than HTTP attempts. Administrative rejections and retry intervals are stored in the separate events table.

In the project Python environment, `python -m experiments.aamas2027_response.analysis formal` reconstructs inputs and computes the nine primary comparisons from a complete local database. `python -m experiments.aamas2027_response.report` independently checks matched inputs, timestamped branch states through their vote records, and all district-level payoffs, then exports public decisions, tables, the figure and the Chinese report. Both commands work offline.

The collections use the three explicitly named provider routes and the project's local credentials. A technical resume uses `python -m experiments.aamas2027_response.run formal` after verifying the frozen files and ensuring the existing worker has exited. The worker lock and durable request reservations protect against duplication. The local supervisor maintains the live progress document and finalizes the completed study.

The end-to-end synthetic reporting check in `tests/test_aamas2027_response_reporting.py` uses a separate temporary directory. The frozen confirmatory logic is distinct from the additional answer-format diagnostics recorded in `secondary_reporting_note.json`.
