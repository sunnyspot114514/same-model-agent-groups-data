# Reproduction entry point

Follow the artifact root `README.md`, authored from `ARTIFACT_README.md` in this
directory. Use a working copy, retaining an untouched reference. The v3 storage
adapter permits offline analysis without a model client, credential or API call.
Frozen scientific sources and the separately recorded runtime amendment must
remain unchanged when reproducing these recorded results.

The main-text recorded example can be checked offline with
`python scripts/aamas2027_setup/case_example_v3.py --check` from the artifact
root. The check matches all 27 displayed decisions to archived calls, verifies
all nine panel summaries, and checks the distributed TeX and provenance JSON.
