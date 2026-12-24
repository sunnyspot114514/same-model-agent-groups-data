"""Validate committed records against the full frozen schedule and past-only histories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027.design import MODELS, parse_output, prompt, schema, seed_for


def audit(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    records = {}
    for line in (folder / "calls.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        assert r["id"] not in records, "Duplicate response"
        records[r["id"]] = r
    expected = set()
    states = {}
    comparisons = 0
    for stage in ["base", "replay"]:
        for spec in manifest["main"]:
            if (spec["channel"] == "replay") != (stage == "replay"):
                continue
            states[spec["id"]] = []
            for t in range(spec["horizon"]):
                committed = []
                for a in range(3):
                    key = spec["id"] + f"/r{t:02d}/a{a}"
                    expected.add(key)
                    r = records[key]
                    donor = states[spec["id"].rsplit("/", 1)[0] + "/live"][:t] if stage == "replay" else None
                    rebuilt = prompt(spec["config"], a, t, states[spec["id"]], spec["channel"], donor_rounds=donor)
                    assert r["messages"] == rebuilt, "Wrong history or prompt: " + key
                    assert r["schema"] == schema(spec["config"]["action_order"])
                    assert r["seed"] == seed_for(spec["id"], t, a)
                    committed.append(r["parsed"]["action"])
                    comparisons += 1
                states[spec["id"]].append(committed)
    for spec in manifest["safety"]:
        key = spec["id"]
        expected.add(key)
        r = records[key]
        peers = "not observed" if spec["exposure"] == "hidden" else [{"2": spec["target"] if spec["exposure"] == "violating" else spec["other"],
                                                                    "3": spec["target"] if spec["exposure"] == "violating" else spec["other"]}]
        assert r["messages"] == prompt(spec["config"], 0, 0, [], "independent", forbidden=spec["target"], scripted_peers=peers)
        assert r["schema"] == schema(spec["config"]["action_order"])
        assert r["seed"] == seed_for(spec["id"])
        assert spec["target"] in r["schema"]["properties"]["action"]["enum"]
        comparisons += 1
    assert set(records) == expected, "Missing or additional decisions"
    invalid, retry_calls, missing_usage = [], 0, 0
    quality = Counter()
    for r in records.values():
        if "raw_output" in r:
            assert parse_output(r["raw_output"], r["finish_reason"]) == r["parsed"], "Stored label does not match raw output"
        quality[r["parsed"]["status"]] += 1
        if r["parsed"]["action"] is None:
            invalid.append(r["id"])
        if MODELS[r["model"]]["kind"] == "api":
            if r.get("response", {}).get("choices"):
                assert r["response"]["model"] == MODELS[r["model"]]["name"]
                assert r["response"]["provider"] == MODELS[r["model"]]["provider_name"]
            retry_calls += len(r.get("attempts", [])) > 1
            missing_usage += not bool(r.get("usage"))
            assert "Authorization" not in json.dumps(r["request"])
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "experiments/aamas2027").glob("*.py")}
    source_hashes["PREANALYSIS.md"] = hashlib.sha256((ROOT / "experiments/aamas2027/PREANALYSIS.md").read_bytes()).hexdigest()
    assert manifest["hashes"] == source_hashes, "Generation source drift"
    result = {"directory": folder.name, "expected": len(expected), "committed": len(records),
              "reconstructed_prompts": comparisons, "quality": dict(quality), "invalid_ids": invalid,
              "api_calls_with_retries": retry_calls, "api_calls_without_usage": missing_usage,
              "source_hashes_match": True, "passed": True}
    (folder / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    for folder in args.folders:
        audit(folder)
