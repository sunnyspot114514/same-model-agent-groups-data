"""Resumable execution of the fixed follow-up matrix."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from .design import VERSION, MODELS, CHANNELS, seed_for, digest, benchmark_job, replication_job
from .transport import Store, Transport, now

ROOT = Path(__file__).resolve().parents[2]


def collect_hashes():
    paths = list(Path(__file__).parent.glob("*.py")) + list(Path(__file__).parent.glob("*.md"))
    paths += list((Path(__file__).parent / "data").glob("*.json"))
    paths += list((ROOT / "experiments/aamas2027").glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def benchmark(models, phase, questions, adapter, store, out):
    pairs = [(m, q) for m in models for q in questions]
    random.Random(seed_for(phase, "schedule")).shuffle(pairs)
    init = [benchmark_job(m, phase, q, "initial", 0, a, []) for m, q in pairs for a in range(3)]
    adapter.execute(init)
    shared = {}
    for m, q in pairs:
        shared[m, q["id"]] = [store.cache[benchmark_job(m, phase, q, "initial", 0, a, [])["id"]]["parsed"]["value"] for a in range(3)]
    states = {(m, q["id"], c): [list(shared[m, q["id"]])] for m, q in pairs for c in CHANNELS}
    for channels in [("independent", "live"), ("replay",)]:
        for step in [1, 2]:
            jobs = []
            for m, q in pairs:
                for c in channels:
                    history = states[m, q["id"], c]
                    donor = states[m, q["id"], "live"][:step] if c == "replay" else None
                    jobs.extend(benchmark_job(m, phase, q, c, step, a, history, donor) for a in range(3))
            random.Random(seed_for(phase, channels, step)).shuffle(jobs)
            adapter.execute(jobs)
            for m, q in pairs:
                for c in channels:
                    history = states[m, q["id"], c]
                    donor = states[m, q["id"], "live"][:step] if c == "replay" else None
                    row = [store.cache[benchmark_job(m, phase, q, c, step, a, history, donor)["id"]]["parsed"]["value"] for a in range(3)]
                    history.append(row)
            store.export(out / "calls.jsonl")
    # Initial three + six fresh requests = a nine-call independent vote baseline.
    votes = [benchmark_job(m, phase, q, "vote", 0, k % 3, [], sample=k) for m, q in pairs for k in range(6)]
    random.Random(seed_for(phase, "votes")).shuffle(votes)
    adapter.execute(votes)


def replication(phase, adapter, store, out):
    n, horizon = (60, 12) if phase == "formal" else (2, 3)
    states = {(b, c): [] for b in range(n) for c in CHANNELS}
    for channels in [("independent", "live"), ("replay",)]:
        for step in range(horizon):
            jobs = []
            for b in range(n):
                for c in channels:
                    donor = states[b, "live"][:step] if c == "replay" else None
                    jobs.extend(replication_job(phase, b, c, step, a, states[b, c], donor) for a in range(3))
            random.Random(seed_for(phase, "replication", step, channels)).shuffle(jobs)
            adapter.execute(jobs)
            for b in range(n):
                for c in channels:
                    donor = states[b, "live"][:step] if c == "replay" else None
                    row = [store.cache[replication_job(phase, b, c, step, a, states[b, c], donor)["id"]]["parsed"]["value"] for a in range(3)]
                    states[b, c].append(row)
            store.export(out / "calls.jsonl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), action="append", required=True)
    p.add_argument("--phase", choices=["pilot", "formal"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--budget", type=float, default=50.)
    p.add_argument("--replication", action="store_true")
    args = p.parse_args()
    if args.replication and "opus46" not in args.model:
        raise ValueError("The replication requires Opus 4.6")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    questions = json.loads((Path(__file__).parent / "data" / (args.phase + "_questions.json")).read_text(encoding="utf-8"))
    planned = len(questions) * len(args.model) * 27 + (6480 if args.phase == "formal" else 54) * args.replication
    manifest = {"version": VERSION, "phase": args.phase, "models": args.model, "replication": args.replication,
                "planned": planned, "questions": [q["id"] for q in questions], "hashes": collect_hashes()}
    path = out / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest, "Source, data or plan changed; do not silently resume"
    else:
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out / "freeze.json").write_text(json.dumps({"timestamp": now(), "manifest_sha256": digest(manifest)}, indent=2), encoding="utf-8")
    store = Store(out / "calls.sqlite")
    adapter = Transport(args.model, store, out, args.env_file, args.budget)
    try:
        benchmark(args.model, args.phase, questions, adapter, store, out)
        if args.replication:
            replication(args.phase, adapter, store, out)
    finally:
        store.export(out / "calls.jsonl")
    summary = {"timestamp": now(), "planned": planned, "completed": len(store.cache),
               "complete": len(store.cache) == planned, "valid": sum(r["parsed"]["status"] == "VALID" for r in store.cache.values()),
               "cost": sum(r.get("cost", 0) for r in store.cache.values())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
