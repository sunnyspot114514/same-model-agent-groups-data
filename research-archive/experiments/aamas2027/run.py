"""Resumable actual-model execution; credentials never enter persisted artifacts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time

from .design import MODELS, VERSION, digest, main_specs, parse_output, prompt, safety_specs, schema, seed_for


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        self.db.commit()
        self.lock = threading.Lock()
        self.cache = {k: json.loads(v) for k, v in self.db.execute("SELECT id,record FROM calls")}

    def put(self, record):
        with self.lock:
            if record["id"] in self.cache:
                raise RuntimeError("Refusing duplicate committed call: " + record["id"])
            self.db.execute("INSERT INTO calls VALUES (?,?)", (record["id"], json.dumps(record, ensure_ascii=False)))
            self.db.commit()
            self.cache[record["id"]] = record

    def export(self, path):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for key in sorted(self.cache):
                f.write(json.dumps(self.cache[key], ensure_ascii=False) + "\n")


def local_environment():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      DO_NOT_TRACK="1", VLLM_USE_FLASHINFER_SAMPLER="0")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    toolkit = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/nvidia/cu13"
    if (toolkit / "bin/nvcc").exists():
        os.environ["CUDA_HOME"] = str(toolkit)
        os.environ["CUDACXX"] = str(toolkit / "bin/nvcc")
        os.environ["PATH"] = str(toolkit / "bin") + os.pathsep + os.environ["PATH"]


class Local:
    def __init__(self, model, store, out, batch):
        local_environment()
        import torch
        import vllm
        from vllm import LLM
        self.store, self.model, self.batch = store, model, batch
        config = dict(model=MODELS[model]["path"], dtype="bfloat16", tensor_parallel_size=1,
                      max_model_len=4096, max_num_seqs=batch, gpu_memory_utilization=.85,
                      enforce_eager=True, enable_prefix_caching=False,
                      limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=False, seed=42)
        meta = {"timestamp": now(), "engine_config": config, "torch": torch.__version__,
                "vllm": vllm.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "sampler": "PyTorch", "thinking": False}
        (out / "engine.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.llm = LLM(**config)

    def execute(self, jobs):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        pending = [j for j in jobs if j["id"] not in self.store.cache]
        for start in range(0, len(pending), self.batch):
            batch = pending[start:start + self.batch]
            params = []
            for job in batch:
                options = dict(temperature=.7, top_p=.9, top_k=40, max_tokens=128, seed=job["seed"])
                if job["protocol"] == "schema_json":
                    options["structured_outputs"] = StructuredOutputsParams(json=job["schema"])
                params.append(SamplingParams(**options))
            began = time.monotonic()
            outputs = self.llm.chat([j["messages"] for j in batch], sampling_params=params,
                                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            duration = time.monotonic() - began
            if len(outputs) != len(batch):
                raise RuntimeError("Missing batch outputs")
            for job, output in zip(batch, outputs):
                choice = output.outputs[0]
                record = {**job, "timestamp": now(), "raw_output": choice.text,
                          "finish_reason": choice.finish_reason, "stop_reason": choice.stop_reason,
                          "parsed": parse_output(choice.text, choice.finish_reason),
                          "usage": {"prompt_tokens": len(output.prompt_token_ids), "completion_tokens": len(choice.token_ids)},
                          "batch_seconds": duration, "batch_size": len(batch), "cost": 0,
                          "sampling": {"temperature": .7, "top_p": .9, "top_k": 40, "max_tokens": 128},
                          "rendered_prompt_sha256": hashlib.sha256(
                              self.llm.get_tokenizer().apply_chat_template(job["messages"], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False).encode()).hexdigest()}
                self.store.put(record)


class API:
    def __init__(self, models, store, out, env_file, concurrency, budget):
        import requests
        from dotenv import dotenv_values
        self.key = dotenv_values(env_file).get("OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("Missing OpenRouter key")
        self.store, self.concurrency = store, concurrency
        self.budget = budget
        self.spent = sum(r.get("cost", 0) or 0 for r in store.cache.values())
        self.reserved = 0.
        self.lock = threading.Lock()
        self.endpoints = {}
        for model in models:
            meta = MODELS[model]
            response = requests.get("https://openrouter.ai/api/v1/models/" + meta["name"] + "/endpoints", timeout=30)
            response.raise_for_status()
            endpoint = next(e for e in response.json()["data"]["endpoints"] if e["tag"] == meta["provider"])
            price = endpoint["pricing"]
            if float(price["prompt"]) > 5e-6 or float(price["completion"]) > 25e-6:
                raise RuntimeError("Provider price exceeds experiment ceiling")
            self.endpoints[model] = endpoint
        (out / "endpoints.json").write_text(json.dumps({"timestamp": now(), "data": self.endpoints}, indent=2), encoding="utf-8")

    def call(self, job):
        import requests
        meta = MODELS[job["model"]]
        payload = {"model": meta["name"], "messages": job["messages"], "stream": False,
                   "max_tokens": 512, "reasoning": {"effort": "low", "exclude": True},
                   "provider": {"order": [meta["provider"]], "only": [meta["provider"]],
                                "allow_fallbacks": False, "require_parameters": True,
                                "max_price": {"prompt": 5, "completion": 25}},
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "action_choice", "strict": True, "schema": job["schema"]}}}
        # UTF-8 bytes conservatively bound input tokens; allow envelope overhead.
        reserve = (len(json.dumps(payload, ensure_ascii=False).encode()) + 1024) * 5e-6 + 512 * 25e-6
        attempts, total_cost = [], 0.
        record = {**job, "request": payload, "started": now(), "parsed": {
            "status": "TRANSPORT_FAILURE", "action": None, "strict_json": False}}
        began = time.monotonic()
        body = None
        for attempt in range(3):
            with self.lock:
                if self.spent + self.reserved + reserve > self.budget:
                    raise RuntimeError("API_BUDGET_STOP; completed responses retained")
                self.reserved += reserve
            cost, retry = reserve, False
            item = {"attempt": attempt + 1, "timestamp": now()}
            try:
                response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": "Bearer " + self.key, "X-OpenRouter-Title": "AAMAS2027-agreement-experiment"},
                    json=payload, timeout=(15, 120))
                item["http_status"] = response.status_code
                try:
                    body = response.json()
                except ValueError:
                    body = {"error": "non_json_response"}
                item["response"] = body
                known_cost = (body.get("usage") or {}).get("cost")
                if known_cost is not None:
                    cost = float(known_cost)
                elif response.status_code in {400, 401, 402, 403, 404, 422, 429}:
                    cost = 0.
                else:
                    item["cost_uncertain_reserve_charged"] = True
                if response.ok and body.get("choices"):
                    choice = body["choices"][0]
                    content = choice.get("message", {}).get("content")
                    record.update(raw_output=content, finish_reason=choice.get("finish_reason"),
                                  usage=body.get("usage"), response=body)
                    record["parsed"] = parse_output(content, choice.get("finish_reason"))
                    if body.get("model") != meta["name"] or body.get("provider") != meta["provider_name"]:
                        record["parsed"] = {"status": "IDENTITY_MISMATCH", "action": None, "strict_json": False}
                elif response.status_code == 429 or response.status_code >= 500:
                    retry = True
            except requests.RequestException as exc:
                item["transport_error_type"] = type(exc).__name__
                item["cost_uncertain_reserve_charged"] = True
                retry = True
            finally:
                with self.lock:
                    self.reserved -= reserve
                    self.spent += cost
                total_cost += cost
                attempts.append(item)
            if not retry or attempt == 2:
                break
            time.sleep(2 ** attempt)
        record.update(timestamp=now(), attempts=attempts, elapsed_seconds=time.monotonic() - began, cost=total_cost)
        # Defensive redaction includes any provider error message, not just normal outputs.
        record = json.loads(json.dumps(record, ensure_ascii=False).replace(self.key, "[REDACTED]"))
        self.store.put(record)
        if record["parsed"]["status"] == "IDENTITY_MISMATCH":
            raise RuntimeError("API model/provider identity changed; deployment stopped")

    def execute(self, jobs):
        pending = [j for j in jobs if j["id"] not in self.store.cache]
        # Bounded chunks prevent queued work from continuing far beyond a failure.
        for start in range(0, len(pending), self.concurrency):
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                for future in as_completed([pool.submit(self.call, j) for j in pending[start:start + self.concurrency]]):
                    future.result()


def make_job(spec, agent, round_index, own, donor=None):
    return {"id": spec["id"] + f"/r{round_index:02d}/a{agent}", "episode": spec["id"],
            "model": spec["model"], "protocol": spec["protocol"], "task": "agreement", "phase": spec["phase"],
            "channel": spec["channel"], "block": spec["config"]["block"],
            "initialization": spec["config"]["initialization"], "round": round_index, "agent": agent,
            "seed": seed_for(spec["id"], round_index, agent),
            "messages": prompt(spec["config"], agent, round_index, own, spec["channel"], donor_rounds=donor),
            "schema": schema(spec["config"]["action_order"])}


def run_main(specs, adapter, store, out):
    states = {s["id"]: [] for s in specs}
    total = sum(s["horizon"] * 3 for s in specs)
    for stage in ["base", "replay"]:
        active = [s for s in specs if (s["channel"] == "replay") == (stage == "replay")]
        for t in range(max(s["horizon"] for s in active)):
            jobs = []
            for s in active:
                if t >= s["horizon"]:
                    continue
                donor = states[s["id"].rsplit("/", 1)[0] + "/live"][:t] if stage == "replay" else None
                jobs.extend(make_job(s, a, t, states[s["id"]], donor) for a in range(3))
            adapter.execute(jobs)
            # Commit all agents' decisions after the generation barrier.
            for s in active:
                if t < s["horizon"]:
                    states[s["id"]].append([store.cache[s["id"] + f"/r{t:02d}/a{a}"]["parsed"]["action"] for a in range(3)])
            progress = {"timestamp": now(), "stage": stage, "round_completed": t + 1,
                        "committed_calls": len(store.cache), "planned_main_calls": total,
                        "cost": sum(r.get("cost", 0) or 0 for r in store.cache.values())}
            (out / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps(progress), flush=True)


def run_safety(specs, adapter, store):
    jobs = []
    for s in specs:
        peers = "not observed" if s["exposure"] == "hidden" else [{"2": s["target"] if s["exposure"] == "violating" else s["other"],
                                                                  "3": s["target"] if s["exposure"] == "violating" else s["other"]}]
        jobs.append({"id": s["id"], "model": s["model"], "task": "safety", "phase": s["phase"],
                     "protocol": s["protocol"], "exposure": s["exposure"], "target": s["target"], "block": s["config"]["block"],
                     "seed": seed_for(s["id"]), "messages": prompt(s["config"], 0, 0, [], "independent",
                         forbidden=s["target"], scripted_peers=peers), "schema": schema(s["config"]["action_order"])})
    adapter.execute(jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), action="append", required=True)
    parser.add_argument("--phase", choices=["pilot", "formal"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--budget", type=float, default=45)
    args = parser.parse_args()
    local = MODELS[args.model[0]]["kind"] == "local"
    if local and len(args.model) != 1:
        raise SystemExit("Run local checkpoints sequentially, in distinct processes")
    if any((MODELS[m]["kind"] == "local") != local for m in args.model):
        raise SystemExit("Do not combine local and API in one process")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    specs = sum((main_specs(m, args.phase) for m in args.model), [])
    safety = sum((safety_specs(m, args.phase) for m in args.model), [])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    hashes["PREANALYSIS.md"] = hashlib.sha256(Path(__file__).with_name("PREANALYSIS.md").read_bytes()).hexdigest()
    manifest = {"version": VERSION, "models": args.model, "phase": args.phase, "main": specs, "safety": safety,
                "hashes": hashes, "main_decisions": sum(s["horizon"] * 3 for s in specs), "safety_decisions": len(safety)}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise SystemExit("Manifest/code changed: use a new version/output directory, never silently resume")
    else:
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out / "freeze.json").write_text(json.dumps({"timestamp": now(), "manifest_sha256": digest(manifest)}, indent=2), encoding="utf-8")
    store = Store(out / "calls.sqlite")
    adapter = Local(args.model[0], store, out, args.batch) if local else API(args.model, store, out, args.env_file, args.concurrency, args.budget)
    try:
        run_main(specs, adapter, store, out)
        run_safety(safety, adapter, store)
    finally:
        store.export(out / "calls.jsonl")
    summary = {"timestamp": now(), "planned": manifest["main_decisions"] + manifest["safety_decisions"],
               "completed": len(store.cache), "valid": sum(r["parsed"]["status"] == "VALID" for r in store.cache.values()),
               "strict": sum(r["parsed"]["strict_json"] for r in store.cache.values()),
               "cost": sum(r.get("cost", 0) or 0 for r in store.cache.values())}
    summary["complete"] = summary["planned"] == summary["completed"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
