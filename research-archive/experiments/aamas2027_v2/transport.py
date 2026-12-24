"""Bounded model transport. No experimental answer is retried or silently repaired."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import requests
from experiments.aamas2027.run import Store
from .design import MODELS, parse_output


def now():
    return datetime.now(timezone.utc).isoformat()


class Transport:
    def __init__(self, models, store, out, env_file=None, budget=50., concurrency=8):
        self.store, self.out = store, out
        self.local = MODELS[models[0]]["kind"] == "ollama"
        assert all((MODELS[m]["kind"] == "ollama") == self.local for m in models)
        assert not self.local or len(models) == 1
        self.concurrency = 1 if self.local else concurrency
        self.lock = threading.Lock()
        self.budget, self.spent, self.reserved = budget, sum(r.get("cost", 0) for r in store.cache.values()), 0.
        self.key = None
        if self.local:
            version = requests.get("http://127.0.0.1:11434/api/version", timeout=10).json()
            catalog = requests.get("http://127.0.0.1:11434/api/tags", timeout=10).json()
            for model in models:
                found = next(m for m in catalog["models"] if m["name"] == MODELS[model]["name"])
                assert found["digest"] == MODELS[model]["digest"], "Installed model changed"
            engine = {"timestamp": now(), "version": version, "models": {m: MODELS[m] for m in models}}
        else:
            from dotenv import dotenv_values
            self.key = dotenv_values(env_file).get("OPENROUTER_API_KEY")
            if not self.key:
                raise RuntimeError("Missing authorized API key")
            endpoints = {}
            for model in models:
                response = requests.get("https://openrouter.ai/api/v1/models/" + MODELS[model]["name"] + "/endpoints", timeout=30)
                response.raise_for_status()
                endpoint = next(e for e in response.json()["data"]["endpoints"] if e["tag"] == MODELS[model]["provider"])
                if float(endpoint["pricing"]["prompt"]) > 5e-6 or float(endpoint["pricing"]["completion"]) > 25e-6:
                    raise RuntimeError("Endpoint price exceeds the fixed ceiling")
                endpoints[model] = endpoint
            engine = {"timestamp": now(), "endpoints": endpoints, "budget": budget}
        path = out / "engine.json"
        if path.exists() and self.local:
            assert json.loads(path.read_text())["version"] == engine["version"], "Ollama version changed during study"
        if not path.exists():
            path.write_text(json.dumps(engine, indent=2), encoding="utf-8")

    def payload(self, job):
        meta = MODELS[job["model"]]
        if self.local:
            return {"model": meta["name"], "messages": job["messages"], "stream": False, "think": False,
                    "format": job["schema"], "keep_alive": "10m",
                    "options": {"temperature": .7, "top_p": .9, "top_k": 40, "min_p": 0.,
                                "presence_penalty": 0., "repeat_penalty": 1., "num_predict": 128,
                                "num_ctx": 4096, "seed": job["seed"]}}
        return {"model": meta["name"], "messages": job["messages"], "stream": False,
                "max_tokens": 512, "reasoning": {"effort": "low", "exclude": True},
                "provider": {"order": [meta["provider"]], "only": [meta["provider"]], "allow_fallbacks": False,
                             "require_parameters": True, "max_price": {"prompt": 5, "completion": 25}},
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "action_choice" if job["study"] == "replication" else "answer_choice",
                    "strict": True, "schema": job["schema"]}}}

    def call(self, job):
        payload = self.payload(job)
        record = {**job, "request": payload, "started": now(), "raw_output": None, "finish_reason": None,
                  "parsed": {"status": "TRANSPORT_FAILURE", "value": None, "strict_json": False}, "cost": 0.}
        attempts = []
        began = time.monotonic()
        reserve = 0. if self.local else (len(json.dumps(payload, ensure_ascii=False).encode()) + 1024) * 5e-6 + 512 * 25e-6
        for attempt in range(3):
            with self.lock:
                if self.spent + self.reserved + reserve > self.budget:
                    raise RuntimeError("API_BUDGET_STOP; already committed outputs retained")
                self.reserved += reserve
            item, cost, retry = {"attempt": attempt + 1, "timestamp": now()}, reserve, False
            try:
                url = "http://127.0.0.1:11434/api/chat" if self.local else "https://openrouter.ai/api/v1/chat/completions"
                headers = {} if self.local else {"Authorization": "Bearer " + self.key, "X-OpenRouter-Title": "AAMAS2027-prospective-followup"}
                response = requests.post(url, json=payload, headers=headers, timeout=(15, 180))
                item["http_status"] = response.status_code
                try:
                    body = response.json()
                except ValueError:
                    body = {"error": "non_json_response"}
                item["response"] = body
                usage = body.get("usage") or {}
                if self.local:
                    cost = 0.
                elif usage.get("cost") is not None:
                    cost = float(usage["cost"])
                elif response.status_code in {400, 401, 402, 403, 404, 422, 429}:
                    cost = 0.
                else:
                    item["cost_uncertain_reserve_charged"] = True
                if response.ok and ((self.local and body.get("done")) or body.get("choices")):
                    if self.local:
                        text, finish = body.get("message", {}).get("content"), body.get("done_reason")
                        usage = {"prompt_tokens": body.get("prompt_eval_count"), "completion_tokens": body.get("eval_count")}
                    else:
                        choice = body["choices"][0]
                        text, finish = choice.get("message", {}).get("content"), choice.get("finish_reason")
                    record.update(raw_output=text, finish_reason=finish, usage=usage, response=body,
                                  parsed=parse_output(text, finish, job["output_key"], job["labels"]))
                    meta = MODELS[job["model"]]
                    if body.get("model") != meta["name"] or (not self.local and body.get("provider") != meta["provider_name"]):
                        record["parsed"] = {"status": "IDENTITY_MISMATCH", "value": None, "strict_json": False}
                elif response.status_code == 429 or response.status_code >= 500:
                    retry = True
                else:
                    record["parsed"]["status"] = "REQUEST_ERROR"
            except requests.RequestException as exc:
                item["transport_error_type"] = type(exc).__name__
                item["cost_uncertain_reserve_charged"] = not self.local
                retry = True
            finally:
                with self.lock:
                    self.reserved -= reserve
                    self.spent += cost
                record["cost"] += cost
                attempts.append(item)
            if not retry or attempt == 2:
                break
            time.sleep(2 ** attempt)
        record.update(timestamp=now(), attempts=attempts, elapsed_seconds=time.monotonic() - began)
        if self.key:
            record = json.loads(json.dumps(record, ensure_ascii=False).replace(self.key, "[REDACTED]"))
        self.store.put(record)
        if record["parsed"]["status"] in {"IDENTITY_MISMATCH", "REQUEST_ERROR"}:
            raise RuntimeError(record["parsed"]["status"] + "; deployment stopped")

    def execute(self, jobs):
        pending = [j for j in jobs if j["id"] not in self.store.cache]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            for start in range(0, len(pending), self.concurrency):
                for future in as_completed([pool.submit(self.call, job) for job in pending[start:start + self.concurrency]]):
                    future.result()
                if (start // self.concurrency) % 25 == 0:
                    progress = {"timestamp": now(), "stage": "requests", "completed": len(self.store.cache),
                                "cost": self.spent, "last_study": pending[start]["study"]}
                    (self.out / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                    print(json.dumps(progress), flush=True)
