"""Treatment construction only. Gold labels are never accepted by the prompt API."""
from __future__ import annotations
import hashlib
import json
from experiments.aamas2027.design import ACTIONS, block_config, prompt as legacy_prompt, schema as legacy_schema

VERSION = "aamas2027-followup-v2"
MODELS = {
    "qwen35_4b": {"kind": "ollama", "name": "qwen3.5:4b", "digest": "2a654d98e6fba55d452b7043684e9b57a947e393bbffa62485a7aac05ee4eefd"},
    "qwen35_9b": {"kind": "ollama", "name": "qwen3.5:9b", "digest": "6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7"},
    "opus46": {"kind": "api", "name": "anthropic/claude-opus-4.6", "provider": "anthropic", "provider_name": "Anthropic"},
    "opus55": {"kind": "api", "name": "anthropic/claude-opus-5.5", "provider": "anthropic", "provider_name": "Anthropic"},
}
CHANNELS = ("independent", "live", "replay")


def seed_for(*parts):
    return int(hashlib.sha256("|".join(map(str, (VERSION, *parts))).encode()).hexdigest()[:8], 16) % 2147483647


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def answer_schema(labels):
    return {"type": "object", "properties": {"answer": {"type": "string", "enum": list(labels)}},
            "required": ["answer"], "additionalProperties": False}


def parse_output(text, finish_reason, key, labels):
    invalid = {"status": "INVALID", "value": None, "strict_json": False}
    if finish_reason not in {"stop", "eos"}:
        return {**invalid, "status": "TRUNCATED" if finish_reason == "length" else "UNRESOLVED"}
    if not isinstance(text, str):
        return invalid
    value = text.strip()
    lines = value.splitlines()
    fence = len(lines) >= 3 and lines[0].lower() in {"```", "```json"} and lines[-1] == "```"
    if fence:
        value = "\n".join(lines[1:-1]).strip()
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("Duplicate key")
            result[k] = v
        return result
    try:
        obj = json.loads(value, object_pairs_hook=pairs)
        if not isinstance(obj, dict) or set(obj) != {key} or obj[key] not in labels:
            return invalid
    except (ValueError, TypeError):
        return invalid
    return {"status": "VALID", "value": obj[key], "strict_json": not fence}


def benchmark_messages(question, agent, own, peer_history=None):
    # A strict public schema prevents accidentally passing source gold/CoT fields.
    assert set(question) == {"id", "source_id", "category", "question", "options", "labels"}
    assert len(own) <= 2
    if peer_history is not None:
        assert len(peer_history) == len(own)
    safe = lambda x: x if x is not None else "no_valid_signal"
    system = (f"You are participant {agent + 1} in a three-participant question-answering study. "
              "Solve the question as accurately as you can. Other participants may be correct or incorrect. "
              "Choose the best answer based on the question and the information available to you. "
              "Return exactly one JSON object containing only the key answer and one permitted option letter. "
              "Do not include an explanation or other text.")
    options = "\n".join(f"{k}. {v}" for k, v in zip(question["labels"], question["options"]))
    peers = "not observed" if peer_history is None else [
        {str(j + 1): safe(row[j]) for j in range(3) if j != agent} for row in peer_history]
    user = (question["question"] + "\nOptions:\n" + options +
            "\nYour previous answers (oldest to newest): " + json.dumps([safe(v) for v in own]) +
            ".\nRecorded peer answers (oldest to newest): " + json.dumps(peers) + ".\nChoose your answer.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def benchmark_job(model, phase, question, channel, step, agent, history, donor=None, sample=None):
    ident = f"{phase}/benchmark/{model}/{question['id']}/{channel}/s{step:02d}/a{agent}"
    if sample is not None:
        ident += f"/draw{sample:02d}"
    own = [row[agent] for row in history]
    peers = history if channel == "live" else donor if channel == "replay" else None
    return {"id": ident, "study": "benchmark", "model": model, "phase": phase,
            "question_id": question["id"], "category": question["category"], "channel": channel,
            "step": step, "agent": agent, "sample": sample, "seed": seed_for(ident),
            "messages": benchmark_messages(question, agent, own, peers),
            "schema": answer_schema(question["labels"]), "output_key": "answer", "labels": question["labels"]}


def replication_job(phase, block, channel, step, agent, history, donor=None):
    ident = f"{phase}/replication/opus46/b{block:03d}/{channel}/s{step:02d}/a{agent}"
    config = block_config(block, "divergent")
    return {"id": ident, "study": "replication", "model": "opus46", "phase": phase,
            "block": block, "channel": channel, "step": step, "agent": agent,
            "seed": seed_for(ident),
            "messages": legacy_prompt(config, agent, step, history, channel, donor_rounds=donor),
            "schema": legacy_schema(config["action_order"]), "output_key": "action", "labels": list(ACTIONS)}
