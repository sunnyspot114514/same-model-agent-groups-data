import json
import threading
import pytest
from experiments.aamas2027_v2.design import benchmark_messages, benchmark_job, replication_job, parse_output
from experiments.aamas2027_v2.run import benchmark, replication
from experiments.aamas2027_v2.transport import Store, Transport
from experiments.aamas2027.design import block_config, prompt as old_prompt

Q = {"id": "test-1", "source_id": 1, "category": "math", "question": "Choose the result of 1+1.",
     "options": ["2", "3", "4"], "labels": ["A", "B", "C"]}


def test_gold_never_enters_prompt():
    with pytest.raises(AssertionError):
        benchmark_messages({**Q, "answer": "A"}, 0, [])


def test_peer_history_excludes_focal_slot_and_keeps_unknown():
    s = benchmark_messages(Q, 0, [None], [["A", "B", None]])[1]["content"]
    assert '"1":' not in s
    assert '"2": "B"' in s and '"3": "no_valid_signal"' in s
    assert 'Your previous answers (oldest to newest): ["no_valid_signal"]' in s
    with pytest.raises(AssertionError):
        benchmark_messages(Q, 0, ["A"], [["A", "B", "C"], ["B", "B", "B"]])


def test_first_live_and_replay_exposure_matches():
    history = [["A", "B", "C"]]
    live = benchmark_job("qwen35_4b", "pilot", Q, "live", 1, 0, history)
    replay = benchmark_job("qwen35_4b", "pilot", Q, "replay", 1, 0, history, history)
    assert live["messages"] == replay["messages"]
    assert live["seed"] != replay["seed"]


def test_parser_rejects_ambiguous_and_truncated_outputs():
    for text, reason in [('{"answer":"A","answer":"B"}', "stop"),
                         ('prefix {"answer":"A"}', "stop"),
                         ('{"answer":"A"}', "length"),
                         ('{"answer":"D"}', "stop"),
                         ('{"answer":"A","extra":1}', "stop")]:
        assert parse_output(text, reason, "answer", Q["labels"])["value"] is None
    assert parse_output('```json\n{"answer":"B"}\n```', "stop", "answer", Q["labels"])["value"] == "B"


class Fake:
    def __init__(self, store):
        self.store = store
    def execute(self, jobs):
        for j in jobs:
            if j["id"] not in self.store.cache:
                value = j["labels"][(j["agent"] + j["step"]) % len(j["labels"])]
                self.store.put({**j, "parsed": {"status": "VALID", "value": value, "strict_json": True}})


def test_complete_schedule_and_resume_are_idempotent(tmp_path):
    store = Store(tmp_path / "calls.sqlite")
    adapter = Fake(store)
    benchmark(["qwen35_4b"], "pilot", [Q], adapter, store, tmp_path)
    assert len(store.cache) == 27
    records = list(store.cache.values())
    assert len([r for r in records if r["channel"] in {"initial", "vote"}]) == 9
    benchmark(["qwen35_4b"], "pilot", [Q], adapter, store, tmp_path)
    assert len(store.cache) == 27


def test_replication_keeps_original_task_prompt(tmp_path):
    own = [["cooperate", "defect", "defend"]]
    j = replication_job("pilot", 0, "live", 1, 0, own)
    assert j["messages"] == old_prompt(block_config(0, "divergent"), 0, 1, own, "live")
    store = Store(tmp_path / "calls.sqlite")
    replication("pilot", Fake(store), store, tmp_path)
    assert len(store.cache) == 54


def test_budget_gate_stops_before_network(monkeypatch, tmp_path):
    adapter = Transport.__new__(Transport)
    adapter.local, adapter.key = False, "not-a-real-key"
    adapter.lock = threading.Lock()
    adapter.budget = adapter.spent = adapter.reserved = 0.
    adapter.store = Store(tmp_path / "calls.sqlite")
    def forbidden(*args, **kwargs):
        raise AssertionError("Network must not be reached")
    monkeypatch.setattr("requests.post", forbidden)
    job = benchmark_job("opus46", "pilot", Q, "initial", 0, 0, [])
    with pytest.raises(RuntimeError, match="BUDGET_STOP"):
        adapter.call(job)
    assert adapter.reserved == 0 and not adapter.store.cache
