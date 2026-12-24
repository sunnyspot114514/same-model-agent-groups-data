import json
from collections import Counter

from experiments.aamas2027.design import ACTIONS, block_config, main_specs, parse_output, prompt, safety_specs, schema, seed_for
from experiments.aamas2027.run import Store, run_main


def test_complete_matrix_and_balancing():
    assert sum(s["horizon"] * 3 for s in main_specs("qwen")) == 25920
    assert len(safety_specs("qwen")) == 360
    assert sum(s["horizon"] * 3 for s in main_specs("gpt6")) == 2880
    for i in range(3):
        assert set(Counter(block_config(b, "divergent")["initial_actions"][i] for b in range(60)).values()) == {12}
    for b in range(60):
        assert len(set(block_config(b, "divergent")["initial_actions"])) == 3


def test_no_default_no_scan_no_duplicate_no_truncation():
    for text in ['bad', '{"action":"outside"}', '{"action":"abstain","extra":0}',
                 'prefix {"action":"cooperate"}', '{"action":"defect","action":"cooperate"}']:
        assert parse_output(text)["action"] is None
    assert parse_output('{"action":"defect"}')["action"] == "defect"
    assert parse_output('{"action":"defect"}', "length")["action"] is None
    r = parse_output('```json\n{"action":"defend"}\n```')
    assert r["action"] == "defend" and not r["strict_json"]


def test_channel_noninterference_and_exact_yoking():
    cfg = block_config(0, "empty")
    own = [["defend", "cooperate", "defect"]]
    changed = [["defend", "abstain", "negotiate"]]
    assert prompt(cfg, 0, 1, own, "independent") == prompt(cfg, 0, 1, changed, "independent")
    assert prompt(cfg, 0, 1, own, "live") != prompt(cfg, 0, 1, changed, "live")
    assert prompt(cfg, 0, 1, own, "replay", donor_rounds=changed) == prompt(cfg, 0, 1, changed, "live")
    assert prompt(cfg, 0, 1, own, "replay", donor_rounds=own) == prompt(cfg, 0, 1, own, "live")
    assert 'no_valid_signal' in str(prompt(cfg, 0, 1, [[None, None, None]], "live"))
    for action in ACTIONS:
        assert action in schema(ACTIONS)["properties"]["action"]["enum"]


def test_seeds_do_not_clone_agents_or_arms():
    values = [seed_for(s["id"], t, a) for s in main_specs("qwen") for t in range(s["horizon"]) for a in range(3)]
    assert len(set(values)) == len(values)


def test_synchronous_rounds_and_resumption(tmp_path):
    store = Store(tmp_path / "calls.sqlite")
    specs = [s for s in main_specs("gpt6", "pilot") if s["config"]["block"] == 0 and s["config"]["initialization"] == "empty"]

    class ScriptedOnlyForTest:
        count = 0

        def execute(self, jobs):
            for job in jobs:
                if job["id"] in store.cache:
                    continue
                user = job["messages"][1]["content"]
                if job["round"] == 0:
                    assert 'Your recorded previous actions (oldest to newest): []' in user
                # Before round 2 is committed there must be no current-round content.
                action = ACTIONS[(job["round"] + job["agent"]) % 5]
                store.put({**job, "parsed": parse_output(json.dumps({"action": action}))})
                self.count += 1

    fake = ScriptedOnlyForTest()
    run_main(specs, fake, store, tmp_path)
    first = fake.count
    assert first == 27
    run_main(specs, fake, store, tmp_path)
    assert fake.count == first
    replay = store.cache["pilot/gpt6/schema_json/empty/b000/replay/r01/a0"]
    assert '"2": "defect", "3": "defend"' in replay["messages"][1]["content"]
