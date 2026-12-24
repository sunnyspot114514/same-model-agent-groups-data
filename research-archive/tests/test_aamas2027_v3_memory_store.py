import json
import pytest

from experiments.aamas2027.run import Store
from experiments.aamas2027_v3.design import job
from experiments.aamas2027_v3.run import choose, stage_jobs
from scripts.aamas2027_setup.resume_low_memory_v3 import LeanStore
from scripts.aamas2027_setup.resume_completion_v3 import payload_for


def test_complete_export_and_resume_are_identical(tmp_path):
    stores = [Store(tmp_path/'original.sqlite'), LeanStore(tmp_path/'lean.sqlite')]
    records = [{'id': name, 'parsed': {'value': value, 'status': 'VALID'},
                'ledger_cny_upper': .031234, 'channel': 'live',
                'attempts': [{'events': [{'delta': '原始流\n' * 2000}], 'usage': {'completion_tokens': 8192}}]}
               for name, value in [('z', 'A'), ('a', 'C')]]
    for store in stores:
        for record in records:
            store.put(record)
        with pytest.raises(RuntimeError, match='duplicate'):
            store.put(records[0])
    assert all('attempts' not in r for r in stores[1].cache.values())
    for n, store in enumerate(stores):
        store.export(tmp_path/f'{n}.jsonl')
    assert (tmp_path/'0.jsonl').read_bytes() == (tmp_path/'1.jsonl').read_bytes()
    resumed = LeanStore(tmp_path/'lean.sqlite')
    assert resumed.cache == stores[1].cache
    resumed.export(tmp_path/'resumed.jsonl')
    assert (tmp_path/'resumed.jsonl').read_bytes() == (tmp_path/'0.jsonl').read_bytes()
    assert [json.loads(x) for x in (tmp_path/'1.jsonl').read_text(encoding='utf-8').splitlines()] == sorted(records, key=lambda r: r['id'])


def test_continuation_prompts_and_payloads_are_identical(tmp_path):
    stores = [Store(tmp_path/'full.sqlite'), LeanStore(tmp_path/'light.sqlite')]
    profile = 'deepseek_official'
    question = {'id': 'fixture', 'source_id': 0, 'category': 'fixture',
                'question': 'Synthetic storage test only.', 'labels': ['A', 'B', 'C'],
                'options': ['one', 'two', 'three']}
    for store in stores:
        for a, value in enumerate(['A', 'A', 'B']):
            store.put({**job(profile, question, 'initial', 0, a),
                       'parsed': {'status': 'VALID', 'value': value}, 'ledger_cny_upper': .01,
                       'attempts': [{'events': [{'private_stream_fixture': 'x' * 10000}]}]})
    assert choose(stores[0], profile, [question]) == choose(stores[1], profile, [question])
    for step in (1, 2):
        plans = [stage_jobs(s, profile, [question], step) for s in stores]
        assert plans[0] == plans[1]
        assert [payload_for(j) for j in plans[0]] == [payload_for(j) for j in plans[1]]
        if step == 1:
            for store, jobs in zip(stores, plans):
                for item in jobs:
                    value = ['B', None, 'C'][item['agent']]
                    store.put({**item, 'parsed': {'status': 'VALID' if value else 'INVALID', 'value': value},
                               'ledger_cny_upper': .02, 'attempts': [{'events': []}]})
    assert sum(r['ledger_cny_upper'] for r in stores[0].cache.values()) == sum(r['ledger_cny_upper'] for r in stores[1].cache.values())
