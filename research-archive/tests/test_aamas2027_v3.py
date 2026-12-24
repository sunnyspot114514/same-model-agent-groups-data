from copy import deepcopy
import json
from types import SimpleNamespace
import pytest

from experiments.aamas2027_v3.design import job, messages, initial_status, ARMS
from experiments.aamas2027_v3.run import choose, stage_jobs

Q = {'id': 'test-demo', 'source_id': 100000, 'category': 'math', 'question': '2+2?',
     'options': ['4', '5', '6'], 'labels': ['A', 'B', 'C']}


def test_public_schema_rejects_gold_and_private_reasoning():
    for key in ('answer', 'cot_content', 'answer_index'):
        with pytest.raises(AssertionError):
            messages({**Q, key: 'A'}, 0, [])


def test_disagreement_requires_three_valid_answers():
    assert initial_status(['A', 'B', 'A'], ['VALID']*3) == 'discordant'
    assert initial_status(['A', 'A', 'A'], ['VALID']*3) == 'unanimous'
    assert initial_status(['A', None, 'B'], ['VALID', 'TRUNCATED', 'VALID']) == 'invalid'
    assert initial_status(['A', 'B'], ['VALID']*2) == 'incomplete'


def test_source_label_changes_only_one_field_at_matched_first_exposure():
    initial = [['A', 'B', 'C']]
    social = messages(Q, 0, ['A'], initial)
    neutral = messages(Q, 0, ['A'], initial, True)
    assert social[0] == neutral[0]
    assert social[1]['content'].replace('other participants', 'recorded entries') == neutral[1]['content']
    assert '{"2": "B", "3": "C"}' in social[1]['content']
    assert '{"1":' not in social[1]['content']
    assert 'not provided' in messages(Q, 0, ['A'])[1]['content']


def fake_record(j, value, status='VALID'):
    return {**j, 'parsed': {'value': value, 'status': status, 'strict_json': True, 'format': 'json'}}


def test_screening_uses_queue_order_and_excludes_invalids(monkeypatch):
    import experiments.aamas2027_v3.run as run
    monkeypatch.setattr(run, 'TARGET', 1)
    qs = [{**Q, 'id': f'test-{i}'} for i in range(4)]
    cache = {}
    for i, values in enumerate([['A', 'A', 'A'], ['A', None, 'B'], ['A', 'B', 'A'], ['A', 'C', 'C']]):
        for a, v in enumerate(values):
            j = job('deepseek_official', qs[i], 'initial', 0, a)
            cache[j['id']] = fake_record(j, v, 'INVALID' if v is None else 'VALID')
    result = choose(SimpleNamespace(cache=cache), 'deepseek_official', qs)
    assert result == {'selected_question_ids': ['test-2'], 'prefix_questions': 3,
                      'prefix_statuses': {'unanimous': 1, 'invalid': 1, 'discordant': 1}}


def test_replay_never_receives_own_donor_slot_or_current_round():
    profile = 'glm_zai_agent'
    cache = {}
    for a, v in enumerate(['A', 'B', 'C']):
        j = job(profile, Q, 'initial', 0, a)
        cache[j['id']] = fake_record(j, v)
    store = SimpleNamespace(cache=cache)
    first = stage_jobs(store, profile, [Q], 1)
    assert len(first) == 12
    values = {'independent': ['A', 'A', 'B'], 'live': ['C', 'C', 'C'],
              'replay': ['B', 'B', 'B'], 'neutral_replay': ['A', 'A', 'A']}
    for j in first:
        cache[j['id']] = fake_record(j, values[j['channel']][j['agent']])
    second = stage_jobs(store, profile, [Q], 2)
    for j in second:
        text = j['messages'][1]['content']
        if j['channel'] == 'independent':
            assert 'Answer source: not provided' in text
        else:
            assert text.count('"C"') >= 2
            records = json.loads(text.split('Available answer records (oldest to newest): ')[1].split('.\nChoose')[0])
            assert str(j['agent']+1) not in records[-1]
            assert set(records[-1].values()) == {'C'}
        assert len(json.loads(text.split('Your previous answers (oldest to newest): ')[1].split('.\nAnswer source:')[0])) == 2


def test_deepseek_budget_gate_precedes_network(monkeypatch, tmp_path):
    from experiments.aamas2027.run import Store
    from experiments.aamas2027_v3.transport import Client
    store = Store(tmp_path/'calls.sqlite')
    client = Client('deepseek_official', {'DEEPSEEK_API_KEY': 'synthetic'}, store, tmp_path)
    client.spent = 80
    monkeypatch.setattr('requests.post', lambda *a, **k: pytest.fail('Network forbidden'))
    client.call(job('deepseek_official', Q, 'initial', 0, 0))
    assert not store.cache and client.stop.is_set() and not list((tmp_path/'inflight').glob('*.json'))


def test_response_invalidity_is_committed_once_without_retry(monkeypatch, tmp_path):
    from experiments.aamas2027.run import Store
    from experiments.aamas2027_v3.transport import Client
    store = Store(tmp_path/'calls.sqlite')
    client = Client('glm_zai_agent', {'GLM_API_KEY': 'synthetic'}, store, tmp_path)
    count = []
    def result(j):
        count.append(j['id'])
        return {'response_models': ['glm-5.3-flash']}, 'The answer is A', 'end_turn', {}, False
    monkeypatch.setattr(client, 'glm', result)
    j = job('glm_zai_agent', Q, 'initial', 0, 0)
    client.call(j)
    assert len(count) == 1 and store.cache[j['id']]['parsed']['status'] == 'INVALID'


def test_constant_sample_uncertainty_not_zero_width():
    from experiments.aamas2027_v3.analyze import estimate
    result = estimate([0.]*100, 'constant', (-1, 1))
    assert result['mean'] == 0 and result['ci'][0] < 0 < result['ci'][1]
    assert result['ci_method'] == 'constant_sample_hoeffding_bound'


def test_full_workflow_resumes_without_repeating_committed_calls(monkeypatch, tmp_path):
    import experiments.aamas2027_v3.run as run
    import threading
    from experiments.aamas2027_provider_pilot.run import now
    calls = []
    class FakeClient:
        def __init__(self, profile, keys, store, out):
            self.store, self.profile = store, profile
            self.stop, self.reason = threading.Event(), None
        def call(self, j):
            calls.append(j['id'])
            self.store.put({**fake_record(j, 'A' if j['agent'] != 1 else 'B'),
                            'started': now(), 'timestamp': now(), 'ledger_cny_upper': 0.})
    monkeypatch.setattr(run, 'OUT', tmp_path)
    monkeypatch.setattr(run, 'Client', FakeClient)
    monkeypatch.setattr(run, 'TARGET', 2)
    monkeypatch.setattr(run, 'SCREEN_CAP', 4)
    monkeypatch.setattr(run, 'BATCH_QUESTIONS', 4)
    (tmp_path/'manifest.json').write_text('{}')
    qs = [{**deepcopy(Q), 'id': f'test-{i}'} for i in range(4)]
    run.run_profile('deepseek_official', {}, qs)
    assert len(calls) == 4*3+2*30
    choice = json.loads((tmp_path/'deepseek_official/selection.json').read_text())
    assert choice['overrun_questions'] == 2
    run.run_profile('deepseek_official', {}, qs)
    assert len(calls) == 72 and len(set(calls)) == 72
