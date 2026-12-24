import pytest
from experiments.aamas2027_nvidia_pilot.run import job_for, panel_status, payload_for

Q = {'id': 'validation-example', 'source_id': 999, 'category': 'math',
     'question': 'What is 1+1?', 'options': ['2', '3'], 'labels': ['A', 'B']}


def test_invalid_initial_answer_is_not_disagreement():
    records = [{'agent': a, 'parsed': {'status': 'VALID', 'value': v}}
               for a, v in enumerate(['A', 'A', 'B'])]
    assert panel_status(records) == 'discordant'
    records[2]['parsed'] = {'status': 'TRUNCATED', 'value': None}
    assert panel_status(records) == 'invalid'
    assert panel_status(records[:2]) == 'incomplete'


def test_pilot_cannot_send_gold_or_credentials():
    with pytest.raises(AssertionError):
        job_for('kimi_k3', {**Q, 'answer': 'A'}, 0)
    request = payload_for(job_for('kimi_k3', Q, 0))
    assert 'api_key' not in request and 'Authorization' not in request
    assert request['reasoning_effort'] == 'low'
    assert 'not observed' in request['messages'][1]['content']


def test_received_truncation_is_committed_once(monkeypatch, tmp_path):
    from experiments.aamas2027.run import Store
    from experiments.aamas2027_nvidia_pilot.run import Client
    from types import SimpleNamespace
    calls = []
    def response(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {
            'model': 'moonshotai/kimi-k3', 'choices': [
                {'message': {'content': '{"answer":"A"}'}, 'finish_reason': 'length'}]})
    monkeypatch.setattr('requests.post', response)
    store = Store(tmp_path / 'calls.sqlite')
    Client('synthetic-test-key', store, min_interval=0).call(job_for('kimi_k3', Q, 0))
    assert len(calls) == 1
    assert next(iter(store.cache.values()))['parsed']['status'] == 'TRUNCATED'


def test_payment_error_stops_without_retry_and_redacts_echo(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from experiments.aamas2027.run import Store
    from experiments.aamas2027_nvidia_pilot.run import Client
    key = 'synthetic-test-key'
    calls = []
    def response(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=402, headers={}, json=lambda: {'error': 'denied ' + key})
    monkeypatch.setattr('requests.post', response)
    store = Store(tmp_path / 'calls.sqlite')
    client = Client(key, store, min_interval=0)
    client.call(job_for('kimi_k3', Q, 0))
    client.call(job_for('kimi_k3', Q, 1))
    assert client.halted.is_set() and len(calls) == len(store.cache) == 1
    assert key not in json.dumps(store.cache)


def test_stream_joins_only_final_content_and_requires_finish():
    from scripts.aamas2027_setup.nvidia_stream_probe import assemble
    from experiments.aamas2027_v2.design import parse_output
    events = [{'model': 'example', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'private reasoning'}}]},
              {'model': 'example', 'choices': [{'index': 0, 'delta': {'content': '{"answer":'}}]},
              {'model': 'example', 'choices': [{'index': 0, 'delta': {'content': '"B"}'}}]}]
    text, models, finish, usage = assemble(events)
    assert text == '{"answer":"B"}' and models == {'example'}
    assert parse_output(text, finish, 'answer', ['A','B'])['value'] is None
    events.append({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': {'total_tokens': 10}})
    text, models, finish, usage = assemble(events)
    assert parse_output(text, finish, 'answer', ['A','B'])['value'] == 'B'
    assert usage['total_tokens'] == 10
