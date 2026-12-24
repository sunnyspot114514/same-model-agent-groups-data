from scripts.aamas2027_setup.public_v3 import compact_record, canonical_digest


def test_jsonl_preserves_unicode_separators_inside_record(tmp_path):
    import json
    from scripts.aamas2027_setup.public_v3 import read_jsonl
    rows = [{'id': 'one', 'text': 'before\u2028middle\u2029after\u0085end'},
            {'id': 'two', 'text': 'ordinary\nquoted newline'}]
    path = tmp_path/'calls.jsonl'
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    assert read_jsonl(path) == rows


def test_public_export_keeps_final_response_and_omits_machine_and_reasoning_events():
    raw = {'id': 'unit', 'raw_output': '{"answer":"A"}', 'finish_reason': 'end_turn',
           'messages': [{'role': 'user', 'content': 'public question'}],
           'parsed': {'status': 'VALID', 'value': 'A'}, 'usage': {'output_tokens': 10},
           'response_model': 'glm-5.3-flash', 'requested_model': 'glm-5.3-flash',
           'attempts': [{'returncode': 0, 'client_version': '2.1.284',
                         'events': [{'cwd': 'C:/Users/private-name', 'thinking': 'private stream'}],
                         'stderr': 'local path', 'arguments': ['--bare']} ]}
    result = compact_record(raw)
    assert result['raw_output'] == raw['raw_output'] and result['messages'] == raw['messages']
    assert result['parsed'] == raw['parsed'] and result['usage'] == raw['usage']
    assert 'private' not in str(result) and 'stderr' not in result['attempts'][0]
    assert result['attempts'][0]['client_version'] == '2.1.284'
    assert raw['attempts'][0]['events']  # Original records are unchanged.


def test_public_digest_is_order_independent_but_answer_sensitive():
    a = [{'id': 'b', 'raw_output': 'A'}, {'id': 'a', 'raw_output': 'B'}]
    assert canonical_digest(a) == canonical_digest(a[::-1])
    b = [{'id': 'b', 'raw_output': 'B'}, {'id': 'a', 'raw_output': 'B'}]
    assert canonical_digest(a) != canonical_digest(b)


def test_rejected_agent_continuation_keeps_final_answer_evidence_without_reasoning():
    from scripts.aamas2027_setup.run_glm_calibration import assembled_answer
    raw = {'id': 'two-turn', 'profile': 'glm_zai_agent', 'raw_output': None,
           'attempts': [{'events': [
               {'type': 'assistant', 'message': {'id': 'one', 'model': 'glm-5.3-flash',
                   'content': [{'type': 'thinking', 'thinking': 'private reasoning'}]}},
               {'type': 'assistant', 'message': {'id': 'two', 'model': 'glm-5.3-flash',
                   'content': [{'type': 'text', 'text': 'C'}]}},
               {'type': 'result', 'num_turns': 2, 'is_error': False, 'result': 'C', 'stop_reason': 'end_turn'}]}]}
    public = compact_record(raw)
    events = public['attempts'][0]['final_answer_events']
    assert 'private reasoning' not in str(public)
    assert events[-1]['result'] == 'C' and len(events) == 3
    assert assembled_answer(events)[-1]  # Original one-turn rule still rejects it.
