from copy import deepcopy
from scripts.aamas2027_setup.resume_glm_v3 import assemble_with_turn_limit, bounded_subprocess, CLI


def events():
    return [{'type': 'assistant', 'message': {'id': 'one', 'model': 'glm-5.3-flash',
              'content': [{'type': 'text', 'text': '{"answer":"A"}'}]}},
            {'type': 'result', 'subtype': 'error_max_turns', 'num_turns': 1, 'is_error': True,
             'stop_reason': 'max_tokens', 'usage': {'output_tokens': 8192}}]


def test_limit_output_never_becomes_valid_answer():
    from experiments.aamas2027_provider_pilot.run import parse_answer
    text, finish, usage, fatal = assemble_with_turn_limit(events())
    assert not fatal and usage['output_tokens'] == 8192
    assert parse_answer(text, finish, ['A', 'B'])['status'] == 'TRUNCATED'


def test_multiple_turns_and_tool_use_are_still_rejected():
    rows = events()
    second = deepcopy(rows[0]); second['message']['id'] = 'two'
    assert assemble_with_turn_limit([rows[0], second, rows[1]])[-1]
    rows[0]['message']['content'].append({'type': 'tool_use'})
    assert assemble_with_turn_limit(rows)[-1]


def test_successful_single_turn_rule_is_unchanged():
    rows = events()
    rows[-1].update(subtype='success', is_error=False, stop_reason='end_turn', result='{"answer":"A"}')
    assert assemble_with_turn_limit(rows) == ('{"answer":"A"}', 'end_turn', {'output_tokens': 8192}, False)


def test_only_limit_flag_is_added_and_stdin_is_preserved(monkeypatch):
    import scripts.aamas2027_setup.resume_glm_v3 as module
    captured = []
    monkeypatch.setattr(module, 'NATIVE_RUN', lambda command, **kw: captured.append((command, kw)))
    command = [str(CLI), '--model', 'glm-5.3-flash', '--system-prompt', 'unchanged']
    bounded_subprocess(command, input='public question', env={'TOKEN': 'test-only'})
    assert captured == [(command+['--max-turns', '1'], {'input': 'public question', 'env': {'TOKEN': 'test-only'}})]
    assert '--max-turns' not in command
