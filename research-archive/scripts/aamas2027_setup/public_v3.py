"""Portable storage adapter for the frozen v3 statistics; no API or CLI needed.

Public records retain exact prompts, final answers, parsing, usage, requested and
returned identities and timing. Private reasoning streams and machine-specific
agent initialization events are omitted. Statistical functions are unchanged.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027_provider_pilot.run import save, parse_answer, now
from experiments.aamas2027_v3.design import PROFILES, job, ARMS
from experiments.aamas2027_v3.run import choose, collect_initial, stage_jobs
from experiments.aamas2027_v3 import analyze as frozen_analysis
from scripts.aamas2027_setup.run_glm_calibration import assembled_answer
from scripts.aamas2027_setup.resume_glm_v3 import assemble_with_turn_limit
from scripts.aamas2027_setup.glm_gate_v3 import assemble_provider, validate_request


def canonical_digest(records):
    return hashlib.sha256(json.dumps(sorted(records, key=lambda r:r['id']), sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    # Unicode paragraph separators can occur inside a JSON string. Only
    # physical file newlines separate records; str.splitlines() is too broad.
    with Path(path).open(encoding='utf-8') as source:
        return [json.loads(line) for line in source]


def provider_final_events(events):
    result=[]
    for e in events:
        kind=e.get('type')
        if kind=='message_start':
            m=e['message']
            result.append({'type':kind,'message':{k:deepcopy(m.get(k)) for k in ('id','model','usage')}})
        elif kind=='content_block_start' and e.get('content_block',{}).get('type') in {'text','tool_use','server_tool_use'}:
            b=e['content_block'];result.append({'type':kind,'content_block':{k:deepcopy(b[k]) for k in ('type','text') if k in b}})
        elif kind=='content_block_delta' and e.get('delta',{}).get('type')=='text_delta':
            result.append({'type':kind,'delta':deepcopy(e['delta'])})
        elif kind=='message_delta':
            result.append({'type':kind,'delta':{k:deepcopy(e['delta'][k]) for k in ('stop_reason','stop_sequence') if k in e.get('delta',{})},
                           'usage':deepcopy(e.get('usage'))})
        elif kind=='message_stop':result.append({'type':kind})
    return result


def gated_answer(attempt, record, public=False):
    gate=attempt['single_request_gate']
    validate_request(gate['forwarded_request'],record)
    assert gate['upstream_requests']==1 and gate['upstream_endpoint']=='https://api.z.ai/api/anthropic/v1/messages'
    events=gate['provider_final_events'] if public else gate['upstream_events']
    text,models,ids,usage,finish,done,used_tool=assemble_provider(events)
    fatal=(gate['http_status']!=200 or gate['error_type'] is not None or not gate['finished'] or not done or used_tool or
           models!={'glm-5.3-flash'} or None in ids or len(ids)!=1)
    if not fatal and finish=='max_tokens':return text,'length',usage,False
    if not fatal:
        cli_text,cli_finish,_,cli_fatal=assembled_answer(attempt['final_answer_events'] if public else attempt['events'])
        fatal=cli_fatal or cli_text!=text or cli_finish!=finish
    return text,finish,usage,fatal


def compact_record(record):
    keep = ('id', 'profile', 'question_id', 'category', 'channel', 'step', 'agent', 'draw',
            'phase', 'seed', 'labels', 'messages', 'started', 'timestamp', 'ledger_cny_upper',
            'elapsed_seconds', 'raw_output', 'finish_reason', 'usage', 'parsed',
            'requested_model', 'response_model', 'stopped_before_retry')
    result = {k: deepcopy(record[k]) for k in keep if k in record}
    result['storage_profile'] = 'public_final_answer_v1'
    result['attempts'] = []
    for a in record['attempts']:
        fields = ('endpoint', 'http_status', 'attempt', 'finished', 'response_models',
                  'error_type', 'identity_mismatch', 'stream_done', 'ledger_cny_upper',
                  'client_version', 'returncode', 'arguments', 'retry_after_seconds', 'completion_cap_amendment')
        attempt = {k: deepcopy(a[k]) for k in fields if k in a}
        if 'request' in a:
            attempt['request']=deepcopy(a['request'])
        if 'single_request_gate' in a:
            g=a['single_request_gate']
            clean={k:deepcopy(g[k]) for k in ('version','upstream_endpoint','upstream_requests',
                'rejected_recovery_requests','http_status','error_type','finished')}
            clean['forwarded_request']={k:deepcopy(v) for k,v in (g.get('forwarded_request') or {}).items() if k!='metadata'}
            clean['provider_final_events']=provider_final_events(g.get('upstream_events',[]))
            attempt['single_request_gate']=clean
        if record.get('profile') == 'glm_zai_agent':
            # Keep all assistant message IDs and final text, including rejected
            # multi-turn answers. Omit thinking blocks and machine init events.
            answer_events = []
            for e in a.get('events', []):
                if e.get('type') == 'assistant' and 'message' in e:
                    message = e['message']
                    answer_events.append({'type': 'assistant', 'message': {
                        'id': message.get('id'), 'model': message.get('model'),
                        'content': [deepcopy(b) for b in message.get('content', []) if b.get('type') == 'text']}})
                elif e.get('type') == 'result':
                    keep_final = ('type', 'subtype', 'num_turns', 'is_error', 'stop_reason', 'usage')
                    final = {k:deepcopy(e[k]) for k in keep_final if k in e}
                    if not e.get('is_error') or e.get('subtype') == 'error_max_turns':
                        if 'result' in e:
                            final['result'] = deepcopy(e['result'])
                    answer_events.append(final)
            attempt['final_answer_events'] = answer_events
        result['attempts'].append(attempt)
    return result


def export(dest):
    dest = Path(dest).resolve()
    assert dest != ROOT and not ROOT.is_relative_to(dest), 'Use a separate derived workspace'
    for profile in PROFILES:
        source = ROOT/'results/aamas2027_v3'/profile
        summary = json.loads((source/'summary.json').read_text(encoding='utf-8'))
        assert summary['status'] == 'complete'
        target = dest/'results/aamas2027_v3'/profile
        target.mkdir(parents=True, exist_ok=True)
        compact = []
        with (target/'calls.jsonl').open('w', encoding='utf-8', newline='\n') as out:
            for line in (source/'calls.jsonl').open(encoding='utf-8'):
                r = compact_record(json.loads(line))
                compact.append(r)
                out.write(json.dumps(r, ensure_ascii=False)+'\n')
        selection = json.loads((source/'selection.json').read_text(encoding='utf-8'))
        selection.pop('screening_records_digest')
        selection.update(storage_profile='public_final_answer_v1',
                         public_screening_digest=canonical_digest([r for r in compact if r['channel'] == 'initial']))
        save(target/'selection.json', selection)
        save(target/'summary.json', summary)
    save(dest/'PUBLIC_STORAGE_V3.json', {
        'timestamp': now(), 'profile': 'public_final_answer_v1',
        'retained': ['exact experimental messages', 'exact received final text', 'finish reasons',
                     'parsed outcomes', 'model identities', 'usage', 'timestamps', 'attempt statuses'],
        'omitted': ['private reasoning token streams', 'CLI initialization containing local machine paths',
                    'CLI stderr and provider error bodies', 'non-inferential client telemetry'],
        'scientific_responses_changed': False, 'new_responses_generated': False,
        'statistics': 'Frozen v3 statistical functions, with this explicit storage/identity-audit adapter',
        'private_raw_streams_retained_locally': True})


def verify_frozen_sources():
    out = ROOT/'results/aamas2027_v3'
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    freeze = json.loads((out/'freeze.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest() == freeze['manifest_sha256']
    for path, digest in manifest['source_hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    amendment = json.loads((out/'glm_single_turn_amendment.json').read_text(encoding='utf-8'))
    for path,digest in amendment['source_hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    assert amendment['parent_manifest_sha256'] == freeze['manifest_sha256']
    budget = json.loads((out/'deepseek_budget_authorization.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/budget['source_path']).read_bytes()).hexdigest() == budget['source_sha256']
    for name in ('glm_request_gate_amendment.json','completion_cap_amendment.json','format_sensitivity_amendment.json',
                 'memory_cache_amendment.json','glm_transport_resumption.json'):
        amendment=json.loads((out/name).read_text(encoding='utf-8'))
        for path,digest in amendment['source_hashes'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    # An online client binary is not needed to analyze final answers offline.
    return manifest


def audit_public(profile, questions):
    folder = ROOT/'results/aamas2027_v3'/profile
    amendment = json.loads((ROOT/'results/aamas2027_v3/glm_single_turn_amendment.json').read_text(encoding='utf-8'))
    gate_amendment=json.loads((ROOT/'results/aamas2027_v3/glm_request_gate_amendment.json').read_text(encoding='utf-8'))
    cap_amendment=json.loads((ROOT/'results/aamas2027_v3/completion_cap_amendment.json').read_text(encoding='utf-8'))
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete'
    records = read_jsonl(folder/'calls.jsonl')
    cache = {r['id']: r for r in records}
    assert len(cache) == len(records)
    assert all(r['storage_profile'] == 'public_final_answer_v1' for r in records)
    store = SimpleNamespace(cache=cache)
    selection = json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    assert selection['public_screening_digest'] == canonical_digest([r for r in records if r['channel'] == 'initial'])
    assert choose(store, profile, questions)['selected_question_ids'] == selection['selected_question_ids']
    selected = [q for q in questions if q['id'] in selection['selected_question_ids']]
    expected = {j['id']: j for q in questions for a in range(3)
                for j in [job(profile, q, 'initial', 0, a)] if j['id'] in cache}
    for q in selected:
        assert collect_initial(store, profile, q)[0] == 'discordant'
        initial = [cache[job(profile, q, 'initial', 0, a)['id']] for a in range(3)]
        stages = []
        for step in (1, 2):
            planned = stage_jobs(store, profile, [q], step)
            expected.update({j['id']: j for j in planned})
            stages.append([cache[j['id']] for j in planned])
        assert max(r['timestamp'] for r in initial) <= min(r['started'] for r in stages[0])
        assert max(r['timestamp'] for r in stages[0]) <= min(r['started'] for r in stages[1])
        assert selection['timestamp'] <= min(r['started'] for r in stages[0])
        for k in range(6):
            j = job(profile, q, 'vote', 0, k % 3, draw=k)
            expected[j['id']] = j
    assert set(cache) == set(expected)
    for r in records:
        assert all(r[k] == v for k, v in expected[r['id']].items())
        if profile == 'glm_zai_agent':
            amended = r['id'] not in amendment['preexisting_records']
            if amended:
                assert r['started'] > amendment['timestamp']
                assert r['attempts'][-1]['arguments'][-2:] == ['--max-turns', '1']
            gated=r['id'] not in gate_amendment['preexisting_records']
            if gated:
                assert r['started']>gate_amendment['timestamp']
                text,finish,usage,fatal=gated_answer(r['attempts'][-1],r,public=True)
            else:
                assembler = assemble_with_turn_limit if amended else assembled_answer
                text,finish,usage,fatal = assembler(r['attempts'][-1]['final_answer_events'])
            if r['parsed']['status'] != 'ENDPOINT_ERROR':
                assert not fatal
                assert (text,finish,usage) == (r['raw_output'], r['finish_reason'], r['usage'])
            else:
                assert fatal, 'Endpoint failure must be supported by the retained client/provider events'
        else:
            from scripts.aamas2027_setup.resume_completion_v3 import payload_for
            for a in r['attempts']:
                assert a['request']==payload_for(r)
            if r['channel']!='initial':
                assert r['started']>cap_amendment['timestamp']
        if r['parsed']['status'] == 'ENDPOINT_ERROR':
            assert r['parsed']['value'] is None
        else:
            assert r['requested_model'] == PROFILES[profile]['model']
            assert r['response_model'] in (None, r['requested_model'])
            if r['parsed']['status'] == 'VALID':
                assert r['response_model'] == r['requested_model']
            assert r['parsed'] == parse_answer(r['raw_output'], r['finish_reason'], r['labels'])
    audit = {'passed': True, 'timestamp': now(), 'storage_profile': 'public_final_answer_v1',
             'calls': len(records), 'selected_n': len(selected),
             'parsed_statuses': dict(Counter(r['parsed']['status'] for r in records)),
             'calls_sha256': hashlib.sha256((folder/'calls.jsonl').read_bytes()).hexdigest(),
             'source_and_round_barriers_verified': True}
    save(folder/'audit.json', audit)
    return cache, selected, selection, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--export-to', type=Path)
    args = parser.parse_args()
    if args.export_to:
        export(args.export_to)
    else:
        # Replace only the private-stream loader and online binary validation.
        # Measures, contrasts, bootstrap, tests and multiplicity stay frozen.
        frozen_analysis.freeze = verify_frozen_sources
        frozen_analysis.audit_profile = audit_public
        frozen_analysis.analyze()


if __name__ == '__main__':
    main()
