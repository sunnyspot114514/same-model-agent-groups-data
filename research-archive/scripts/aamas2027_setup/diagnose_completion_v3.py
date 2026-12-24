"""Read-only transport/parser audit. Never load gold or calculate peer effects."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027_provider_pilot.run import parse_answer
from scripts.aamas2027_setup.nvidia_stream_probe import assemble
from scripts.aamas2027_setup.run_glm_calibration import assembled_answer
from scripts.aamas2027_setup.public_v3 import gated_answer


def stats(values):
    values = sorted(x for x in values if isinstance(x, (int, float)))
    return None if not values else dict(n=len(values), min=values[0], median=statistics.median(values),
                                      p95=values[int(.95*(len(values)-1))], max=values[-1])


def audit(profile):
    folder = ROOT/'results/aamas2027_v3'/profile
    counts, metrics, examples = Counter(), defaultdict(list), defaultdict(list)
    with sqlite3.connect((folder/'calls.sqlite').as_uri()+'?mode=ro', uri=True) as db:
        for _, raw in db.execute('SELECT id, record FROM calls ORDER BY id'):
            r = json.loads(raw)
            status = r['parsed']['status']
            counts['total'] += 1
            counts['status/'+status] += 1
            counts['channel/'+r['channel']] += 1
            counts['stored_finish/'+str(r.get('finish_reason'))] += 1
            text = r.get('raw_output')
            item = r['attempts'][-1]
            evidence = {'id': r['id'], 'status': status, 'finish': r.get('finish_reason'),
                        'final_text': text[:300] if isinstance(text, str) else text}
            usage = r.get('usage') or {}
            if profile == 'deepseek_official':
                reconstructed, models, finish, source_usage = assemble(item.get('events', []))
                assert reconstructed == (text or '')
                assert finish == r.get('finish_reason')
                assert source_usage == r.get('usage')
                counts['provider_finish/'+str(finish)] += 1
                counts['stream_done/'+str(item.get('stream_done'))] += 1
                reason_chars = sum(len(c.get('delta', {}).get('reasoning_content') or '')
                                   for e in item.get('events', []) for c in e.get('choices', []))
                metrics[status+'/reasoning_chars'].append(reason_chars)
                metrics[status+'/completion_tokens'].append(usage.get('completion_tokens'))
                details = usage.get('completion_tokens_details') or {}
                metrics[status+'/reasoning_tokens'].append(details.get('reasoning_tokens'))
                evidence.update(completion_tokens=usage.get('completion_tokens'), reasoning_chars=reason_chars,
                                reasoning_tokens=details.get('reasoning_tokens'), provider_finish=finish,
                                stream_done=item.get('stream_done'))
            else:
                events = item.get('events', [])
                messages = [e['message'] for e in events if e.get('type') == 'assistant' and 'message' in e]
                finals = [e for e in events if e.get('type') == 'result']
                final = finals[-1] if finals else {}
                cli_text = ''.join(b.get('text', '') for m in messages for b in m.get('content', []) if b.get('type') == 'text')
                ids = {m.get('id') for m in messages}
                counts['provider_message_count/'+str(len(ids))] += 1
                counts['cli_turns/'+str(final.get('num_turns'))] += 1
                counts['cli_finish/'+str(final.get('stop_reason'))] += 1
                counts['cli_subtype/'+str(final.get('subtype'))] += 1
                gate=item.get('single_request_gate')
                if gate:
                    provider_text,provider_finish,provider_usage,fatal=gated_answer(item,r)
                    assert not fatal and (provider_text,provider_finish,provider_usage)==(text,r['finish_reason'],r['usage'])
                    counts['gated_provider_requests/'+str(gate['upstream_requests'])]+=1
                    counts['gated_blocked_recovery/'+str(gate['rejected_recovery_requests'])]+=1
                elif status != 'ENDPOINT_ERROR':
                    assert cli_text == text
                    assert len(ids) == 1
                usage = (r.get('usage') if gate else final.get('usage')) or usage
                metrics[status+'/completion_tokens'].append(usage.get('output_tokens'))
                evidence.update(cli_finish=final.get('stop_reason'), cli_turns=final.get('num_turns'),
                                message_count=len(ids), cli_subtype=final.get('subtype'),
                                cli_output_tokens=usage.get('output_tokens'),
                                message_finishes=[m.get('stop_reason') for m in messages],
                                text_block_count=sum(b.get('type')=='text' for m in messages for b in m.get('content', [])))
                if status == 'ENDPOINT_ERROR':
                    evidence['per_message_text_lengths'] = [sum(len(b.get('text', '')) for b in m.get('content', []) if b.get('type')=='text') for m in messages]
            if isinstance(text, str):
                metrics[status+'/final_chars'].append(len(text))
                counts[status+'/final_text_'+('empty' if not text.strip() else 'nonempty')] += 1
                parsed_normal = parse_answer(text, 'stop', r['labels'])
                if status != 'VALID' and parsed_normal['status'] == 'VALID':
                    counts[status+'/parseable_if_finish_ignored'] += 1
                if status == 'INVALID':
                    counts['INVALID/text_shape/'+('empty' if not text.strip() else 'other')] += 1
            if status != 'VALID' and len(examples[status]) < 8:
                examples[status].append(evidence)
    return {'profile': profile, 'counts': dict(counts), 'metrics': {k: stats(v) for k,v in metrics.items()},
            'examples': dict(examples), 'gold_loaded': False, 'primary_effects_inspected': False}


def main():
    report = {'timestamp': datetime.now(timezone.utc).isoformat(), 'profiles': [audit(p) for p in ('deepseek_official', 'glm_zai_agent')]}
    out = ROOT/'output/aamas2027_v3/completion_diagnostic.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
