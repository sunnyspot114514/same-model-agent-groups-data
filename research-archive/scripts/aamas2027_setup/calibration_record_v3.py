"""Export or check a minimal excluded-calibration record; never call a provider."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ('deepseek_official', 'glm_zai_agent_assembled')
DEST = 'results/aamas2027_v3_calibration'


def summarize(records):
    assert set(row['profile'] for row in records) == set(PROFILES)
    summaries = {}
    for profile in PROFILES:
        rows = [row for row in records if row['profile'] == profile]
        assert len({row['id'] for row in rows}) == len(rows)
        statuses = dict(sorted(Counter(row['status'] for row in rows).items()))
        errors = [row for row in rows if row['status'] == 'ENDPOINT_ERROR']
        summaries[profile] = {
            'planned_calls': 126, 'recorded_calls': len(rows),
            'not_started_calls': 126-len(rows), 'statuses': statuses,
            'median_recorded_call_seconds': statistics.median(row['elapsed_seconds'] for row in rows),
            'execution_status': 'endpoint_stop' if errors else 'complete',
            'endpoint_error_attempt_http_statuses': [row['attempt_http_statuses'] for row in errors],
            'response_models': dict(sorted(Counter(row['response_model'] or 'unavailable' for row in rows).items())),
        }
    assert summaries['glm_zai_agent_assembled']['statuses'] == {'INVALID': 2, 'VALID': 124}
    assert summaries['deepseek_official']['statuses'] == {'VALID': 126}
    return {
        'scope': 'Excluded GLM/DeepSeek interface calibration for the formal deployments: initial answers only; no treatment branches or interaction-effect estimates',
        'candidate_questions': 42, 'initial_draws_per_question': 3, 'treatment_branches_run': 0,
        'included_in_formal_results': False,
        'latency_definition': 'Median elapsed_seconds across all committed call records, including failures and retries; not a controlled latency comparison',
        'glm_assembly': 'The first GLM session produced two responses before a CLI event-assembly fix; they were reassembled from saved events without new calls and counted once. The remaining 124 responses were generated after this transport-only fix.',
        'data_limit': 'Only status, timing and identifiers are distributed here, with HTTP-attempt metadata for DeepSeek only; GLM uses a CLI. Full calibration responses and reasoning streams are not included.',
        'profiles': summaries,
    }


def main(data_root, export):
    data_root = Path(data_root).resolve()
    dest = data_root/DEST
    if export:
        records = []
        for profile in PROFILES:
            source = data_root/'results/aamas2027_provider_pilot'/profile
            rows = [json.loads(line) for line in (source/'calls.jsonl').open(encoding='utf-8')]
            for row in rows:
                records.append({
                    'id': row['id'], 'profile': profile, 'question_id': row['question_id'],
                    'status': row['parsed']['status'], 'elapsed_seconds': row['elapsed_seconds'],
                    'response_model': row.get('response_model'),
                    'attempt_http_statuses': [a.get('http_status') for a in row['attempts']],
                })
            original = json.loads((source/'summary.json').read_text(encoding='utf-8'))
            assert len(rows) == original['completed_calls']
            assert Counter(row['parsed']['status'] for row in rows) == original['statuses']
            assert statistics.median(row['elapsed_seconds'] for row in rows) == original['median_seconds']
        records.sort(key=lambda row: (row['profile'], row['id']))
        dest.mkdir(parents=True, exist_ok=True)
        (dest/'records.jsonl').write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in records), encoding='utf-8')
        report = summarize(records)
        report['records_sha256'] = hashlib.sha256((dest/'records.jsonl').read_bytes()).hexdigest()
        (dest/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    records = [json.loads(line) for line in (dest/'records.jsonl').open(encoding='utf-8')]
    actual = summarize(records)
    actual['records_sha256'] = hashlib.sha256((dest/'records.jsonl').read_bytes()).hexdigest()
    assert actual == json.loads((dest/'summary.json').read_text(encoding='utf-8'))
    print(json.dumps({'calibration_summary_verified': True, 'records': len(records),
                      'treatment_branches': 0, 'profiles': actual['profiles']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--export-local', action='store_true', help='Export from private local pilot records; no generation')
    args = parser.parse_args()
    main(args.data_root, args.export_local)
