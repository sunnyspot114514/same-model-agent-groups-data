"""Offline reconstruction of every follow-up request; no model calls."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027_v2.design import MODELS, digest, parse_output
from experiments.aamas2027_v2.run import benchmark, replication, collect_hashes
from experiments.aamas2027_v2.transport import Transport


class ReadOnlyStore:
    def __init__(self, records):
        self.cache = records
    def export(self, path):
        pass


class Reconstruct:
    def __init__(self, records):
        self.records, self.seen = records, set()
    def execute(self, jobs):
        for job in jobs:
            assert job['id'] not in self.seen, 'Duplicate scheduled request'
            self.seen.add(job['id'])
            row = self.records[job['id']]
            assert all(row.get(k) == v for k, v in job.items()), 'Request/history mismatch: ' + job['id']
            adapter = Transport.__new__(Transport)
            adapter.local = MODELS[job['model']]['kind'] == 'ollama'
            assert row['request'] == adapter.payload(job), 'Changed generation settings'


def audit(folder):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    freeze = json.loads((folder/'freeze.json').read_text(encoding='utf-8'))
    assert freeze['manifest_sha256'] == digest(manifest)
    assert manifest['hashes'] == collect_hashes(), 'Frozen source/data drift'
    assert summary['complete']
    rows = [json.loads(x) for x in (folder/'calls.jsonl').read_text(encoding='utf-8').splitlines()]
    records = {r['id']: r for r in rows}
    assert len(records) == len(rows) == manifest['planned'] == summary['completed']
    assert all(r['phase'] == manifest['phase'] for r in rows)
    assert all(r['started'] >= freeze['timestamp'] for r in rows)
    questions = json.loads((ROOT/'experiments/aamas2027_v2/data'/
                           (manifest['phase']+'_questions.json')).read_text(encoding='utf-8'))
    assert [q['id'] for q in questions] == manifest['questions']
    adapter, store = Reconstruct(records), ReadOnlyStore(records)
    benchmark(manifest['models'], manifest['phase'], questions, adapter, store, folder)
    if manifest['replication']:
        replication(manifest['phase'], adapter, store, folder)
    assert adapter.seen == set(records)
    statuses, identities, attempts, costs = Counter(), Counter(), 0, Counter()
    for r in rows:
        if r.get('response'):
            assert parse_output(r['raw_output'], r['finish_reason'], r['output_key'], r['labels']) == r['parsed']
            meta = MODELS[r['model']]
            assert r['response']['model'] == meta['name']
            if meta['kind'] == 'api':
                assert r['response']['provider'] == meta['provider_name']
        else:
            assert r['parsed']['value'] is None
            if r['parsed']['status'] == 'REQUEST_ERROR':
                # The frozen runner stopped on the observed OpenRouter admission
                # rejection. Retain the committed null; never fabricate a choice.
                last = r['attempts'][-1]
                assert last['http_status'] == 402
                assert last['response']['error']['code'] == 402
                assert last['response']['error']['metadata']['reason'] == 'in_flight_budget_exhausted'
                assert not last['response'].get('choices') and r['cost'] == 0
            else:
                assert r['parsed']['status'] == 'TRANSPORT_FAILURE'
        assert 'Authorization' not in json.dumps(r['request'])
        statuses[r['parsed']['status']] += 1
        identities[r['model']] += 1
        attempts += len(r['attempts'])
        costs['conservative_ledger'] += r['cost']
        for attempt in r['attempts']:
            costs['reported_response_usage'] += float((attempt.get('response',{}).get('usage') or {}).get('cost') or 0)
            costs['uncertain_attempts'] += bool(attempt.get('cost_uncertain_reserve_charged'))
    assert summary['valid'] == statuses['VALID']
    assert abs(summary['cost'] - costs['conservative_ledger']) < 1e-8
    result = {'passed': True, 'directory': folder.name, 'phase': manifest['phase'],
              'reconstructed_requests': len(adapter.seen), 'statuses': dict(statuses),
              'model_counts': dict(identities), 'attempts': attempts, 'cost': dict(costs),
              'hashes_match': True, 'calls_sha256': hashlib.sha256((folder/'calls.jsonl').read_bytes()).hexdigest(),
              'first_request': min(r['started'] for r in rows), 'last_response': max(r['timestamp'] for r in rows)}
    if manifest['phase']=='formal' and manifest['replication']:
        from scripts.aamas2027_setup.resumption_provenance import verify
        provenance=json.loads((ROOT/'results/aamas2027_v2/resumption_provenance.json').read_text(encoding='utf-8'))
        result['resumption']=verify(rows,provenance)
    (folder/'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', type=Path, nargs='+')
    for folder in parser.parse_args().folders:
        print(json.dumps(audit(folder), indent=2))
