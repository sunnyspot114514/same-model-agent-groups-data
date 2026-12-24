"""Bounded, resumable initial-disagreement pilot; never a formal effect test."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import threading
import time

import requests
from dotenv import dotenv_values

from experiments.aamas2027.run import Store
from experiments.aamas2027_v2.design import benchmark_messages, parse_output

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUT = ROOT / 'results/aamas2027_nvidia_pilot/screening'
VERSION = 'nvidia-initial-disagreement-pilot-v1'
URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
MODELS = {
    'kimi_k3': {'model': 'moonshotai/kimi-k3', 'reasoning_effort': 'low'},
    'deepseek_v41_flash': {'model': 'deepseek-ai/deepseek-v4.1-flash', 'top_p': .95},
    'glm53_flash': {'model': 'z-ai/glm-5.3-flash', 'reasoning_effort': 'low'},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def seed(*parts):
    return int(hashlib.sha256('|'.join(map(str, (VERSION, *parts))).encode()).hexdigest()[:16], 16)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def prepare():
    import pyarrow.parquet as pq
    source = ROOT / 'results/aamas2027_v2/setup/data_validation-00000-of-00001.parquet'
    excluded = json.loads((ROOT / 'experiments/aamas2027_v2/data/pilot_questions.json').read_text(encoding='utf-8'))
    excluded_ids = {q['source_id'] for q in excluded}
    rows = [r for r in pq.read_table(source).to_pylist() if r['question_id'] not in excluded_ids]
    selected = []
    for cat in sorted({r['category'] for r in rows}):
        candidates = sorted((r for r in rows if r['category'] == cat), key=lambda r: seed('question', cat, r['question_id']))
        assert len(candidates) >= 3
        selected.extend(candidates[:3])
    public, scoring = [], {}
    for r in selected:
        order = [i for i, option in enumerate(r['options']) if option != 'N/A']
        random.Random(seed('options', r['question_id'])).shuffle(order)
        labels = [chr(65 + i) for i in range(len(order))]
        ident = f"validation-{r['question_id']:05d}"
        public.append({'id': ident, 'source_id': r['question_id'], 'category': r['category'],
                       'question': r['question'], 'options': [r['options'][i] for i in order], 'labels': labels})
        scoring[ident] = {'answer': labels[order.index(r['answer_index'])], 'option_order': order}
    objects = {'questions.json': public, 'scoring.json': scoring,
               'provenance.json': {'dataset': 'TIGER-Lab/MMLU-Pro', 'revision': 'b189ec765aa7ed75c8acfea42df31fdae71f97be',
                                   'split': 'validation', 'source_sha256': sha(source), 'excluded_source_ids': sorted(excluded_ids),
                                   'selected_n': len(public), 'category_counts': dict(Counter(q['category'] for q in public))}}
    for name, obj in objects.items():
        path = HERE / 'data' / name
        if path.exists():
            assert json.loads(path.read_text(encoding='utf-8')) == obj, 'Prepared data changed'
        else:
            save(path, obj)
    assert len(public) == 42
    return public


def job_for(model, question, agent):
    return {'id': f"{VERSION}/{model}/{question['id']}/a{agent}", 'phase': 'excluded_feasibility_pilot',
            'model': model, 'question_id': question['id'], 'category': question['category'], 'agent': agent,
            'labels': question['labels'], 'messages': benchmark_messages(question, agent, [])}


def payload_for(job):
    return {**MODELS[job['model']], 'messages': job['messages'], 'stream': False,
            'temperature': 1.0, 'max_tokens': 8192}


def panel_status(records):
    if len(records) != 3 or {r['agent'] for r in records} != {0, 1, 2}:
        return 'incomplete'
    if not all(r['parsed']['status'] == 'VALID' and r['parsed']['value'] is not None for r in records):
        return 'invalid'
    return 'discordant' if len({r['parsed']['value'] for r in records}) > 1 else 'unanimous'


def summarize(records, planned=378):
    result = {'timestamp': now(), 'phase': 'excluded_feasibility_pilot', 'planned_calls': planned,
              'completed_calls': len(records), 'complete': len(records) == planned, 'models': {}}
    for model in MODELS:
        subset = [r for r in records if r['model'] == model]
        panels = defaultdict(list)
        for r in subset:
            panels[r['question_id']].append(r)
        states = Counter(panel_status(v) for v in panels.values())
        latencies = [r['elapsed_seconds'] for r in subset]
        result['models'][model] = {
            'calls': len(subset), 'statuses': dict(Counter(r['parsed']['status'] for r in subset)),
            'panels': dict(states), 'planned_questions': 42,
            'valid_discordant_fraction_of_completed_panels': states['discordant'] / sum(states[k] for k in ('discordant', 'unanimous', 'invalid'))
                if sum(states[k] for k in ('discordant', 'unanimous', 'invalid')) else None,
            'mean_request_seconds': statistics.mean(latencies) if latencies else None,
            'median_request_seconds': statistics.median(latencies) if latencies else None,
            'prompt_tokens': sum((r.get('usage') or {}).get('prompt_tokens', 0) or 0 for r in subset),
            'completion_tokens': sum((r.get('usage') or {}).get('completion_tokens', 0) or 0 for r in subset),
            'api_reported_cost_usd': sum(r['usage']['cost'] for r in subset) if subset and all((r.get('usage') or {}).get('cost') is not None for r in subset) else None,
        }
    return result


class Client:
    def __init__(self, key, store, min_interval=3.):
        self.key, self.store = key, store
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.last_start = 0.
        self.halted = threading.Event()

    def slot(self):
        with self.lock:
            delay = self.last_start + self.min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last_start = time.monotonic()

    def call(self, job):
        if self.halted.is_set():
            return
        payload = payload_for(job)
        record = {**job, 'request': payload, 'started': now(), 'attempts': [],
                  'parsed': {'status': 'TRANSPORT_FAILURE', 'value': None, 'strict_json': False}}
        began = time.monotonic()
        fatal = False
        for attempt in range(3):
            self.slot()
            item = {'attempt': attempt + 1, 'started': now()}
            retry, delay = False, 3 * 2**attempt
            try:
                response = requests.post(URL, json=payload, headers={'Authorization': 'Bearer ' + self.key},
                                         timeout=(15, 180), allow_redirects=False)
                item['http_status'] = response.status_code
                try:
                    body = response.json()
                except ValueError:
                    body = {'error': 'non_json_response'}
                item['response'] = body
                item['headers'] = {k: v for k, v in response.headers.items()
                                   if k.lower() in {'retry-after', 'x-request-id', 'nv-request-id'}}
                if response.status_code == 200 and body.get('choices'):
                    choice = body['choices'][0]
                    text, finish = choice.get('message', {}).get('content'), choice.get('finish_reason')
                    record.update(raw_output=text, finish_reason=finish, usage=body.get('usage'),
                                  response_model=body.get('model'), response=body,
                                  parsed=parse_output(text, finish, 'answer', job['labels']))
                    if body.get('model') != MODELS[job['model']]['model']:
                        record['parsed'] = {'status': 'IDENTITY_MISMATCH', 'value': None, 'strict_json': False}
                        fatal = True
                elif response.status_code == 429 or response.status_code >= 500:
                    retry = True
                    try:
                        delay = min(60., max(delay, float(response.headers.get('Retry-After', delay))))
                    except ValueError:
                        pass
                else:
                    record['parsed']['status'] = 'REQUEST_ERROR'
                    fatal = True
            except requests.RequestException as exc:
                item['error_type'] = type(exc).__name__
                item['response_or_charge_uncertain'] = True
                retry = True
            item['finished'] = now()
            record['attempts'].append(item)
            if not retry or attempt == 2:
                break
            time.sleep(delay)
        record.update(timestamp=now(), elapsed_seconds=time.monotonic() - began)
        safe = json.loads(json.dumps(record, ensure_ascii=False).replace(self.key, '[REDACTED]'))
        self.store.put(safe)
        if fatal or record['parsed']['status'] == 'TRANSPORT_FAILURE':
            self.halted.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    args = parser.parse_args()
    questions = prepare()
    files = list(HERE.glob('*.py')) + [HERE / 'PLAN.md'] + list((HERE / 'data').glob('*.json'))
    files += [ROOT / 'experiments/aamas2027_v2/design.py', ROOT / 'experiments/aamas2027/run.py',
              ROOT / 'experiments/aamas2027/design.py']
    manifest = {'version': VERSION, 'models': MODELS, 'planned_calls': len(questions) * len(MODELS) * 3,
                'max_tokens': 8192, 'temperature': 1., 'concurrency': 2, 'min_start_interval_seconds': 3,
                'session_starting_new_batches_limit_seconds': 1200,
                'hashes': {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}}
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'manifest.json').exists():
        assert json.loads((OUT / 'manifest.json').read_text(encoding='utf-8')) == manifest, 'Frozen pilot changed'
    else:
        save(OUT / 'manifest.json', manifest)
        save(OUT / 'freeze.json', {'timestamp': now(), 'manifest_sha256': sha(OUT / 'manifest.json')})
    if args.prepare_only:
        print(json.dumps({'prepared': True, 'questions': len(questions), 'planned_calls': manifest['planned_calls']}))
        return
    store = Store(OUT / 'calls.sqlite')
    if args.summary_only:
        report = summarize(list(store.cache.values()))
        save(OUT / 'summary.json', report)
        print(json.dumps(report))
        return
    key = dotenv_values(args.env_file).get('NVIDIA_API_KEY')
    if not key or not key.startswith('nvapi-'):
        raise RuntimeError('Missing NVIDIA_API_KEY; no credential value displayed')
    client = Client(key, store)
    # Finish panels in small interleaved batches so slow/partial pilots stay interpretable.
    pairs = [(m, q) for q in questions for m in MODELS]
    random.Random(seed('schedule')).shuffle(pairs)
    jobs = [job_for(m, q, a) for m, q in pairs for a in range(3)]
    pending = [j for j in jobs if j['id'] not in store.cache]
    session = {'started': now(), 'completed_before': len(store.cache), 'stopping_rule': '1200 seconds before new batch'}
    session_began = time.monotonic()
    session_status = 'complete'
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for start in range(0, len(pending), 2):
                if time.monotonic() - session_began >= 1200:
                    session_status = 'wall_clock_checkpoint'
                    break
                for task in as_completed([pool.submit(client.call, j) for j in pending[start:start+2]]):
                    task.result()
                report = summarize(list(store.cache.values()))
                save(OUT / 'summary.json', report)
                store.export(OUT / 'calls.jsonl')
                print(json.dumps({'timestamp': now(), 'completed': len(store.cache), 'planned': len(jobs),
                                  'statuses': dict(Counter(r['parsed']['status'] for r in store.cache.values()))}), flush=True)
                if client.halted.is_set():
                    session_status = 'endpoint_gate'
                    raise RuntimeError('Endpoint/transport gate stopped the pilot; committed records retained')
    finally:
        store.export(OUT / 'calls.jsonl')
        save(OUT / 'summary.json', summarize(list(store.cache.values())))
        session.update(finished=now(), completed_after=len(store.cache), status=session_status,
                       elapsed_seconds=time.monotonic()-session_began)
        with (OUT / 'sessions.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(session) + '\n')
        print(json.dumps(session), flush=True)


if __name__ == '__main__':
    main()
