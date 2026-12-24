"""Execute screening, frozen selection and synchronous matched intervention bundles."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from dotenv import dotenv_values

from experiments.aamas2027.run import Store
from experiments.aamas2027_provider_pilot.run import CLI, now, save
from .design import ARMS, BATCH_QUESTIONS, PROFILES, SCREEN_CAP, TARGET, VERSION, initial_status, job, seed
from .transport import Client, BUDGET_CNY

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUT = ROOT / 'results/aamas2027_v3'


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    dependencies = [
        'experiments/aamas2027/run.py', 'experiments/aamas2027/design.py',
        'experiments/aamas2027_v2/design.py', 'experiments/aamas2027_provider_pilot/run.py',
        'scripts/aamas2027_setup/run_glm_calibration.py', 'scripts/aamas2027_setup/nvidia_stream_probe.py',
        'scripts/aamas2027_setup/prepare_v3_data.py',
        'scripts/aamas2027_setup/analyze_followup.py', 'scripts/aamas2027_setup/analyze_core.py',
        'tests/test_aamas2027_v3.py']
    files = list(HERE.glob('*.py')) + [HERE/'PREANALYSIS.md'] + list((HERE/'data').glob('*.json'))
    files += [ROOT / p for p in dependencies]
    manifest = {'version': VERSION, 'created_utc': now(), 'profiles': PROFILES,
                'target_per_model': TARGET, 'screen_cap_per_model': SCREEN_CAP,
                'deepseek_ledger_cap_cny': BUDGET_CNY, 'max_unique_requests': 22800,
                'source_hashes': {p.relative_to(ROOT).as_posix(): filehash(p) for p in sorted(files)},
                'claude_cli_sha256': filehash(CLI)}
    path = OUT/'manifest.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert all(old[k] == v for k, v in manifest.items() if k != 'created_utc'), 'Frozen protocol changed'
        manifest = old
    else:
        save(path, manifest)
        save(OUT/'freeze.json', {'timestamp': now(), 'manifest_sha256': filehash(path)})
    assert filehash(path) == json.loads((OUT/'freeze.json').read_text(encoding='utf-8'))['manifest_sha256']
    return manifest


def collect_initial(store, profile, q):
    rows = [store.cache.get(job(profile, q, 'initial', 0, a)['id']) for a in range(3)]
    if any(r is None for r in rows):
        return 'incomplete', None
    values = [r['parsed']['value'] for r in rows]
    return initial_status(values, [r['parsed']['status'] for r in rows]), values


def choose(store, profile, questions):
    selected, counts, cutoff = [], Counter(), 0
    for q in questions:
        status, _ = collect_initial(store, profile, q)
        if status == 'incomplete':
            break
        cutoff += 1
        counts[status] += 1
        if status == 'discordant':
            selected.append(q['id'])
            if len(selected) == TARGET:
                break
    return {'selected_question_ids': selected, 'prefix_questions': cutoff, 'prefix_statuses': dict(counts)}


def stage_jobs(store, profile, questions, step):
    jobs = []
    for q in questions:
        status, initial = collect_initial(store, profile, q)
        assert status == 'discordant'
        live_history = [initial]
        if step == 2:
            live_history.append([store.cache[job(profile, q, 'live', 1, a, [initial])['id']]['parsed']['value'] for a in range(3)])
        for channel in ARMS:
            own_history = [initial]
            if step == 2:
                own_history.append([store.cache[job(profile, q, channel, 1, a, [initial], [initial])['id']]['parsed']['value'] for a in range(3)])
            jobs += [job(profile, q, channel, step, a, own_history, live_history) for a in range(3)]
    random.Random(seed(profile, 'update', step, questions[0]['id'])).shuffle(jobs)
    return jobs


def execute(pool, client, store, jobs):
    pending = [j for j in jobs if j['id'] not in store.cache]
    for future in as_completed([pool.submit(client.call, j) for j in pending]):
        future.result()
    return all(j['id'] in store.cache for j in jobs)


def progress(store, profile, questions, stage, status='running'):
    with store.lock:
        records = list(store.cache.values())
    report = {'timestamp': now(), 'profile': profile, 'stage': stage, 'status': status,
              'saved_calls': len(records), 'statuses': dict(Counter(r['parsed']['status'] for r in records)),
              'channels': dict(Counter(r['channel'] for r in records)),
              'ledger_cny_upper': sum(r.get('ledger_cny_upper', 0) for r in records),
              'selection': choose(store, profile, questions)}
    save(OUT/profile/'progress.json', report)
    print(json.dumps({k: report[k] for k in ('timestamp', 'profile', 'stage', 'status', 'saved_calls', 'statuses', 'ledger_cny_upper')} |
                     {'screened_prefix': report['selection']['prefix_questions'],
                      'selected_n': len(report['selection']['selected_question_ids'])}), flush=True)
    return report


def run_profile(profile, keys, questions):
    path = OUT/profile
    store = Store(path/'calls.sqlite')
    # A retained in-flight marker can mean a billed but uncommitted response.
    stale = list((path/'inflight').glob('*.json'))
    for marker in stale:
        ident = json.loads(marker.read_text())['id']
        if ident in store.cache:
            marker.unlink()
        else:
            raise RuntimeError('Uncommitted in-flight request; recovery audit needed')
    client = Client(profile, keys, store, path)
    began, stage, status = time.monotonic(), 'screening', 'running'
    def stop_due():
        return client.stop.is_set() or time.monotonic()-began >= 12*3600 or (OUT/'STOP').exists()
    try:
        with ThreadPoolExecutor(max_workers=PROFILES[profile]['concurrency']) as pool:
            if not (path/'selection.json').exists():
                for first in range(0, SCREEN_CAP, BATCH_QUESTIONS):
                    if len(choose(store, profile, questions)['selected_question_ids']) >= TARGET or stop_due():
                        break
                    batch = questions[first:first+BATCH_QUESTIONS]
                    jobs = [job(profile, q, 'initial', 0, a) for q in batch for a in range(3)]
                    random.Random(seed(profile, 'screen', first)).shuffle(jobs)
                    done = execute(pool, client, store, jobs)
                    progress(store, profile, questions, stage)
                    if not done or stop_due():
                        break
                choice = choose(store, profile, questions)
                if not stop_due() and (len(choice['selected_question_ids']) == TARGET or choice['prefix_questions'] == SCREEN_CAP):
                    screening = [r for r in store.cache.values() if r['channel'] == 'initial']
                    choice.update(timestamp=now(), target=TARGET, cap=SCREEN_CAP,
                                  completed_screening_questions=len(screening)//3,
                                  overrun_questions=len(screening)//3-choice['prefix_questions'],
                                  source_manifest_sha256=filehash(OUT/'manifest.json'),
                                  screening_records_digest=hashlib.sha256(json.dumps(sorted(screening, key=lambda r:r['id']),
                                      sort_keys=True, ensure_ascii=False).encode()).hexdigest())
                    save(path/'selection.json', choice)
            if not (path/'selection.json').exists():
                status = client.reason or 'screening_checkpoint'
            elif not stop_due():
                selection = json.loads((path/'selection.json').read_text(encoding='utf-8'))
                assert choose(store, profile, questions)['selected_question_ids'] == selection['selected_question_ids']
                selected = [q for q in questions if q['id'] in selection['selected_question_ids']]
                for first in range(0, len(selected), BATCH_QUESTIONS):
                    if stop_due():
                        break
                    batch = selected[first:first+BATCH_QUESTIONS]
                    done = True
                    for step in (1, 2):
                        stage = f'intervention_{first+1}_{first+len(batch)}_round_{step}'
                        done = execute(pool, client, store, stage_jobs(store, profile, batch, step))
                        progress(store, profile, questions, stage)
                        if not done or stop_due():
                            break
                    if not done or stop_due():
                        break
                    vote_jobs = [job(profile, q, 'vote', 0, draw % 3, draw=draw) for q in batch for draw in range(6)]
                    random.Random(seed(profile, 'vote', first)).shuffle(vote_jobs)
                    stage = f'voting_{first+1}_{first+len(batch)}'
                    done = execute(pool, client, store, vote_jobs)
                    progress(store, profile, questions, stage)
                    if not done or stop_due():
                        break
                continuation_count = sum(r['channel'] != 'initial' for r in store.cache.values())
                status = 'complete' if continuation_count == 30*len(selected) else client.reason or 'intervention_checkpoint'
                assert continuation_count <= 30*len(selected)
    except Exception as exc:
        status = type(exc).__name__
        save(path/'execution_error.json', client.sanitize({'timestamp': now(), 'type': status, 'detail': str(exc)}))
        raise
    finally:
        store.export(path/'calls.jsonl')
        report = progress(store, profile, questions, stage, status)
        report['session_seconds'] = time.monotonic()-began
        save(path/'summary.json', report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--profile', choices=list(PROFILES))
    args = parser.parse_args()
    freeze()
    if args.prepare_only:
        print(json.dumps({'prepared': True, 'target_per_model': TARGET, 'max_unique_requests': 22800}))
        return
    keys = dotenv_values(ROOT/'.env')
    assert all(keys.get(k) for k in ('DEEPSEEK_API_KEY', 'GLM_API_KEY'))
    questions = json.loads((HERE/'data/questions.json').read_text(encoding='utf-8'))
    assert len(questions) == SCREEN_CAP
    profiles = [args.profile] if args.profile else list(PROFILES)
    with ThreadPoolExecutor(max_workers=len(profiles)) as pool:
        for f in as_completed([pool.submit(run_profile, p, keys, questions) for p in profiles]):
            f.result()


if __name__ == '__main__':
    main()
