"""Offline, whole-question audit and prespecified analysis; never calls a model."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.aamas2027_provider_pilot.run import now, save, parse_answer
from scripts.aamas2027_setup.run_glm_calibration import assembled_answer
from scripts.aamas2027_setup.nvidia_stream_probe import assemble
from scripts.aamas2027_setup.analyze_followup import bootstrap, signflip, panel, vote_accuracy, transition
from scripts.aamas2027_setup.analyze_core import holm, write_csv
from .design import ARMS, PROFILES, job
from .run import ROOT, HERE, OUT, filehash, freeze, collect_initial, choose, stage_jobs
from .transport import deepseek_payload


def estimate(values, tag, support=(0, 1)):
    x = np.asarray(values, dtype=float)
    assert len(x) and np.isfinite(x).all()
    ci = bootstrap(x, tag=tag)
    out = {'n': len(x), 'mean': float(x.mean()), 'bootstrap_ci': ci, 'ci': ci,
           'ci_method': 'whole_question_percentile'}
    if np.ptp(x) < 1e-12:
        lo, hi = support
        radius = (hi-lo)*np.sqrt(np.log(40)/(2*len(x)))
        out.update(ci=[max(lo, x.mean()-radius), min(hi, x.mean()+radius)], ci_method='constant_sample_hoeffding_bound')
    return out


def contrast(left, right, metric, tag, test=False):
    values = [a[metric]-b[metric] for a, b in zip(left, right)]
    result = estimate(values, tag, (-1, 1))
    if metric+'_upper' in left[0]:
        result.update(missing_lower=float(np.mean([a[metric]-b[metric+'_upper'] for a, b in zip(left, right)])),
                      missing_upper=float(np.mean([a[metric+'_upper']-b[metric] for a, b in zip(left, right)])))
    if test:
        result.update(signflip(values, tag))
    return result


def audit_profile(profile, questions):
    from types import SimpleNamespace
    folder = OUT/profile
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete', 'Incomplete runs are not primary analysis'
    rows = [json.loads(line) for line in (folder/'calls.jsonl').read_text(encoding='utf-8').splitlines()]
    cache = {r['id']: r for r in rows}
    assert len(cache) == len(rows)
    store = SimpleNamespace(cache=cache)
    selection = json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    selected = [q for q in questions if q['id'] in selection['selected_question_ids']]
    assert choose(store, profile, questions)['selected_question_ids'] == selection['selected_question_ids']
    initial = [r for r in rows if r['channel'] == 'initial']
    computed_digest = hashlib.sha256(json.dumps(sorted(initial, key=lambda r:r['id']), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert computed_digest == selection['screening_records_digest']
    expected = {j['id']: j for q in questions for a in range(3)
                for j in [job(profile, q, 'initial', 0, a)] if j['id'] in cache}
    for q in selected:
        assert collect_initial(store, profile, q)[0] == 'discordant'
        for step in (1, 2):
            for j in stage_jobs(store, profile, [q], step):
                expected[j['id']] = j
        for k in range(6):
            j = job(profile, q, 'vote', 0, k % 3, draw=k)
            expected[j['id']] = j
        initials = [cache[job(profile, q, 'initial', 0, a)['id']] for a in range(3)]
        round1 = [cache[j['id']] for j in stage_jobs(store, profile, [q], 1)]
        round2 = [cache[j['id']] for j in stage_jobs(store, profile, [q], 2)]
        assert max(r['timestamp'] for r in initials) <= min(r['started'] for r in round1)
        assert max(r['timestamp'] for r in round1) <= min(r['started'] for r in round2)
        assert selection['timestamp'] <= min(r['started'] for r in round1)
    assert set(cache) == set(expected)
    assert len(rows) == len(initial)+30*len(selected)
    for r in rows:
        assert all(r[k] == v for k, v in expected[r['id']].items())
        last = r['attempts'][-1]
        if r['parsed']['status'] == 'ENDPOINT_ERROR':
            continue  # Retained failures contribute null, never guessed choices.
        if profile == 'glm_zai_agent':
            text, finish, usage, fatal = assembled_answer(last['events'])
            assert not fatal
            assert last['endpoint'] == 'https://api.z.ai/api/anthropic'
        else:
            assert all(a['request'] == deepseek_payload(r) for a in r['attempts'])
            text, models, finish, usage = assemble(last['events'])
            assert models == {'deepseek-flash'} and last['stream_done']
        assert r['response_model'] == PROFILES[profile]['model']
        assert (r['raw_output'], r['finish_reason'], r['usage']) == (text, finish, usage)
        assert r['parsed'] == parse_answer(text, finish, r['labels'])
    audit = {'passed': True, 'timestamp': now(), 'calls': len(rows), 'selected_n': len(selected),
             'calls_sha256': filehash(folder/'calls.jsonl'), 'selection_sha256': filehash(folder/'selection.json'),
             'shared_initial_and_donor_histories_verified': True, 'round_barriers_verified': True,
             'parsed_statuses': dict(Counter(r['parsed']['status'] for r in rows))}
    save(folder/'audit.json', audit)
    return cache, selected, selection, audit


def analyze():
    freeze()
    questions = json.loads((HERE/'data/questions.json').read_text(encoding='utf-8'))
    # First ensure both completed; do not inspect primary effects while collecting.
    assert all(json.loads((OUT/p/'summary.json').read_text(encoding='utf-8'))['status'] == 'complete' for p in PROFILES)
    scoring = json.loads((HERE/'data/scoring.json').read_text(encoding='utf-8'))
    audits, selections, panels, cells, primaries, secondary, votes, costs, transitions = {}, {}, [], [], [], [], [], [], []
    for profile in PROFILES:
        cache, selected, selection, audit = audit_profile(profile, questions)
        audits[profile], selections[profile] = audit, selection
        if not selected:
            for name in ('live-independent', 'replay-neutral_replay'):
                for metric in ('agreement', 'accuracy'):
                    primaries.append({'profile': profile, 'contrast': name, 'metric': metric,
                                      'n': 0, 'mean': None, 'ci': None, 'p': 1.,
                                      'p_method': 'not_testable_zero_eligible_panels',
                                      'ci_method': 'not_estimable'})
            continue
        index = {}
        for q in selected:
            gold = scoring[q['id']]['answer']
            get = lambda channel, step: [cache[job(profile, q, channel, step, a)['id']]['parsed']['value'] for a in range(3)]
            initial = get('initial', 0)
            for channel, step in [('initial', 0)]+[(c, s) for c in ARMS for s in (1, 2)]:
                values = get(channel, step)
                row = {'profile': profile, 'question_id': q['id'], 'category': q['category'],
                       'channel': channel, 'step': step, 'values': values,
                       **panel(values, gold), **transition(initial, values, gold)}
                panels.append(row)
                index[q['id'], channel, step] = row
            extra = [cache[job(profile, q, 'vote', 0, k % 3, draw=k)['id']]['parsed']['value'] for k in range(6)]
            votes.append({'profile': profile, 'question_id': q['id'], 'vote3': vote_accuracy(initial, gold),
                          'vote9': vote_accuracy(initial+extra, gold),
                          'live3': index[q['id'], 'live', 2]['majority_accuracy'],
                          'valid_nine': sum(v is not None for v in initial+extra)})
        for channel, step in [('initial', 0)]+[(c, s) for c in ARMS for s in (1, 2)]:
            rows = [index[q['id'], channel, step] for q in selected]
            cell = {'profile': profile, 'channel': channel, 'step': step, 'n': len(rows),
                    'invalid_choices': sum(r['invalid'] for r in rows),
                    'complete_panels': sum(r['invalid'] == 0 for r in rows)}
            for metric in ('agreement', 'accuracy', 'wrong_unanimity', 'majority_accuracy'):
                cell[metric] = estimate([r[metric] for r in rows], profile+channel+str(step)+metric)
                if metric+'_upper' in rows[0]:
                    cell[metric]['missing_upper'] = float(np.mean([r[metric+'_upper'] for r in rows]))
            cells.append(cell)
            if step == 2:
                totals = {k: sum(r[k] for r in rows) for k in transition([None]*3, [None]*3, 'A')}
                transitions.append({'profile': profile, 'channel': channel, **totals})
        complete_q = [q for q in selected if all(index[q['id'], c, s]['invalid'] == 0 for c in ARMS for s in (1, 2))]
        for lhs, rhs in [('live', 'independent'), ('replay', 'neutral_replay'), ('replay', 'independent'), ('live', 'replay')]:
            a, b = [[index[q['id'], c, 2] for q in selected] for c in (lhs, rhs)]
            for metric in ('agreement', 'accuracy', 'wrong_unanimity', 'majority_accuracy'):
                is_primary = (lhs, rhs) in [('live', 'independent'), ('replay', 'neutral_replay')] and metric in ('agreement', 'accuracy')
                tag = profile+lhs+rhs+metric
                rec = {'profile': profile, 'contrast': lhs+'-'+rhs, 'metric': metric,
                       **contrast(a, b, metric, tag, is_primary)}
                if complete_q:
                    rec['complete_question_sensitivity'] = contrast(
                        [index[q['id'], lhs, 2] for q in complete_q],
                        [index[q['id'], rhs, 2] for q in complete_q], metric, tag+'complete')
                (primaries if is_primary else secondary).append(rec)
        v = [r for r in votes if r['profile'] == profile]
        secondary.append({'profile': profile, 'contrast': 'live3-vote9', 'metric': 'majority_accuracy',
                          **estimate([r['live3']-r['vote9'] for r in v], profile+'vote9', (-1, 1))})
        for channel in ('initial', *ARMS, 'vote'):
            rows = [r for r in cache.values() if r['channel'] == channel]
            costs.append({'profile': profile, 'channel': channel, 'calls': len(rows),
                          'ledger_cny_upper': sum(r.get('ledger_cny_upper', 0) for r in rows),
                          'prompt_tokens': sum((r.get('usage') or {}).get('prompt_tokens', (r.get('usage') or {}).get('input_tokens', 0)) or 0 for r in rows),
                          'completion_tokens': sum((r.get('usage') or {}).get('completion_tokens', (r.get('usage') or {}).get('output_tokens', 0)) or 0 for r in rows)})
    assert len(primaries) == 8
    for row, adjusted in zip(primaries, holm([r['p'] for r in primaries])):
        row['p_holm'] = adjusted
    analysis = {'timestamp': now(), 'audits': audits, 'selections': selections, 'primary': primaries,
                'secondary': secondary, 'cells': cells, 'transitions': transitions, 'cost': costs}
    dest = OUT/'analysis'
    save(dest/'analysis.json', analysis)
    for name, rows in [('primary', primaries), ('secondary', secondary), ('cells', cells),
                       ('panels', panels), ('votes', votes), ('transitions', transitions), ('cost', costs)]:
        write_csv(dest/(name+'.csv'), rows)
    print(json.dumps({'complete': True, 'primary': primaries}, ensure_ascii=True), flush=True)
    return analysis


if __name__ == '__main__':
    analyze()
