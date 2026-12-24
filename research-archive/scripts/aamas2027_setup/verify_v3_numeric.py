"""Independently recompute outcomes and exact sign-flip tails from final labels."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/aamas2027_v3'
PROFILES = ('deepseek_official', 'glm_zai_agent')
ARMS = ('independent', 'live', 'replay', 'neutral_replay')


def check(x, y):
    assert math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10), (x, y)


def outcomes(labels, gold):
    counts = Counter(x for x in labels if x is not None)
    known_n = sum(counts.values())
    equal_pairs = sum(n*(n-1)//2 for n in counts.values())
    known_pairs = known_n*(known_n-1)//2
    winners = [x for x,n in counts.items() if n == max(counts.values())] if counts else []
    return {'agreement': equal_pairs/3, 'accuracy': counts.get(gold, 0)/3,
            'agreement_upper': (equal_pairs+3-known_pairs)/3,
            'accuracy_upper': (counts.get(gold, 0)+3-known_n)/3,
            'wrong_unanimity': int(known_n == 3 and len(counts) == 1 and gold not in counts),
            'wrong_unanimity_upper': int(not counts or (len(counts) == 1 and gold not in counts)),
            'majority_accuracy': int(gold in winners)/len(winners) if winners else 0., 'invalid': 3-known_n}


def exact_tail(thirds):
    """Integer dynamic program, independent of the Monte Carlo implementation."""
    terms = [int(x) for x in thirds if x]
    ways = {0: 1}
    for value in terms:
        nxt = defaultdict(int)
        for total,count in ways.items():
            nxt[total+value] += count
            nxt[total-value] += count
        ways = nxt
    observed = abs(sum(terms))
    return float(Fraction(sum(n for total,n in ways.items() if abs(total) >= observed), 2**len(terms)))


def main():
    assert all(json.loads((OUT/p/'summary.json').read_text(encoding='utf-8'))['status'] == 'complete' for p in PROFILES)
    analysis = json.loads((OUT/'analysis/analysis.json').read_text(encoding='utf-8'))
    scoring = json.loads((ROOT/'experiments/aamas2027_v3/data/scoring.json').read_text(encoding='utf-8'))
    values, derived, complete, selected = {}, {}, {}, {}
    for profile in PROFILES:
        rows = [json.loads(line) for line in (OUT/profile/'calls.jsonl').open(encoding='utf-8')]
        keys = [(r['question_id'], r['channel'], r['step'], r['agent'], r['draw']) for r in rows]
        assert len(keys) == len(set(keys))
        lookup = {k:r['parsed']['value'] for k,r in zip(keys, rows)}
        selected[profile] = json.loads((OUT/profile/'selection.json').read_text(encoding='utf-8'))['selected_question_ids']
        for q in selected[profile]:
            for channel,step in [('initial', 0)]+[(c,s) for c in ARMS for s in (1,2)]:
                labels = [lookup[q,channel,step,a,None] for a in range(3)]
                values[profile,q,channel,step] = labels
                derived[profile,q,channel,step] = outcomes(labels, scoring[q]['answer'])
        complete[profile] = [q for q in selected[profile] if all(
            None not in values[profile,q,c,s] for c in ARMS for s in (1,2))]
    with (OUT/'analysis/panels.csv').open(encoding='utf-8', newline='') as handle:
        panels = list(csv.DictReader(handle))
    for row in panels:
        key = row['profile'], row['question_id'], row['channel'], int(row['step'])
        assert json.loads(row['values']) == values[key]
        for metric,x in derived[key].items():
            check(x, float(row[metric]))
    assert len(panels) == len(derived)
    for cell in analysis['cells']:
        group = [derived[cell['profile'],q,cell['channel'],cell['step']] for q in selected[cell['profile']]]
        assert cell['n'] == len(group) and cell['invalid_choices'] == sum(r['invalid'] for r in group)
        for metric in ('agreement', 'accuracy', 'wrong_unanimity', 'majority_accuracy'):
            check(sum(r[metric] for r in group)/len(group), cell[metric]['mean'])
    checks = []
    for row in analysis['primary']:
        profile,metric = row['profile'], row['metric']
        left,right = ('live','independent') if row['contrast'] == 'live-independent' else ('replay','neutral_replay')
        diff = [derived[profile,q,left,2][metric]-derived[profile,q,right,2][metric] for q in selected[profile]]
        assert row['n'] == len(diff)
        check(sum(diff)/len(diff), row['mean'])
        thirds = [round(x*3) for x in diff]
        assert all(abs(x*3-y) < 1e-10 for x,y in zip(diff, thirds))
        p_exact = exact_tail(thirds)
        tolerance = 1e-12 if row['p_method'] == 'exact_signflip' else 6*math.sqrt(max(p_exact*(1-p_exact), 1e-5)/100000)+1e-5
        assert abs(row['p']-p_exact) <= tolerance, (row, p_exact)
        if complete[profile]:
            sensitivity = row['complete_question_sensitivity']
            assert sensitivity['n'] == len(complete[profile])
            check(sensitivity['mean'], sum(derived[profile,q,left,2][metric]-derived[profile,q,right,2][metric]
                                         for q in complete[profile])/len(complete[profile]))
        checks.append({'profile': profile, 'contrast': row['contrast'], 'metric': metric,
                       'reported_p': row['p'], 'exact_discrete_signflip_p_for_verification': p_exact,
                       'mc_check_tolerance': tolerance})
    order = sorted(range(8), key=lambda i:analysis['primary'][i]['p'])
    previous = 0.
    for rank,i in enumerate(order):
        previous = min(1., max(previous, (8-rank)*analysis['primary'][i]['p']))
        check(previous, analysis['primary'][i]['p_holm'])
    report = {'passed': True, 'panels_recomputed': len(derived), 'cell_means_verified': len(analysis['cells']),
              'primary_contrasts_verified': 8, 'holm_verified': True,
              'exact_p_checks_are_validation_only': True,
              'reported_inference_keeps_frozen_tests': True, 'p_checks': checks}
    (OUT/'analysis/numeric_verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'p_checks'}))


if __name__ == '__main__':
    main()
