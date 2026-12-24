"""Post-hoc robustness checks on saved responses; no generation or primary edits."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.aamas2027_setup.verify_v3_numeric import exact_tail, outcomes
from scripts.aamas2027_setup.analyze_followup import bootstrap

PROFILES = ('deepseek_official', 'glm_zai_agent')
ARMS = ('independent', 'live', 'replay', 'neutral_replay')


def attainable_agreement_upper(labels):
    """Concentrating all unknown labels on a largest known category is optimal."""
    assert len(labels) == 3
    counts = Counter(label for label in labels if label is not None)
    missing = labels.count(None)
    pairs = sum(n * (n - 1) // 2 for n in counts.values())
    maximum = max(counts.values(), default=0)
    return (pairs + missing * maximum + missing * (missing - 1) // 2) / 3


def holm(pvalues):
    adjusted = [0.] * len(pvalues)
    running = 0.
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        running = min(1., max(running, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def exact_summary(values):
    thirds = [round(value * 3) for value in values]
    assert all(abs(value * 3 - integer) < 1e-10 for value, integer in zip(values, thirds))
    return {'n': len(values), 'mean': float(np.mean(values)), 'p_exact': exact_tail(thirds)}


def paired_interval(values, tag):
    return bootstrap(values, tag=tag, count=10000)


def analyze(data_root=ROOT, paper_root=None):
    data_root = Path(data_root).resolve()
    paper_root = Path(paper_root or ROOT/'paper/aamas2027_v3').resolve()
    result_root = data_root/'results/aamas2027_v3'
    analysis_path = result_root/'analysis/analysis.json'
    original_hash = hashlib.sha256(analysis_path.read_bytes()).hexdigest()
    analysis = json.loads(analysis_path.read_text(encoding='utf-8'))
    scoring = json.loads((data_root/'experiments/aamas2027_v3/data/scoring.json').read_text(encoding='utf-8'))
    panels, selections, complete, request_check = {}, {}, {}, {}
    coverage = {'forwarded_requests': 0, 'fixed_preamble_requests': 0,
                'intervention_forwarded_requests': 0, 'pre_gate_screening_records': 0}
    pre_gate_selected = set()
    for profile in PROFILES:
        folder = result_root/profile
        assert json.loads((folder/'summary.json').read_text(encoding='utf-8'))['status'] == 'complete'
        selected = json.loads((folder/'selection.json').read_text(encoding='utf-8'))['selected_question_ids']
        selections[profile] = selected
        values, first_messages = {}, {}
        with (folder/'calls.jsonl').open(encoding='utf-8') as stream:
            for physical_line in stream:
                row = json.loads(physical_line)
                if profile == 'glm_zai_agent':
                    gates = [a['single_request_gate'] for a in row['attempts'] if 'single_request_gate' in a]
                    assert len(gates) <= 1
                    if gates:
                        coverage['forwarded_requests'] += 1
                        system = json.dumps(gates[0]['forwarded_request']['system'])
                        coverage['fixed_preamble_requests'] += "You are a Claude agent, built on Anthropic's Claude Agent SDK." in system
                        coverage['intervention_forwarded_requests'] += row['channel'] in ARMS
                    else:
                        assert row['channel'] == 'initial'
                        coverage['pre_gate_screening_records'] += 1
                        if row['question_id'] in selected:
                            pre_gate_selected.add(row['question_id'])
                if row['question_id'] not in selected or row['channel'] not in ARMS:
                    continue
                key = row['question_id'], row['channel'], row['step'], row['agent']
                assert key not in values
                values[key] = row['parsed']['value']
                if row['step'] == 1 and row['channel'] in ('live', 'replay'):
                    first_messages[key] = json.dumps(row['messages'], ensure_ascii=False).encode('utf-8')
        for q in selected:
            for arm in ARMS:
                for step in (1, 2):
                    labels = [values[q, arm, step, agent] for agent in range(3)]
                    panels[profile, q, arm, step] = {'values': labels, **outcomes(labels, scoring[q]['answer'])}
        complete[profile] = [q for q in selected if all(
            panels[profile, q, arm, step]['invalid'] == 0 for arm in ARMS for step in (1, 2))]
        matched = sum(first_messages[q, 'live', 1, a] == first_messages[q, 'replay', 1, a]
                      for q in selected for a in range(3))
        assert matched == 3 * len(selected)
        request_check[profile] = {'matched_task_message_pairs': matched,
                                  'total_pairs': 3 * len(selected),
                                  'provider_request_state_identical_claimed': False}

    with (result_root/'analysis/panels.csv').open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['channel'] == 'initial':
                continue
            actual = panels[row['profile'], row['question_id'], row['channel'], int(row['step'])]
            assert json.loads(row['values']) == actual['values']
            for metric in ('agreement', 'accuracy', 'agreement_upper'):
                assert abs(float(row[metric]) - actual[metric]) < 1e-10

    primary = analysis['primary']
    assert len(primary) == 8
    focus = next(i for i, row in enumerate(primary) if
                 (row['profile'], row['contrast'], row['metric']) ==
                 ('glm_zai_agent', 'live-independent', 'agreement'))

    def differences(row, ids):
        left, right = ('live', 'independent') if row['contrast'] == 'live-independent' else ('replay', 'neutral_replay')
        p, metric = row['profile'], row['metric']
        return [panels[p, q, left, 2][metric] - panels[p, q, right, 2][metric] for q in ids]

    strict = [exact_summary(differences(row, selections[row['profile']])) for row in primary]
    for result, row in zip(strict, primary):
        assert abs(result['mean'] - row['mean']) < 1e-10
    strict_p = [row['p_exact'] for row in strict]
    strict_holm = holm(strict_p)
    diagnostics = [{'name': 'Strict-score exact verification', **strict[focus],
                    'p_holm': strict_holm[focus], 'family': 'Eight original contrasts, exact diagnostic probabilities'}]
    profile = 'glm_zai_agent'
    missing = []
    for q in selections[profile]:
        independent = panels[profile, q, 'independent', 2]
        assert panels[profile, q, 'live', 2]['invalid'] == 0
        if independent['invalid']:
            missing.append({'question_id': q, 'values': independent['values'],
                            'conservative_pair_upper': independent['agreement_upper'],
                            'attainable_label_upper': attainable_agreement_upper(independent['values'])})
    for name, sharp in [('Conservative pair upper bound', False), ('Attainable label upper bound', True)]:
        diff = [panels[profile, q, 'live', 2]['agreement'] - (
            attainable_agreement_upper(panels[profile, q, 'independent', 2]['values']) if sharp
            else panels[profile, q, 'independent', 2]['agreement_upper']) for q in selections[profile]]
        diagnostic = exact_summary(diff)
        family_p = strict_p.copy()
        family_p[focus] = diagnostic['p_exact']
        diagnostics.append({'name': name, **diagnostic, 'p_holm': holm(family_p)[focus],
                            'family': 'Only GLM L-I agreement replaced; seven other exact probabilities held fixed'})
    complete_results = []
    for row in primary:
        complete_results.append({k: row[k] for k in ('profile', 'contrast', 'metric')} |
                                exact_summary(differences(row, complete[row['profile']])))
    for row, adjusted in zip(complete_results, holm([r['p_exact'] for r in complete_results])):
        row['p_holm'] = adjusted
    diagnostics.append({'name': 'Complete-update questions', **{
        k: complete_results[focus][k] for k in ('n', 'mean', 'p_exact', 'p_holm')},
        'family': 'All eight contrasts recomputed on complete-update subsets'})

    first_update = []
    for profile in PROFILES:
        diff = [panels[profile, q, 'live', 1]['agreement'] - panels[profile, q, 'replay', 1]['agreement']
                for q in selections[profile]]
        live_independent = [panels[profile, q, 'live', 1]['agreement'] - panels[profile, q, 'independent', 1]['agreement']
                            for q in selections[profile]]
        tag = 'posthoc-first-update-'+profile
        first_update.append({'profile': profile, 'n': len(diff), 'L_minus_R': float(np.mean(diff)),
                             'ci': paired_interval(diff, tag), 'bootstrap_tag': tag, 'bootstrap_resamples': 10000,
                             'L_minus_I': float(np.mean(live_independent)), **request_check[profile]})

    coverage['selected_panels_with_pre_gate_initial_answers'] = len(pre_gate_selected)
    assert coverage == {'forwarded_requests': 3388, 'fixed_preamble_requests': 3388,
                        'intervention_forwarded_requests': 2400, 'pre_gate_screening_records': 1628,
                        'selected_panels_with_pre_gate_initial_answers': 76}
    report = {'purpose': 'Post-hoc robustness and identical-prompt diagnostics after completed-study review',
              'glm_forwarded_request_coverage': coverage,
              'bootstrap_implementation': 'scripts.aamas2027_setup.analyze_followup.bootstrap; existing frozen function',
              'bootstrap_seed_rule': '20260929 + int(sha256(tag).hexdigest()[:8], 16)', 
              'new_generation': False, 'changes_primary_inference': False,
              'sensitivity_families_are_not_new_discovery_families': True,
              'primary_test_results_sha256': hashlib.sha256(
                  json.dumps(primary, sort_keys=True).encode('utf-8')).hexdigest(),
              'missing_final_independent_GLM': missing, 'glm_agreement_diagnostics': diagnostics,
              'complete_question_all_eight': complete_results, 'first_update_descriptive': first_update}
    (result_root/'analysis/review_diagnostics.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
             r'Diagnostic & $n$ & Difference & Exact $p$ & $p_{\rm Holm}$ \\', r'\midrule']
    for row in diagnostics:
        lines.append(f"{row['name']} & {row['n']} & {100*row['mean']:.1f} & {row['p_exact']:.4f} & {row['p_holm']:.3f} " + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (paper_root/'tables/natural_posthoc.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    assert hashlib.sha256(analysis_path.read_bytes()).hexdigest() == original_hash
    print(json.dumps({'posthoc_checks_saved': True, 'GLM': diagnostics, 'first_update': first_update}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--paper-root', type=Path)
    args = parser.parse_args()
    analyze(args.data_root, args.paper_root)
