"""Render audited v3 numerical tables/figures without generating narrative claims."""
import argparse
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NAMES = {'glm_zai_agent': 'GLM-5.3-Flash', 'deepseek_official': 'DeepSeek V4.1 Flash'}
MODELS = ['glm_zai_agent', 'deepseek_official']
ARMS = ['independent', 'live', 'replay', 'neutral_replay']
SHORT = {'independent': 'I', 'live': 'L', 'replay': 'R', 'neutral_replay': 'N'}
METRICS = {'agreement': 'Agreement', 'accuracy': 'Accuracy',
           'wrong_unanimity': 'Wrong unanimity', 'majority_accuracy': 'Group accuracy'}
CONTRASTS = {'live-independent': 'L--I', 'replay-neutral_replay': 'R--N',
             'replay-independent': 'R--I', 'live-replay': 'L--R',
             'live3-vote9': 'Live vote--independent vote'}


def number(value, signed=False):
    if value is None:
        return '--'
    if abs(value) < .0005:
        value = 0.
    text = f'{100*value:+.1f}' if signed else f'{100*value:.1f}'
    return text.replace('-', '$-$')


def interval(values):
    return '--' if values is None else '['+', '.join(number(v) for v in values)+']'


def probability(value):
    return '$<.001$' if value < .001 else f'{value:.3f}'.removeprefix('0')


def table(headers, rows, spec):
    end = ' '+chr(92)*2+'\n'
    return ('\\begin{tabular}{'+spec+'}\n\\toprule\n'+' & '.join(headers)+end+
            '\\midrule\n'+''.join(' & '.join(map(str, row))+end for row in rows)+
            '\\bottomrule\n\\end{tabular}\n')


def export(source):
    data = json.loads(source.read_text(encoding='utf-8'))
    assert len(data['primary']) == 8 and all(a['passed'] for a in data['audits'].values())
    paper = ROOT/'paper/aamas2027_v3'
    dest = paper/'tables'
    dest.mkdir(parents=True, exist_ok=True)
    cells = {(r['profile'], r['channel'], r['step']): r for r in data['cells']}
    primary = {(r['profile'], r['contrast'], r['metric']): r for r in data['primary']}
    rows = []
    for model in MODELS:
        first = True
        for pair in ('live-independent', 'replay-neutral_replay'):
            left, right = ('live', 'independent') if pair == 'live-independent' else ('replay', 'neutral_replay')
            for metric in ('agreement', 'accuracy'):
                p = primary[model, pair, metric]
                control = cells.get((model, right, 2), {}).get(metric, {}).get('mean')
                exposure = cells.get((model, left, 2), {}).get(metric, {}).get('mean')
                rows.append([NAMES[model] if first else '', SHORT[left]+'--'+SHORT[right], METRICS[metric],
                             number(exposure), number(control), number(p['mean'], True), interval(p['ci']), probability(p['p_holm'])])
                first = False
    (dest/'natural_primary.tex').write_text(table(
        ['Model', 'Contrast', 'Outcome', 'First arm', 'Second arm', 'Difference', '95\\% interval', '$p_{\\rm Holm}$'], rows, 'lllrrrrr'), encoding='utf-8')
    complete = []
    for model in MODELS:
        for channel, step in [('initial', 0)]+[(c, s) for c in ARMS for s in (1, 2)]:
            if (model, channel, step) not in cells:
                continue
            r = cells[model, channel, step]
            complete.append([NAMES[model], 'Start' if channel == 'initial' else SHORT[channel]+str(step),
                             r['n'], number(r['agreement']['mean']), interval(r['agreement']['ci']),
                             number(r['accuracy']['mean']), interval(r['accuracy']['ci']),
                             number(r['wrong_unanimity']['mean']), r['invalid_choices']])
    (dest/'natural_cells.tex').write_text(table(
        ['Model', 'Stage', '$n$', 'Agree', '95\\% interval', 'Correct', '95\\% interval', 'Wrong unanimous', 'Null'],
        complete, 'llrrrrrrr'), encoding='utf-8')
    missing = []
    for p in data['primary']:
        complete = p.get('complete_question_sensitivity', {})
        missing.append([NAMES[p['profile']], 'L--I' if p['contrast']=='live-independent' else 'R--N',
                        METRICS[p['metric']], interval([p['missing_lower'], p['missing_upper']]) if 'missing_lower' in p else '--',
                        complete.get('n', 0), number(complete.get('mean'), True), interval(complete.get('ci'))])
    (dest/'natural_missing.tex').write_text(table(
        ['Model', 'Contrast', 'Outcome', 'Missing-label range', 'Complete $n$', 'Complete difference', '95\\% interval'],
        missing, 'lllrrrr'), encoding='utf-8')
    secondary = [[NAMES[p['profile']], CONTRASTS[p['contrast']], METRICS[p['metric']],
                  number(p['mean'], True), interval(p['ci'])] for p in data['secondary']]
    (dest/'natural_secondary.tex').write_text(table(
        ['Model', 'Contrast', 'Outcome', 'Difference (pp)', '95\\% interval'], secondary, 'lllrr'), encoding='utf-8')
    transitions = []
    for r in data['transitions']:
        transitions.append([NAMES[r['profile']], SHORT[r['channel']], r['initial_correct'], r['correct_to_wrong'],
                            r['correct_to_unknown'], r['initial_wrong'], r['wrong_to_correct'], r['wrong_to_unknown']])
    (dest/'natural_transitions.tex').write_text(table(
        ['Model', 'Arm', 'Initial correct', 'To wrong', 'To null', 'Initial wrong', 'To correct', 'To null'],
        transitions, 'llrrrrrr'), encoding='utf-8')
    descriptive = json.loads((source.parent/'descriptive.json').read_text(encoding='utf-8'))
    quality = []
    for model in MODELS:
        execution = descriptive['profiles'][model]['execution_by_channel']
        for label, channels in [('Screening', ['initial']), ('Updates', ARMS), ('Extra votes', ['vote'])]:
            statuses = {s: sum(execution[c]['statuses'].get(s, 0) for c in channels)
                        for s in ('VALID', 'INVALID', 'TRUNCATED', 'ENDPOINT_ERROR')}
            quality.append([NAMES[model], label, sum(execution[c]['requests'] for c in channels),
                            *statuses.values()])
    (dest/'natural_quality.tex').write_text(table(
        ['Model', 'Stage', 'Requests', 'Valid', 'Format', 'Truncated', 'Endpoint'], quality, 'llrrrrr'), encoding='utf-8')
    categories = sorted({c for p in descriptive['profiles'].values() for c in p['selected_categories']})
    composition = [[c.title()]+[descriptive['profiles'][model]['selected_categories'].get(c, 0)
                               for model in MODELS] for c in categories]
    (dest/'natural_composition.tex').write_text(table(
        ['Category', 'GLM', 'DeepSeek'], composition, 'lrr'), encoding='utf-8')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7, 3.8), sharex=True, sharey=True)
    colors = ['#525D67', '#0072B2', '#D55E00', '#7C5AA6']
    markers = ['o', 's', '^', 'D']
    linestyles = ['-', '--', '-.', ':']
    for col, model in enumerate(MODELS):
        for row, metric in enumerate(('agreement', 'accuracy')):
            ax = axes[row, col]
            for arm, color, marker, linestyle in zip(ARMS, colors, markers, linestyles):
                entries = [cells[model, 'initial', 0]]+[cells[model, arm, s] for s in (1, 2)]
                y = [r[metric]['mean']*100 for r in entries]
                ax.plot(range(3), y, label=SHORT[arm], color=color, marker=marker,
                        linestyle=linestyle, linewidth=1.2, markersize=4.5)
                ci = entries[-1][metric]['ci']
                # Offset endpoint intervals slightly so overlapping arms remain visible.
                offset = (ARMS.index(arm)-1.5)*.035
                ax.errorbar([2+offset], [y[-1]], yerr=[[y[-1]-100*ci[0]], [100*ci[1]-y[-1]]],
                            capsize=2.5, color=color, linewidth=.8)
            ax.set_xticks([0, 1, 2], ['Initial', 'Update 1', 'Update 2'])
            ax.set_ylim(-2, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis='y', color='#DEE2E6', linewidth=.5)
            if col == 0:
                ax.set_ylabel(METRICS[metric]+' (%)')
            if row == 0:
                ax.set_title(NAMES[model] + f"  (n={entries[0]['n']})", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ['I: independent', 'L: live', 'R: peer-labeled replay', 'N: neutral replay'],
               loc='upper center', bbox_to_anchor=(.5, 1.03), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, .93], h_pad=1.2)
    figures = paper/'figures'
    figures.mkdir(exist_ok=True)
    fig.savefig(figures/'natural_trajectories.pdf', bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(figures/'natural_trajectories.png', dpi=190, bbox_inches='tight')
    plt.close(fig)
    print(json.dumps({'tables': 7, 'figure': 'natural_trajectories.pdf', 'source': str(source)}, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, default=ROOT/'results/aamas2027_v3/analysis/analysis.json')
    export(parser.parse_args().analysis)
