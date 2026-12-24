"""Display one recorded case without changing the experimental analysis.

The example is the first selected DeepSeek question in the archived screening
order, selected for exposition after the study. No outcome filter is applied.
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROFILE = 'deepseek_official'
ARMS = [('independent', 'Independent'), ('live', 'Live'),
        ('replay', 'Replay'), ('neutral_replay', 'Neutral replay')]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tex_escape(text):
    replacements = {'&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#'}
    return ''.join(replacements.get(c, c) for c in text)


def build(public_root):
    source = {
        'selection': f'results/aamas2027_v3/{PROFILE}/selection.json',
        'calls': f'results/aamas2027_v3/{PROFILE}/calls.jsonl',
        'panels': 'results/aamas2027_v3/analysis/panels.csv',
        'questions': 'experiments/aamas2027_v3/data/questions.json',
        'scoring': 'experiments/aamas2027_v3/data/scoring.json',
    }
    selection = json.loads((public_root/source['selection']).read_text(encoding='utf-8'))
    assert len(selection['selected_question_ids']) == 100
    qid = selection['selected_question_ids'][0]
    questions = json.loads((public_root/source['questions']).read_text(encoding='utf-8'))
    question = next(q for q in questions if q['id'] == qid)
    gold = json.loads((public_root/source['scoring']).read_text(encoding='utf-8'))[qid]['answer']
    with (public_root/source['panels']).open(encoding='utf-8', newline='') as stream:
        panels = [p for p in csv.DictReader(stream)
                  if p['profile'] == PROFILE and p['question_id'] == qid]
    assert len(panels) == 9
    calls = []
    allowed = {'initial', *(arm for arm, _ in ARMS)}
    with (public_root/source['calls']).open(encoding='utf-8') as stream:
        for line in stream:
            c = json.loads(line)
            if c['question_id'] == qid and c['channel'] in allowed:
                calls.append(c)
    assert len(calls) == 27
    assert len({c['id'] for c in calls}) == 27
    records = []
    for p in panels:
        matched = sorted((c for c in calls if c['channel'] == p['channel']
                          and c['step'] == int(p['step'])), key=lambda c: c['agent'])
        assert [c['agent'] for c in matched] == [0, 1, 2]
        assert all(c['parsed']['status'] == 'VALID' for c in matched)
        values = [c['parsed']['value'] for c in matched]
        assert values == json.loads(p['values'])
        agreement = Fraction(sum(values[i] == values[j]
                                 for i, j in [(0, 1), (0, 2), (1, 2)]), 3)
        accuracy = Fraction(sum(v == gold for v in values), 3)
        assert abs(float(agreement) - float(p['agreement'])) < 1e-12
        assert abs(float(accuracy) - float(p['accuracy'])) < 1e-12
        records.append({'channel': p['channel'], 'step': int(p['step']),
                        'values': values, 'agreement': str(agreement),
                        'accuracy': str(accuracy),
                        'calls': [{'id': c['id'], 'raw_output': c['raw_output']}
                                  for c in matched]})
    by_stage = {(p['channel'], p['step']): p for p in records}
    triple = lambda values: '$(' + ','.join(values) + ')$'
    initial = triple(by_stage['initial', 0]['values'])
    body = []
    for arm, label in ARMS:
        first, last = by_stage[arm, 1], by_stage[arm, 2]
        body.append(f"{label} & {triple(first['values'])} & {triple(last['values'])} & "
                    + f"${last['agreement']}$ & ${last['accuracy']}$ " + r'\\')
    used = {v for p in records for v in p['values']}
    options = '; '.join(f'{letter}: {tex_escape(option)}'
                        for letter, option in zip(question['labels'], question['options'])
                        if letter in used)
    tex = '\n'.join([
        r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{2.3pt}',
        r'\caption{Recorded example: the first selected DeepSeek question',
        r'(\texttt{' + tex_escape(qid) + r'}) in screening order. All branches start',
        f'from {initial}; the reference key is ${gold}$. Triples preserve agent order.',
        r'Final columns give pair agreement and mean individual accuracy.}',
        r'\label{tab:case}', r'\begin{minipage}{\columnwidth}',
        r'\textbf{Question.} ' + tex_escape(question['question']),
        r'\par\textbf{Options appearing in the responses:} ' + options + '.',
        r'\end{minipage}\par\smallskip',
        r'\begin{tabular}{lcccc}', r'\toprule',
        r'Condition & Update 1 & Update 2 & Agree. & Acc. \\', r'\midrule',
        *body, r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    record = {'purpose': 'Post-hoc illustration of existing measurements, not a new statistical result',
              'selection_rule': 'First selected DeepSeek question in the recorded screening order; no outcome filter',
              'selection_rank': 1, 'profile': PROFILE, 'question': question,
              'reference_answer': gold, 'records': records,
              'sources': {name: {'path': path, 'sha256': digest(public_root/path)}
                          for name, path in source.items()},
              'validation': 'All 27 displayed decisions match archived parsed outputs and all nine panel summaries'}
    return tex, json.dumps(record, ensure_ascii=False, indent=2) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--public-root', type=Path, default=ROOT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    tex, record = build(args.public_root.resolve())
    for name, contents in [('case_example.tex', tex), ('case_example.json', record)]:
        path = ROOT/'paper/aamas2027_v3/tables'/name
        if args.check:
            assert path.read_text(encoding='utf-8') == contents, name
        else:
            path.write_text(contents, encoding='utf-8')
    print('Recorded case verified: 27 responses, 9 panels; no experimental calls.')


if __name__ == '__main__':
    main()
