"""Conservative answer-format sensitivity; never change the frozen primary parser."""
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027_provider_pilot.run import parse_answer


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def explicit_answer(text, finish, labels, options):
    original = parse_answer(text, finish, labels)
    if original['status'] == 'VALID':
        return original['value'], 'original_parser'
    if finish not in {'stop', 'eos', 'end_turn'} or not isinstance(text, str):
        return None, 'unfinished_or_missing'
    # An exact answer marker with no explanation is unambiguous.
    match = re.fullmatch(r'(?:Answer|The answer is)\s*:?\s*([A-Z])[.]?', text.strip(), re.IGNORECASE)
    if match and match[1].upper() in labels:
        return match[1].upper(), 'explicit_answer_marker'
    # A leading letter is insufficient: require the rest to match that actual
    # option, avoiding the observed self-corrections and competing labels.
    match = re.fullmatch(r'([A-Z])[.:)]\s+(.+)', text.strip(), re.DOTALL)
    if match and match[1] in labels:
        index = labels.index(match[1])
        if normalize(match[2]) == normalize(options[index]):
            return match[1], 'letter_and_exact_option'
    return None, 'unresolved_format_or_conflict'


def main():
    questions = {q['id']: q for q in json.loads((ROOT/'experiments/aamas2027_v3/data/questions.json').read_text(encoding='utf-8'))}
    report = {'purpose': 'Post-launch diagnostic/sensitivity, not a changed primary parser or replacement selection',
              'gold_loaded': False, 'primary_effects_inspected': False, 'profiles': {}}
    for profile in ('deepseek_official', 'glm_zai_agent'):
        counts, differences = Counter(), []
        file = ROOT/'results/aamas2027_v3'/profile/'calls.sqlite'
        with sqlite3.connect(file.as_uri()+'?mode=ro', uri=True) as db:
            for _, raw in db.execute('SELECT id,record FROM calls ORDER BY id'):
                record = json.loads(raw); q = questions[record['question_id']]
                value, rule = explicit_answer(record.get('raw_output'), record.get('finish_reason'), q['labels'], q['options'])
                if record['parsed']['status'] == 'ENDPOINT_ERROR':
                    value, rule = None, 'endpoint_error_retained'
                counts[rule] += 1
                if value != record['parsed']['value']:
                    differences.append({'id': record['id'], 'original': record['parsed'], 'alternative_value': value, 'rule': rule})
        report['profiles'][profile] = {'counts': dict(counts), 'differences': differences}
    output = ROOT/'output/aamas2027_v3/answer_format_diagnostic.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({p: r['counts'] for p,r in report['profiles'].items()}))


if __name__ == '__main__': main()
