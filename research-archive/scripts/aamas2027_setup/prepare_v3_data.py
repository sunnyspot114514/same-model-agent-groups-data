"""Prepare a key-independent, de-duplicated queue with original option positions."""
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
from collections import Counter
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027_v3.design import SCREEN_CAP, seed


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def main():
    setup = ROOT / 'results/aamas2027_v2/setup'
    source = setup / 'data_test-00000-of-00001.parquet'
    rows = pq.read_table(source).to_pylist()
    old = json.loads((ROOT / 'experiments/aamas2027_v2/data/formal_questions.json').read_text(encoding='utf-8'))
    validation = pq.read_table(setup / 'data_validation-00000-of-00001.parquet').to_pylist()
    excluded_ids = {q['source_id'] for q in old}
    excluded_text = {normalized(q['question']) for q in old + validation}
    seen, candidates = set(excluded_text), []
    for r in sorted(rows, key=lambda r: r['question_id']):
        key = normalized(r['question'])
        if r['question_id'] in excluded_ids or key in seen:
            continue
        seen.add(key)
        candidates.append(r)
    queue = sorted(candidates, key=lambda r: (seed('candidate', r['question_id']), r['question_id']))[:SCREEN_CAP]
    public, scoring = [], {}
    for r in queue:
        original = [i for i, x in enumerate(r['options']) if x != 'N/A']
        assert r['answer_index'] in original and len(original) >= 2
        ident = f'test-{r["question_id"]:05d}'
        public.append({'id': ident, 'source_id': r['question_id'], 'category': r['category'],
                       'question': r['question'], 'options': [r['options'][i] for i in original],
                       'labels': [chr(65+i) for i in original]})
        scoring[ident] = {'answer': chr(65+r['answer_index']), 'original_answer_index': r['answer_index'],
                          'option_order': original}
    assert len(public) == SCREEN_CAP
    out = ROOT / 'experiments/aamas2027_v3/data'
    out.mkdir(parents=True, exist_ok=True)
    values = {'questions.json': public, 'scoring.json': scoring,
              'provenance.json': {'dataset': 'TIGER-Lab/MMLU-Pro',
               'revision': 'b189ec765aa7ed75c8acfea42df31fdae71f97be', 'source_split': 'test',
               'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'original_n': len(rows), 'eligible_deduplicated_n': len(candidates),
               'v2_excluded_ids': sorted(excluded_ids), 'validation_entire_split_excluded': True,
               'selected_n': len(public), 'categories': dict(Counter(q['category'] for q in public)),
               'options': 'Preserve original letter identities and ordering; remove literal N/A only',
               'gold_not_in_public_file': True, 'license': 'MIT (pinned dataset card)'}}
    for name, value in values.items():
        encoded = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()
        path = out / name
        if path.exists():
            assert path.read_bytes() == encoded, 'Refusing to change existing prepared data'
        else:
            path.write_bytes(encoded)
    print(json.dumps({'prepared': True, 'questions': len(public), 'categories': values['provenance.json']['categories']}))


if __name__ == '__main__':
    main()
