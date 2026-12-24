"""Secondary sample composition and execution accounting, after collection only."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/aamas2027_v3'
PROFILES = ('deepseek_official', 'glm_zai_agent')


def main():
    assert all(json.loads((OUT/p/'summary.json').read_text(encoding='utf-8'))['status'] == 'complete' for p in PROFILES)
    scoring = json.loads((ROOT/'experiments/aamas2027_v3/data/scoring.json').read_text(encoding='utf-8'))
    panels = json.loads((OUT/'analysis/analysis.json').read_text(encoding='utf-8'))
    report = {'secondary_descriptive_only': True, 'profiles': {}}
    selections = {}
    for profile in PROFILES:
        rows = [json.loads(line) for line in (OUT/profile/'calls.jsonl').open(encoding='utf-8')]
        selection = json.loads((OUT/profile/'selection.json').read_text(encoding='utf-8'))
        ids = set(selection['selected_question_ids'])
        selections[profile] = ids
        initials = defaultdict(list)
        for row in rows:
            if row['channel'] == 'initial':
                initials[row['question_id']].append(row)
        statuses, patterns, correct_n, categories = Counter(), Counter(), Counter(), Counter()
        screening_categories=defaultdict(Counter)
        for q,group in initials.items():
            assert len(group) == 3
            valid = all(r['parsed']['status'] == 'VALID' for r in group)
            unique = len({r['parsed']['value'] for r in group})
            status='invalid' if not valid else 'unanimous' if unique == 1 else 'discordant'
            statuses[status] += 1
            screening_categories[group[0]['category']][status]+=1
            screening_categories[group[0]['category']]['screened']+=1
            if q in ids:
                patterns['three_different' if unique == 3 else 'two_same_one_different'] += 1
                correct_n[str(sum(r['parsed']['value'] == scoring[q]['answer'] for r in group))] += 1
                categories[group[0]['category']] += 1
                screening_categories[group[0]['category']]['selected']+=1
        execution = {}
        for channel in ('initial','independent','live','replay','neutral_replay','vote'):
            subset = [r for r in rows if r['channel'] == channel]
            total = lambda key: sum((r.get('usage') or {}).get(key, 0) or 0 for r in subset)
            times = [r['elapsed_seconds'] for r in subset]
            item = {'requests': len(subset), 'statuses': dict(Counter(r['parsed']['status'] for r in subset)),
                    'median_seconds': statistics.median(times),
                    'sum_request_seconds': sum(times),
                    'usage_missing': sum(r.get('usage') is None for r in subset),
                    'final_attempt_usage_only': True}
            if profile == 'deepseek_official':
                item.update(prompt_tokens=total('prompt_tokens'), output_tokens=total('completion_tokens'),
                            cache_hit_tokens=total('prompt_cache_hit_tokens'), cache_miss_tokens=total('prompt_cache_miss_tokens'),
                            peak_cny_ledger=sum(r['ledger_cny_upper'] for r in subset))
            else:
                item.update(input_tokens=total('input_tokens'), output_tokens=total('output_tokens'),
                            cache_read_input_tokens=total('cache_read_input_tokens'),
                            cache_creation_input_tokens=total('cache_creation_input_tokens'),
                            billing=None, billing_note='Existing Coding Plan; CLI unknown-pricing cost is not provider billing')
            execution[channel] = item
        report['profiles'][profile] = {'selected_n': len(ids), 'screened_questions_including_overrun': len(initials),
            'prefix_questions': selection['prefix_questions'], 'overrun_questions': selection['overrun_questions'],
            'prefix_statuses': selection['prefix_statuses'], 'all_screening_statuses': dict(statuses),
            'selected_initial_patterns': dict(patterns), 'selected_initial_correct_counts': dict(correct_n),
            'selected_categories': dict(sorted(categories.items())), 'requests': len(rows),
            'screening_categories_including_overrun':{k:dict(v) for k,v in sorted(screening_categories.items())},
            'start_utc': min(r['started'] for r in rows), 'end_utc': max(r['timestamp'] for r in rows),
            'execution_by_channel': execution, 'formats': dict(Counter(str(r['parsed'].get('format')) for r in rows)),
            'actual_model_ids_on_valid_records': sorted({r['response_model'] for r in rows if r['parsed']['status'] == 'VALID'})}
    report['selected_question_overlap'] = len(set.intersection(*selections.values()))
    report['model_comparison_note'] = 'Selections are model-dependent and do not identify causal model-family differences.'
    (OUT/'analysis/descriptive.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'completed': True, 'profiles': {p:{k:v for k,v in r.items() if k in ('selected_n','requests','prefix_questions','overrun_questions')}
                                                  for p,r in report['profiles'].items()}}))


if __name__ == '__main__':
    main()
