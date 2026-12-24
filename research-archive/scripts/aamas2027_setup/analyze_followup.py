"""Prespecified follow-up analysis. Whole questions/groups are the sampling units."""
from collections import Counter, defaultdict
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027.design import ACTIONS
from scripts.aamas2027_setup.analyze_core import holm, write_csv, group_measures


def rng_for(tag):
    return np.random.default_rng(20260929 + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16))


def bootstrap(values, strata=None, tag='', count=10000):
    values = np.asarray(values, dtype=float)
    if strata is None:
        strata = np.zeros(len(values), dtype=int)
    strata = np.asarray(strata)
    rng, total = rng_for(tag), np.zeros(count)
    for name in sorted(set(strata)):
        group = values[strata == name]
        total += group[rng.integers(0, len(group), size=(count, len(group)))].sum(axis=1)
    return np.quantile(total/len(values), [.025, .975]).tolist()


def estimate(values, support=(0,1), strata=None, tag=''):
    values = np.asarray(values, dtype=float)
    assert len(values) and np.isfinite(values).all()
    ci = bootstrap(values, strata, tag)
    result = {'n': len(values), 'mean': float(values.mean()), 'bootstrap_ci': ci, 'ci': ci,
              'ci_method': 'category_stratified_percentile' if strata is not None else 'block_percentile'}
    lo, hi = support
    if np.max(np.abs(values)) < 1e-12:
        u = 1 - .05**(1/len(values))
        result.update(ci=[u*lo,u*hi], ci_method='zero_unseen_event_support_bound')
    elif np.ptp(values) < 1e-12:
        radius = (hi-lo)*np.sqrt(np.log(40)/(2*len(values)))
        result.update(ci=[max(lo,values[0]-radius),min(hi,values[0]+radius)],
                      ci_method='constant_sample_hoeffding_bound')
    return result


def signflip(values, tag='', count=100000):
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values)>1e-12]
    n = len(values)
    if not n:
        return {'p':1., 'p_method':'exact_signflip', 'permutations':1, 'nonzero_blocks':0}
    target = abs(values.sum()) - 1e-12
    hits = 0
    if n <= 20:
        total = 2**n
        for start in range(0,total,8192):
            bits = ((np.arange(start,min(start+8192,total),dtype=np.uint64)[:,None] >>
                     np.arange(n,dtype=np.uint64)) & 1).astype(np.int8)
            hits += np.count_nonzero(np.abs((bits*2-1) @ values) >= target)
        p, method = hits/total, 'exact_signflip'
    else:
        rng = rng_for(tag)
        total = count
        for start in range(0,count,10000):
            signs = rng.integers(0,2,size=(min(10000,count-start),n),dtype=np.int8)*2-1
            hits += np.count_nonzero(np.abs(signs @ values) >= target)
        p, method = (hits+1)/(total+1), 'monte_carlo_signflip_plus_one'
    return {'p':float(p), 'p_method':method, 'permutations':total, 'nonzero_blocks':n}


def vote_accuracy(values, gold):
    counts = Counter(v for v in values if v is not None)
    if not counts:
        return 0.
    top = [k for k,v in counts.items() if v == max(counts.values())]
    return float(gold in top)/len(top)


def panel(values, gold):
    assert len(values) == 3
    known = [v for v in values if v is not None]
    pairs = list(itertools.combinations(values,2))
    match = sum(a is not None and b is not None and a==b for a,b in pairs)/3
    unknown_pairs = sum(a is None or b is None for a,b in pairs)/3
    wrong = len(known)==3 and len(set(known))==1 and known[0]!=gold
    possible_wrong = not known or (len(set(known))==1 and known[0]!=gold)
    correct = sum(v==gold for v in values)/3
    return {'agreement':match, 'agreement_upper':match+unknown_pairs,
            'accuracy':correct, 'accuracy_upper':correct+(3-len(known))/3,
            'wrong_unanimity':float(wrong), 'wrong_unanimity_upper':float(possible_wrong),
            'majority_accuracy':vote_accuracy(values,gold), 'invalid':3-len(known)}


def transition(initial, final, gold):
    correct = [i for i,x in enumerate(initial) if x==gold]
    wrong = [i for i,x in enumerate(initial) if x is not None and x!=gold]
    return {'initial_correct':len(correct), 'initial_wrong':len(wrong),
            'correct_to_wrong':sum(final[i] is not None and final[i]!=gold for i in correct),
            'wrong_to_correct':sum(final[i]==gold for i in wrong),
            'correct_to_unknown':sum(final[i] is None for i in correct),
            'wrong_to_unknown':sum(final[i] is None for i in wrong)}


def benchmark_analysis(records, scoring):
    bundles = defaultdict(list)
    for row in records:
        bundles[row['model'],row['question_id']].append(row)
    rows, indexed, vote_rows = [], {}, []
    for (model,qid), calls in sorted(bundles.items()):
        assert len(calls)==27
        by = {(r['channel'],r['step'],r['agent'],r['sample']):r for r in calls}
        assert len(by)==27
        get = lambda c,t: [by[c,t,a,None]['parsed']['value'] for a in range(3)]
        initial, gold = get('initial',0), scoring[qid]['answer']
        category = calls[0]['category']
        base = panel(initial,gold)
        for c,t in [('initial',0)]+[(c,t) for c in ['independent','live','replay'] for t in [1,2]]:
            values = get(c,t)
            row = {'model':model,'question_id':qid,'category':category,'channel':c,'step':t,
                   'values':values, 'initial_disagreement':base['agreement']<1,
                   **panel(values,gold),**transition(initial,values,gold)}
            rows.append(row)
            indexed[model,qid,c,t]=row
        nine = initial+[by['vote',0,k%3,k]['parsed']['value'] for k in range(6)]
        vote_rows.append({'model':model,'question_id':qid,'category':category,
                          'vote3':vote_accuracy(initial,gold),'vote9':vote_accuracy(nine,gold),
                          'live3':indexed[model,qid,'live',2]['majority_accuracy'],
                          'vote9_valid':sum(x is not None for x in nine)})
    cells, contrasts, secondary, strata_rows, transitions, voting = [],[],[],[],[],[]
    models = sorted(set(r['model'] for r in rows))
    for model in models:
        qids = sorted(q for m,q in bundles if m==model)
        cats = [indexed[model,q,'initial',0]['category'] for q in qids]
        assert len(qids)==140 and set(Counter(cats).values())=={10} and len(set(cats))==14
        for c,t in [('initial',0)]+[(c,t) for c in ['independent','live','replay'] for t in [1,2]]:
            group = [indexed[model,q,c,t] for q in qids]
            cell = {'model':model,'channel':c,'step':t,'n':len(group)}
            for metric in ['agreement','accuracy','wrong_unanimity','majority_accuracy']:
                cell[metric] = estimate([r[metric] for r in group],strata=cats,tag=f'{model}{c}{t}{metric}')
                if metric+'_upper' in group[0]:
                    cell[metric]['missing_upper'] = float(np.mean([r[metric+'_upper'] for r in group]))
            cell['invalid'] = sum(r['invalid'] for r in group)
            cells.append(cell)
            if t==2:
                counts={k:sum(r[k] for r in group) for k in transition([None]*3,[None]*3,'A')}
                transitions.append({'model':model,'channel':c,**counts,
                    'correct_to_wrong_rate':counts['correct_to_wrong']/counts['initial_correct'] if counts['initial_correct'] else None,
                    'wrong_to_correct_rate':counts['wrong_to_correct']/counts['initial_wrong'] if counts['initial_wrong'] else None})
        for lhs,rhs in [('live','independent'),('replay','independent'),('live','replay')]:
            a,b = [indexed[model,q,lhs,2] for q in qids],[indexed[model,q,rhs,2] for q in qids]
            for metric in ['agreement','accuracy','wrong_unanimity','majority_accuracy']:
                values = [x[metric]-y[metric] for x,y in zip(a,b)]
                tag=f'{model}{lhs}{rhs}{metric}'
                rec={'model':model,'contrast':lhs+'-'+rhs,'metric':metric,
                     **estimate(values,(-1,1),cats,tag)}
                if metric+'_upper' in a[0]:
                    rec.update(missing_lower=float(np.mean([x[metric]-y[metric+'_upper'] for x,y in zip(a,b)])),
                               missing_upper=float(np.mean([x[metric+'_upper']-y[metric] for x,y in zip(a,b)])))
                if (lhs,rhs)==('live','independent') and metric in ['agreement','accuracy']:
                    rec.update(signflip(values,tag))
                    contrasts.append(rec)
                else:
                    secondary.append(rec)
        for dis in [False,True]:
            subset=[q for q in qids if indexed[model,q,'initial',0]['initial_disagreement']==dis]
            for c in ['independent','live','replay']:
                strata_rows.append({'model':model,'initial_disagreement':dis,'channel':c,'n':len(subset),
                    **{metric:float(np.mean([indexed[model,q,c,2][metric] for q in subset])) if subset else None
                       for metric in ['agreement','accuracy','wrong_unanimity']}})
        vr=sorted([v for v in vote_rows if v['model']==model],key=lambda r:r['question_id'])
        record={'model':model,'n':len(vr)}
        for metric in ['vote3','vote9','live3']:
            record[metric]=estimate([r[metric] for r in vr],strata=cats,tag=model+metric)
        record['live_minus_vote9']=estimate([r['live3']-r['vote9'] for r in vr],(-1,1),cats,model+'vote_diff')
        voting.append(record)
    assert len(contrasts)==8
    for row,p in zip(contrasts,holm([r['p'] for r in contrasts])):
        row['p_holm']=p
    return {'cells':cells,'primary':contrasts,'secondary':secondary,'transitions':transitions,
            'initial_strata':strata_rows,'voting':voting}, rows, vote_rows


def replication_analysis(records):
    groups=defaultdict(dict)
    for r in records:
        key=(r['block'],r['channel'])
        groups[key][r['step'],r['agent']]=r['parsed']['value']
    rows=[]
    for (block,channel),values in sorted(groups.items()):
        assert len(values)==36
        arr=np.array([[ACTIONS.index(values[t,a]) if values[t,a] is not None else -1 for a in range(3)] for t in range(12)])
        row={'block':block,'channel':channel,**group_measures(arr)}
        row['old_late']=float(np.mean(row['round_agreement'][6:8]))
        row['old_late_upper']=float(np.mean(row['round_upper'][6:8]))
        rows.append(row)
    indexed={c:sorted([r for r in rows if r['channel']==c],key=lambda r:r['block']) for c in ['independent','live','replay']}
    assert len(rows)==180 and all(len(g)==60 for g in indexed.values())
    cells,contrasts=[],[]
    for c,g in indexed.items():
        cells.append({'channel':c,**estimate([r['late'] for r in g],tag=c),
            'missing_upper':float(np.mean([r['late_upper'] for r in g])),
            'trajectory':[estimate([r['round_agreement'][t] for r in g],tag=c+str(t)) for t in range(12)],
            'entropy':float(np.mean([r['entropy'] for r in g])),
            'action_rates':np.mean([r['action_rates'] for r in g],axis=0).tolist()})
    for lhs,rhs in [('live','independent'),('replay','independent'),('live','replay')]:
        a,b=indexed[lhs],indexed[rhs]
        for metric in ['late','old_late']:
            values=[x[metric]-y[metric] for x,y in zip(a,b)]
            rec={'contrast':lhs+'-'+rhs,'metric':metric,
                 **estimate(values,(-1,1),tag=lhs+rhs+metric),
                 'missing_lower':float(np.mean([x[metric]-y[metric+'_upper'] for x,y in zip(a,b)])),
                 'missing_upper':float(np.mean([x[metric+'_upper']-y[metric] for x,y in zip(a,b)]))}
            if (lhs,rhs,metric)==('live','independent','late'):
                rec.update(signflip(values,'replication'))
            contrasts.append(rec)
    return {'cells':cells,'contrasts':contrasts},rows


def positional_sensitivity(panels, amendment):
    """Additional text-based sensitivity; primary 140-question family is unchanged."""
    excluded=set(amendment['flagged_question_ids'])
    indexed={(r['model'],r['question_id'],r['channel']):r for r in panels if r['step']==2}
    models=sorted(set(r['model'] for r in panels))
    result=[]
    for m in models:
        qids=sorted({q for model,q,c in indexed if model==m and q not in excluded})
        categories=np.array([indexed[m,q,'live']['category'] for q in qids])
        unique=sorted(set(categories));assert len(qids)==137 and len(unique)==14
        weights=np.array([1/(len(unique)*np.count_nonzero(categories==c)) for c in categories])
        assert abs(weights.sum()-1)<1e-12
        for metric in ['agreement','accuracy']:
            values=np.array([indexed[m,q,'live'][metric]-indexed[m,q,'independent'][metric] for q in qids])
            rng=rng_for('positional'+m+metric);draws=np.zeros(10000)
            for c in unique:
                group=values[categories==c]
                draws+=group[rng.integers(0,len(group),size=(10000,len(group)))].mean(axis=1)/len(unique)
            mean=float(weights@values);ci=np.quantile(draws,[.025,.975]).tolist()
            row={'model':m,'metric':metric,'n':len(qids),'mean':mean,'ci':ci,'bootstrap_ci':ci,
                 'ci_method':'equal_category_stratified_percentile',
                 'category_counts':dict(Counter(categories)),'scope':'additional_text_based_sensitivity'}
            if np.ptp(values)<1e-12:
                radius=2*np.sqrt(np.log(40)*np.sum(weights**2)/2)
                row.update(ci=[max(-1,mean-radius),min(1,mean+radius)],ci_method='weighted_hoeffding_bound')
            result.append(row)
    return result


def failed_block_sensitivity(rows, failed_blocks):
    """Added before viewing replication outcomes; omit complete affected blocks."""
    failed_blocks = set(failed_blocks)
    assert failed_blocks
    indexed = {(r['block'], r['channel']): r for r in rows}
    blocks = sorted({r['block'] for r in rows} - failed_blocks)
    assert blocks and all((b,c) in indexed for b in blocks for c in ['independent','live','replay'])
    contrasts = []
    for lhs,rhs in [('live','independent'),('replay','independent'),('live','replay')]:
        values = [indexed[b,lhs]['late'] - indexed[b,rhs]['late'] for b in blocks]
        contrasts.append({'contrast':lhs+'-'+rhs,
                          **estimate(values,(-1,1),tag='failed_block'+lhs+rhs)})
    return {'excluded_blocks':sorted(failed_blocks),'retained_blocks':len(blocks),
            'scope':'additional_runtime_failure_sensitivity','contrasts':contrasts}


def analyze(folders,out):
    records,seen=[],set()
    sources={}
    for folder in folders:
        audit=json.loads((folder/'audit.json').read_text(encoding='utf-8'))
        assert audit['passed'] and audit['phase']=='formal'
        sources[folder.name]=audit
        assert hashlib.sha256((folder/'calls.jsonl').read_bytes()).hexdigest()==audit['calls_sha256']
        for line in (folder/'calls.jsonl').open(encoding='utf-8'):
            r=json.loads(line)
            assert r['phase']=='formal' and r['id'] not in seen
            seen.add(r['id']);records.append(r)
    assert len(records)==21600
    scores=json.loads((ROOT/'experiments/aamas2027_v2/data/formal_scoring.json').read_text(encoding='utf-8'))
    benchmark,brows,vrows=benchmark_analysis([r for r in records if r['study']=='benchmark'],scores)
    replication,rrows=replication_analysis([r for r in records if r['study']=='replication'])
    runtime=json.loads((ROOT/'results/aamas2027_v2/runtime_events.json').read_text(encoding='utf-8'))
    failed_blocks={r['block'] for r in records if r['study']=='replication' and r['parsed']['status']=='REQUEST_ERROR'}
    assert failed_blocks=={38}, 'Unexpected runtime failures require an explicit audit'
    replication['failed_block_sensitivity']=failed_block_sensitivity(rrows,failed_blocks)
    amendment=json.loads((ROOT/'results/aamas2027_v2/analysis_amendment.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/'experiments/aamas2027_v2/data/formal_questions.json').read_bytes()).hexdigest()==amendment['question_file_sha256']
    benchmark['positional_sensitivity']=positional_sensitivity(brows,amendment)
    cost=[]
    for model in sorted(set(r['model'] for r in records)):
        for study in ['benchmark','replication']:
            for channel in ['initial','independent','live','replay','vote']:
                rows=[r for r in records if (r['model'],r['study'],r['channel'])==(model,study,channel)]
                if not rows: continue
                cost.append({'model':model,'study':study,'channel':channel,'calls':len(rows),
                    'ledger':sum(r.get('cost',0) for r in rows),
                    'prompt_tokens':sum((r.get('usage') or {}).get('prompt_tokens',0) or 0 for r in rows),
                    'completion_tokens':sum((r.get('usage') or {}).get('completion_tokens',0) or 0 for r in rows),
                    'reasoning_tokens':sum(((r.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens',0) or 0 for r in rows),
                    'invalid':sum(r['parsed']['value'] is None for r in rows)})
    result={'sources':sources,'benchmark':benchmark,'replication':replication,'cost':cost,
            'counts':{'formal_calls':len(records),'benchmark_calls':15120,'replication_calls':6480},
            'statistical_plan':'experiments/aamas2027_v2/PREANALYSIS.md','analysis_amendment':amendment,
            'runtime_events':runtime}
    out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    write_csv(out/'benchmark_panels.csv',brows)
    write_csv(out/'benchmark_votes.csv',vrows)
    write_csv(out/'replication_groups.csv',rrows)
    write_csv(out/'primary.csv',benchmark['primary'])
    write_csv(out/'transitions.csv',benchmark['transitions'])
    write_csv(out/'positional_sensitivity.csv',benchmark['positional_sensitivity'])
    write_csv(out/'cost.csv',cost)
    print(json.dumps({'counts':result['counts'],'primary':benchmark['primary'],
                      'replication':replication['contrasts']},indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,default=ROOT/'results/aamas2027_v2/analysis')
    args=parser.parse_args()
    analyze(args.folders,args.output)
