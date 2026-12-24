import numpy as np
import pytest
import json
from pathlib import Path
from scripts.aamas2027_setup.analyze_followup import panel, vote_accuracy, transition, signflip, estimate, bootstrap


def test_runtime_sensitivity_omits_whole_matched_block_without_changing_primary_rows():
    from scripts.aamas2027_setup.analyze_followup import failed_block_sensitivity
    rows=[]
    for block in range(60):
        for channel,offset in [('independent',0),('live',.1),('replay',-.1)]:
            value=.3+.05*(block%2)+offset
            if block==38:value={'independent':0,'live':1,'replay':.5}[channel]
            rows.append({'block':block,'channel':channel,'late':value})
    before=json.dumps(rows,sort_keys=True)
    result=failed_block_sensitivity(rows,{38})
    assert result['excluded_blocks']==[38] and result['retained_blocks']==59
    assert [r['mean'] for r in result['contrasts']]==pytest.approx([.1,-.1,.2])
    assert all(r['n']==59 and 'p' not in r for r in result['contrasts'])
    assert json.dumps(rows,sort_keys=True)==before and len(rows)==180


def test_checkpoint_rejects_an_incomplete_benchmark(tmp_path):
    from scripts.aamas2027_setup.analyze_benchmark_checkpoint import stage_audit
    from experiments.aamas2027_v2.run import collect_hashes
    from experiments.aamas2027_v2.design import digest
    manifest={'phase':'formal','models':['opus46','opus55'],'planned':14040,'hashes':collect_hashes()}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    (tmp_path/'freeze.json').write_text(json.dumps({'manifest_sha256':digest(manifest)}),encoding='utf-8')
    (tmp_path/'calls.jsonl').write_text(json.dumps({'id':'one','study':'benchmark'})+'\n',encoding='utf-8')
    with pytest.raises(AssertionError,match='Incomplete benchmark'):
        stage_audit(tmp_path)


def test_unknowns_are_not_votes_or_agreement():
    r=panel([None,None,None],'A')
    assert r['agreement']==r['accuracy']==r['wrong_unanimity']==0
    assert r['agreement_upper']==r['accuracy_upper']==r['wrong_unanimity_upper']==1
    r=panel(['B','B',None],'A')
    assert r['agreement']==pytest.approx(1/3)
    assert r['wrong_unanimity']==0 and r['wrong_unanimity_upper']==1


def test_correctness_and_agreement_differ():
    good,bad=panel(['A']*3,'A'),panel(['B']*3,'A')
    assert good['agreement']==bad['agreement']==1
    assert good['accuracy']==1 and bad['accuracy']==0
    assert good['wrong_unanimity']==0 and bad['wrong_unanimity']==1


def test_tied_vote_is_uniform_and_missing_abstains():
    assert vote_accuracy(['A','B',None],'A')==.5
    assert vote_accuracy(['A','B','C'],'A')==pytest.approx(1/3)
    assert vote_accuracy(['B']*5+['A']*4,'A')==0
    assert vote_accuracy([None]*9,'A')==0


def test_transition_denominators_retain_missing_finals():
    r=transition(['A','B','C'],[None,'A','D'],'A')
    assert r=={'initial_correct':1,'initial_wrong':2,'correct_to_wrong':0,
               'wrong_to_correct':1,'correct_to_unknown':1,'wrong_to_unknown':0}


def test_exact_signflips_ignore_zero_differences_without_changing_p():
    r=signflip([1,1,1,0,0])
    assert r['p']==.25 and r['permutations']==8
    assert signflip([1,-1])['p']==1
    assert signflip([0,0])['p']==1
    assert signflip([1]*21,count=1000)['p']>=1/1001


def test_stratified_bootstrap_keeps_fixed_category_weights():
    assert bootstrap([0,0,1,1],['a','a','b','b'])==[.5,.5]
    assert bootstrap([0,1,1,1],['a','a','b','b'],tag='x')==bootstrap([0,1,1,1],['a','a','b','b'],tag='x')
    r=estimate([0]*60,(-1,1))
    assert r['ci_method']=='zero_unseen_event_support_bound'
    assert np.allclose(r['ci'],[-(1-.05**(1/60)),1-.05**(1/60)])


def test_selected_questions_and_gold_mapping_match_pinned_source():
    import pyarrow.parquet as pq
    from experiments.aamas2027_v2.design import seed_for
    root=Path(__file__).resolve().parents[1]
    source=root/'results/aamas2027_v2/setup/data_test-00000-of-00001.parquet'
    original=pq.read_table(source).to_pylist()
    byid={r['question_id']:r for r in original}
    questions=json.loads((root/'experiments/aamas2027_v2/data/formal_questions.json').read_text(encoding='utf-8'))
    scoring=json.loads((root/'experiments/aamas2027_v2/data/formal_scoring.json').read_text(encoding='utf-8'))
    expected=[]
    for category in sorted({r['category'] for r in original}):
        group=sorted([r for r in original if r['category']==category],
                     key=lambda r:seed_for('sample','test',r['category'],r['question_id']))
        expected.extend(r['question_id'] for r in group[:10])
    assert [q['source_id'] for q in questions]==expected
    for q in questions:
        raw=byid[q['source_id']];s=scoring[q['id']]
        assert q['question']==raw['question']
        assert q['options']==[raw['options'][i] for i in s['option_order']]
        assert s['answer']==q['labels'][s['option_order'].index(raw['answer_index'])]
        assert set(q)=={'id','source_id','category','question','options','labels'}


def test_full_pipeline_can_find_more_agreement_but_less_accuracy(monkeypatch):
    from scripts.aamas2027_setup import analyze_followup as module
    # Tiny deterministic interval engine here; resampling mathematics is tested
    # separately. This fixture checks units, shared starts, reference scoring,
    # vote accounting, transition denominators and the eight-test family together.
    def interval(values,support=(0,1),strata=None,tag=''):
        mean=float(np.mean(values))
        return {'n':len(values),'mean':mean,'ci':[mean,mean],'bootstrap_ci':[mean,mean],'ci_method':'test_fixture'}
    monkeypatch.setattr(module,'estimate',interval)
    monkeypatch.setattr(module,'signflip',lambda values,tag='':{'p':.01})
    calls=[];scores={}
    for m in ['qwen35_4b','qwen35_9b','opus46','opus55']:
        for cat in range(14):
            for q in range(10):
                qid=f'{cat}-{q}';scores[qid]={'answer':'A'}
                base={'model':m,'question_id':qid,'category':str(cat)}
                for c,t in [('initial',0)]+[(c,t) for c in ['independent','live','replay'] for t in [1,2]]:
                    values=['A','B','C'] if c in ['initial','independent'] else ['B']*3 if c=='live' else ['A']*3
                    for a,value in enumerate(values):
                        calls.append({**base,'channel':c,'step':t,'agent':a,'sample':None,'parsed':{'value':value}})
                for k in range(6):
                    calls.append({**base,'channel':'vote','step':0,'agent':k%3,'sample':k,'parsed':{'value':'A'}})
    result,panels,votes=module.benchmark_analysis(calls,scores)
    assert len(calls)==15120 and len(panels)==4*140*7 and len(votes)==4*140
    assert len(result['primary'])==8
    for r in result['primary']:
        assert r['n']==140 and r['p_holm']==pytest.approx(.08)
        assert r['mean']==pytest.approx(1 if r['metric']=='agreement' else -1/3)
    for r in result['voting']:
        assert r['vote9']['mean']==1 and r['live3']['mean']==0
        assert r['live_minus_vote9']['mean']==-1
    for r in result['transitions']:
        assert r['initial_correct']==140 and r['initial_wrong']==280
        if r['channel']=='live': assert r['correct_to_wrong']==140


def test_positional_sensitivity_is_text_based_and_keeps_category_weights():
    import re
    from scripts.aamas2027_setup.analyze_followup import positional_sensitivity
    root=Path(__file__).resolve().parents[1]
    questions=json.loads((root/'experiments/aamas2027_v2/data/formal_questions.json').read_text(encoding='utf-8'))
    amendment=json.loads((root/'results/aamas2027_v2/analysis_amendment.json').read_text(encoding='utf-8'))
    flagged={q['id'] for q in questions if any(re.search(r'(all|none) of the above',o,re.I) for o in q['options'])}
    assert flagged==set(amendment['flagged_question_ids'])
    panels=[]
    for q in questions:
        for channel in ['live','independent']:
            value=float(q['category']=='philosophy' and channel=='live')
            panels.append({'model':'fixture','question_id':q['id'],'category':q['category'],
                           'step':2,'channel':channel,'agreement':value,'accuracy':value})
    rows=positional_sensitivity(panels,amendment)
    for r in rows:
        assert r['n']==137 and r['category_counts']['philosophy']==8 and r['category_counts']['history']==9
        assert r['mean']==pytest.approx(1/14)
