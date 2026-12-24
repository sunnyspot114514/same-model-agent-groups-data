"""Post-launch format sensitivity on observed answers, with no new hypotheses."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.aamas2027_setup.answer_format_audit_v3 import explicit_answer
from scripts.aamas2027_setup.verify_v3_numeric import outcomes

OUT=ROOT/'results/aamas2027_v3'
PROFILES=('deepseek_official','glm_zai_agent')
ARMS=('independent','live','replay','neutral_replay')


def main():
    assert all(json.loads((OUT/p/'summary.json').read_text(encoding='utf-8'))['status']=='complete' for p in PROFILES)
    questions={q['id']:q for q in json.loads((ROOT/'experiments/aamas2027_v3/data/questions.json').read_text(encoding='utf-8'))}
    scoring=json.loads((ROOT/'experiments/aamas2027_v3/data/scoring.json').read_text(encoding='utf-8'))
    report={'post_launch_diagnostic':True,'additional_significance_tests':False,
            'scope':'Re-extract explicit labels from already observed final text; selection and actual peer histories stay unchanged. Not a counterfactual rerun with a different online parser.',
            'profiles':{}}
    for profile in PROFILES:
        records=[json.loads(line) for line in (OUT/profile/'calls.jsonl').open(encoding='utf-8')]
        selected=json.loads((OUT/profile/'selection.json').read_text(encoding='utf-8'))['selected_question_ids']
        original,alternative,counts,recovered={},{},Counter(),Counter()
        for r in records:
            q=questions[r['question_id']]
            value,rule=explicit_answer(r.get('raw_output'),r.get('finish_reason'),q['labels'],q['options'])
            if r['parsed']['status']=='ENDPOINT_ERROR':value,rule=None,'endpoint_error_retained'
            counts[rule]+=1
            key=(r['question_id'],r['channel'],r['step'],r['agent'],r['draw'])
            original[key]=r['parsed']['value'];alternative[key]=value
            if value!=r['parsed']['value']:recovered[r['channel']]+=1
        metrics={}
        for label,lookup in [('strict',original),('explicit',alternative)]:
            for q in selected:
                for arm in ARMS:
                    labels=[lookup[q,arm,2,a,None] for a in range(3)]
                    metrics[label,q,arm]=outcomes(labels,scoring[q]['answer'])
        contrasts=[]
        for left,right in [('live','independent'),('replay','neutral_replay')]:
            for metric in ('agreement','accuracy'):
                row={'contrast':left+'-'+right,'metric':metric,'n':len(selected)}
                for label in ('strict','explicit'):
                    row[label+'_mean']=sum(metrics[label,q,left][metric]-metrics[label,q,right][metric] for q in selected)/len(selected)
                contrasts.append(row)
        report['profiles'][profile]={'extraction_rules':dict(counts),'additional_labels_by_channel':dict(recovered),
                                    'same_selected_sample':True,'contrasts':contrasts}
    (OUT/'analysis/format_sensitivity.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
