"""Additional descriptive checks of preserved studies; never changes frozen v1 files."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.aamas2027_setup.analyze_followup import estimate, signflip
from scripts.aamas2027_setup.analyze_core import write_csv
DEST=ROOT/'results/aamas2027_v2/previous_studies'


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'results/aamas2027_core/analysis/analysis.json').read_text(encoding='utf-8'))
    groups=defaultdict(dict)
    for row in csv.DictReader((ROOT/'results/aamas2027_core/analysis/episodes.csv').open(encoding='utf-8')):
        groups[row['model'],row['protocol'],row['initialization']][row['channel'],int(row['block'])]=row
    contrasts=[]
    for key,rows in sorted(groups.items()):
        blocks=sorted(b for c,b in rows if c=='independent')
        for metric in ['late','early','growth']:
            diff=[float(rows['live',b][metric])-float(rows['independent',b][metric]) for b in blocks]
            r={'model':key[0],'protocol':key[1],'initialization':key[2],'metric':metric,
               'status':'post_hoc_descriptive_reanalysis',
               **estimate(diff,(-2,2) if metric=='growth' else (-1,1),tag=str(key)+metric)}
            if metric=='late': r.update(signflip(diff,str(key)))
            contrasts.append(r)
    cell_list=old['cells']
    ceiling=[c for c in cell_list if c['channel']=='independent' and abs(c['late']-1)<1e-12]
    # The archived summary supplies an independently checked historical endpoint;
    # it is not folded into either new primary family.
    candidate=ROOT/'historical/matched/raw_logs'
    if not candidate.exists():
        candidates=list(ROOT.glob('dcu_transfer/instance_*/raw_logs'))
        candidate=next(p for p in candidates if (p/'strict_lcpp_full_free').exists())
    reference=ROOT/'historical/matched/strict_factorial_cells.csv'
    if not reference.exists(): raise FileNotFoundError('Missing archived matched-study reference: '+str(reference))
    cells=list(csv.DictReader(reference.open(encoding='utf-8')))
    history,hashes=[],{}
    for c in cells:
        folder=candidate/c['condition']
        episode_rows=[]
        for p in sorted(folder.glob('episode_*.json')):
            doc=json.loads(p.read_text(encoding='utf-8'))
            actions=defaultdict(list)
            for t in doc['rounds']:
                for item in t['actions']:
                    actions[item['agent_id']].append(item['action']['action_type'])
            hs=[]
            for acts in actions.values():
                counts=Counter(acts)
                hs.append(-sum(v/len(acts)*math.log2(v/len(acts)) for v in counts.values()))
            row={'condition':c['condition'],'episode':p.stem,'entropy':float(np.mean(hs)),
                 'actions':sum(len(a) for a in actions.values()),'parser_failures':doc['parser_failure_count']}
            episode_rows.append(row)
            hashes[c['condition']+'/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        assert len(episode_rows)==int(c['num_episodes'])==100
        mean=float(np.mean([r['entropy'] for r in episode_rows]))
        assert abs(mean-float(c['mean_episode_agent_entropy']))<1e-12
        history.extend(episode_rows)
    result={'ceiling_cells':len(ceiling),'primary_cells':len(groups),
            'exact_ceiling_configurations':[{k:c[k] for k in ['model','protocol','initialization']} for c in ceiling],
            'posthoc_contrasts':contrasts,'historical_cells':cells,
            'matched_recomputed_episodes':len(history),'matched_actions':sum(r['actions'] for r in history),
            'matched_source_hashes':hashes,'all_historical_means_verified':True}
    (DEST/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    write_csv(DEST/'posthoc_contrasts.csv',contrasts)
    write_csv(DEST/'matched_episodes.csv',history)
    write_csv(DEST/'matched_cells.csv',cells)
    print(json.dumps({k:v for k,v in result.items() if k not in ['posthoc_contrasts','matched_source_hashes','historical_cells']},indent=2))


if __name__=='__main__': main()
