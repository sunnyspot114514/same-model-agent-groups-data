"""Create v2 tables and scientific figures from audited analysis, without model calls."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
NAMES={'qwen35_4b':'Qwen3.5-4B','qwen35_9b':'Qwen3.5-9B','opus46':'Claude Opus 4.6','opus55':'Claude Opus 5.5',
       'qwen':'Qwen3.8-27B','gemma':'Gemma-4-31B-it','gpt6':'GPT-6-Sol','gpt56':'GPT-5.6-Sol'}
ORDER=['qwen35_4b','qwen35_9b','opus46','opus55']
CH={'independent':'I','live':'L','replay':'R','initial':'start'}


def f(x):
    return f'{0. if abs(x)<.0005 else x:.3f}'


def ci(r):
    flag=r'$^{\dagger}$' if 'bound' in r.get('ci_method','') else ''
    return '['+f(r['ci'][0])+', '+f(r['ci'][1])+']'+flag


def val(r):
    return f(r['mean'])+' '+ci(r)


def pval(v):
    return r'$<.001$' if v<.001 else f(v)


def table(path,header,rows,align,long=False):
    env='longtable' if long else 'tabular'
    s='\\begin{'+env+'}{'+align+'}\n\\toprule\n'+' & '.join(header)+r' \\'+'\n\\midrule\n'
    if long: s+='\\endhead\n'
    s+='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)
    s+='\n\\bottomrule\n\\end{'+env+'}\n'
    path.write_text(s,encoding='utf-8')


def main(analysis,paper):
    data=json.loads(analysis.read_text(encoding='utf-8'))
    old=json.loads((ROOT/'results/aamas2027_core/analysis/analysis.json').read_text(encoding='utf-8'))
    prev=json.loads((ROOT/'results/aamas2027_v2/previous_studies/audit.json').read_text(encoding='utf-8'))
    dest=paper/'tables';dest.mkdir(parents=True,exist_ok=True)
    figs=paper/'figures';figs.mkdir(exist_ok=True)
    cells={(r['model'],r['channel'],r['step']):r for r in data['benchmark']['cells']}
    primary={(r['model'],r['metric']):r for r in data['benchmark']['primary']}
    rows=[]
    for m in ORDER:
        for metric,name in [('agreement','Agreement'),('accuracy','Accuracy')]:
            r=primary[m,metric]
            rows.append([NAMES[m],name,f(cells[m,'independent',2][metric]['mean']),f(cells[m,'live',2][metric]['mean']),
                         f(r['mean']),ci(r),pval(r['p_holm'])])
    table(dest/'benchmark_primary.tex',['Model','Outcome','I','L',r'$L-I$',r'95\% interval / bound',r'$p_{\rm Holm}$'],rows,'llrrrrr')
    rows=[]
    for m in ['opus46','opus55']:
        for metric in ['agreement','accuracy']:
            r=primary[m,metric];n=r['nonzero_blocks']
            rows.append([NAMES[m],metric,n,f'{2/(2**n):.6f}',f'{r["p"]:.6f}',f'{r["p_holm"]:.6f}'])
    table(dest/'benchmark_discreteness.tex',['Model','Outcome',r'$m$',r'Minimum $p$',r'Observed $p$',r'$p_{\rm Holm}$'],rows,'llrrrr')
    rows=[]
    for m in ORDER:
        for metric in ['agreement','accuracy']:
            r=primary[m,metric]
            rows.append([NAMES[m],metric,f(r['mean']),
                         '['+f(r['missing_lower'])+', '+f(r['missing_upper'])+']',
                         cells[m,'independent',2]['invalid'],cells[m,'live',2]['invalid']])
    table(dest/'benchmark_missing.tex',['Model','Outcome',r'$L-I$','Label-uncertainty range','I null','L null'],rows,'llrrrr')
    rows=[]
    for r in data['benchmark']['positional_sensitivity']:
        rows.append([NAMES[r['model']],r['metric'],f(primary[r['model'],r['metric']]['mean']),f(r['mean']),ci(r)])
    table(dest/'benchmark_positional.tex',['Model','Outcome','Primary (140)','Sensitivity (137)',r'95\% interval / bound'],rows,'llrrr')
    rows=[]
    for m in ORDER:
        for c,t in [('initial',0)]+[(c,t) for c in ['independent','live','replay'] for t in [1,2]]:
            r=cells[m,c,t]
            rows.append([NAMES[m],CH[c]+('/'+str(t) if t else ''),*[val(r[k]) for k in ['agreement','accuracy','wrong_unanimity']],str(r['invalid'])])
    table(dest/'benchmark_cells.tex',['Model','Stage','Agreement','Accuracy','Wrong unanimity','Null'],rows,'llrrrr',True)
    rows=[]
    for r in data['benchmark']['secondary']:
        rows.append([NAMES[r['model']],r['contrast'].replace('independent','I').replace('replay','R').replace('live','L'),
                     r['metric'].replace('_',' '),f(r['mean']),ci(r)])
    table(dest/'benchmark_secondary.tex',['Model','Contrast','Outcome','Difference',r'95\% interval / bound'],rows,'lllrr',True)
    rows=[]
    for m in ORDER:
        r=next(r for r in data['benchmark']['voting'] if r['model']==m)
        rows.append([NAMES[m],f(r['vote3']['mean']),f(r['vote9']['mean']),f(r['live3']['mean']),val(r['live_minus_vote9'])])
    table(dest/'benchmark_voting.tex',['Model','Initial vote (3)','Independent vote (9)','Live vote (9)',r'Live $-$ independent'],rows,'lrrrr')
    rows=[]
    for r in data['benchmark']['transitions']:
        rows.append([NAMES[r['model']],CH[r['channel']],str(r['correct_to_wrong'])+'/'+str(r['initial_correct']),
                     str(r['wrong_to_correct'])+'/'+str(r['initial_wrong']),r['correct_to_unknown'],r['wrong_to_unknown']])
    table(dest/'benchmark_transitions.tex',['Model','Arm',r'Correct $\to$ wrong',r'Wrong $\to$ correct',r'C $\to$ null',r'W $\to$ null'],rows,'llrrrr')
    rows=[]
    for r in data['benchmark']['initial_strata']:
        rows.append([NAMES[r['model']], 'discordant' if r['initial_disagreement'] else 'unanimous',CH[r['channel']],r['n'],
                     *[f(r[k]) if r[k] is not None else '--' for k in ['agreement','accuracy','wrong_unanimity']]])
    table(dest/'benchmark_strata.tex',['Model','Initial panel','Arm','Questions','Agreement','Accuracy','Wrong unanimity'],rows,'lllrrrr',True)
    if 'replication' in data:
        rows=[]
        for r in data['replication']['contrasts']:
            rows.append([r['contrast'].replace('independent','I').replace('replay','R').replace('live','L'),
                         '9--12' if r['metric']=='late' else '7--8',f(r['mean']),ci(r),pval(r['p']) if 'p' in r else '--'])
        table(dest/'replication.tex',['Contrast','Rounds','Difference',r'95\% interval / bound',r'$p$'],rows,'llrrr')
        rows=[]
        for r in data['replication']['cells']:
            rows.append([CH[r['channel']],r['n'],f(r['mean']),ci(r),f(r['missing_upper']),f(r['entropy'])])
        table(dest/'replication_cells.tex',['Arm','Groups','Late agreement',r'95\% interval / bound',
              'Label upper',r'$H$'],rows,'lrrrrr')
        rows=[]
        for r in data['replication']['cells']:
            rows.append([CH[r['channel']],*[f(rate) for rate in r['action_rates']]])
        table(dest/'replication_actions.tex',['Arm','Cooperate','Defect','Defend','Negotiate','Abstain'],rows,'lrrrrr')
        rows=[]
        for r in data['replication']['contrasts']:
            rows.append([r['contrast'].replace('independent','I').replace('replay','R').replace('live','L'),
                         '9--12' if r['metric']=='late' else '7--8',f(r['mean']),
                         '['+f(r['missing_lower'])+', '+f(r['missing_upper'])+']'])
        table(dest/'replication_missing.tex',['Contrast','Rounds','Difference','Label-uncertainty range'],rows,'llrr')
        sensitivity=data['replication']['failed_block_sensitivity']
        rows=[]
        for r in sensitivity['contrasts']:
            rows.append([r['contrast'].replace('independent','I').replace('replay','R').replace('live','L'),
                         r['n'],f(r['mean']),ci(r)])
        table(dest/'replication_failed_block.tex',['Contrast','Retained groups','Difference',r'95\% interval / bound'],rows,'lrrr')
    rows=[]
    for m in ['qwen','gemma','gpt6','gpt56','opus55','opus46']:
        for protocol in (['prompt_json','schema_json'] if m in ['qwen','gemma'] else ['schema_json']):
            r=next(r for r in old['contrasts'] if r['model']==m and r['protocol']==protocol and r['initialization']=='divergent' and r['contrast']=='live-independent')
            group={r['channel']:r for r in old['cells'] if r['model']==m and r['protocol']==protocol and r['initialization']=='divergent'}
            rows.append([NAMES[m],'P' if protocol=='prompt_json' else 'S',f(group['independent']['late']),f(group['live']['late']),
                         f(r['delta']),ci(r),pval(r['holm_p'])])
    table(dest/'original_divergent.tex',['Model','Protocol','I','L',r'$L-I$',r'95\% interval / bound',r'$p_{\rm Holm}$'],rows,'llrrrrr')
    rows=[]
    for backend in ['lcpp','ollama']:
        for c in ['solo','full','blind','aggregate']:
            vals=[next(r for r in prev['historical_cells'] if r['backend']==backend and r['visibility']==c and r['norm']==n) for n in ['free','norm']]
            rows.append(['llama.cpp' if backend=='lcpp' else 'Ollama',c,*[f(float(r['mean_episode_agent_entropy'])) for r in vals]])
    table(dest/'matched_history.tex',['Stack','Channel','No rule','Rule'],rows,'llrr')
    rows=[]
    for r in prev['posthoc_contrasts']:
        if r['metric']!='early': continue
        rows.append([NAMES[r['model']],'P' if r['protocol']=='prompt_json' else 'S',r['initialization'],f(r['mean']),ci(r)])
    table(dest/'posthoc_early.tex',['Model','Protocol','History',r'Early $L-I$',r'95\% interval / bound'],rows,'lllrr',True)
    if 'cost' in data:
        rows=[]
        for r in data['cost']:
            rows.append([NAMES[r['model']],r['study'],CH.get(r['channel'],r['channel']),r['calls'],r['invalid'],
                         f(r['ledger']),r['prompt_tokens'],r['completion_tokens'],r['reasoning_tokens']])
        table(dest/'followup_cost.tex',['Model','Study','Arm','Calls','Null','USD ledger','Input','Output','Reasoning'],rows,'lllrrrrrr',True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    if 'replication' in data:
        fig,axs=plt.subplots(1,2,figsize=(7,2.5),sharey=True,layout='constrained')
        colors={'independent':'#28688f','live':'#cc652e','replay':'#538754'}
        for ax,title,version in zip(axs,['Original: 20 groups','Follow-up: 60 groups'],['old','new']):
            for c in ['independent','live','replay']:
                if version=='old':
                    r=next(r for r in old['cells'] if (r['model'],r['protocol'],r['initialization'],r['channel'])==('opus46','schema_json','divergent',c))
                    means=r['trajectory'];lo=hi=None
                else:
                    r=next(r for r in data['replication']['cells'] if r['channel']==c)
                    means=[x['mean'] for x in r['trajectory']]
                    lo,hi=zip(*(x['ci'] for x in r['trajectory']))
                xs=range(1,len(means)+1)
                ax.plot(xs,means,label={'independent':'Independent','live':'Live','replay':'Replay'}[c],color=colors[c],
                        marker={'independent':'o','live':'s','replay':'^'}[c],markersize=3,linestyle='--' if c=='replay' else '-')
                if lo is not None: ax.fill_between(xs,lo,hi,color=colors[c],alpha=.12,lw=0)
            ax.set(title=title,xlabel='Round',ylim=(-.02,1.03));ax.grid(axis='y',alpha=.2)
        axs[0].set_ylabel('Pair agreement');axs[0].legend(loc='lower right',fontsize=8,frameon=False)
        fig.savefig(figs/'replication.pdf');fig.savefig(figs/'replication.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(7,2.5),layout='constrained')
    for ax,metric,title in zip(axs,['agreement','accuracy'],['Agreement effect','Accuracy effect']):
        for i,m in enumerate(ORDER):
            r=primary[m,metric];value=r['mean'];lo,hi=r['ci']
            ax.errorbar(value,i,xerr=np.array([[value-lo],[hi-value]]),fmt='o',color='#28688f',capsize=3)
        ax.axvline(0,color='#666666',lw=.8);ax.set_yticks(range(4),[NAMES[m] for m in ORDER]);ax.invert_yaxis()
        ax.set(title=title,xlabel='Live minus independent');ax.grid(axis='x',alpha=.2)
    fig.savefig(figs/'benchmark_effects.pdf');fig.savefig(figs/'benchmark_effects.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,default=ROOT/'results/aamas2027_v2/analysis/analysis.json')
    p.add_argument('--paper',type=Path,default=ROOT/'paper/aamas2027_v2');a=p.parse_args();main(a.analysis,a.paper)
