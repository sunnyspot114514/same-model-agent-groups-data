"""Offline reconstruction and paired analysis of the prespecified November comparisons."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3
import zipfile

import numpy as np
from scripts.aamas2027_setup.analyze_core import holm
from scripts.aamas2027_setup.analyze_followup import signflip
from .design import (ARCHIVE, DELIVERY, FIX, RAW, MODELS, QA_ARMS, TEAM_ARMS, ROUTES, EVENTS,
                     SITES, MODES, canonical, digest, flow, formal_units, pilot_units, parse, read_json, majority)
from .transport import IDS, now


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.with_suffix(path.suffix+".tmp")
    f.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    f.replace(path)


def read_calls(phase):
    uri=(RAW/phase/"calls.sqlite").resolve().as_uri()+"?mode=ro"
    with sqlite3.connect(uri,uri=True) as db:
        db.row_factory=sqlite3.Row
        records={}
        for r in db.execute("SELECT * FROM calls WHERE state='done'"):
            records[r["id"]]={**dict(r),"parsed":json.loads(r["parsed"]),"result":json.loads(r["result"])}
    return records


def reconstruct(phase, units, records):
    seen=set()
    quality=defaultdict(Counter)
    reqids=defaultdict(list)
    duplicate_ids=Counter()
    usage=defaultdict(Counter)
    route_checks=True
    for u in units:
        g=flow(u)
        batch=next(g)
        while True:
            answers=[]
            for j in batch:
                assert j.id not in seen and j.id in records,j.id
                seen.add(j.id)
                row=records[j.id]
                assert row["provider"]==j.provider and row["kind"]==j.kind and row["schema"]==j.schema
                assert row["prompt_sha"]==j.prompt_sha and row["messages"]==canonical(j.messages),j.id
                assert row["labels"]==canonical(j.labels)
                data=row["result"]
                result=parse(j,data.get("public_output"),data.get("finish"),data["service_status"],phase=="pilot")
                assert result==row["parsed"],j.id
                answers.append(result)
                quality[j.provider][result["status"]]+=1
                if data["service_status"]=="OK":
                    assert data["returned_model"]==IDS[j.provider] and data["request_id"],j.id
                    if j.provider=="GLM":
                        assert data["upstream_requests"]==1
                    reqids[j.provider].append(data["request_id"])
                elif data["service_status"]=="IDENTITY_OR_TOOL_ERROR":
                    route_checks=False
                for k,v in (data.get("usage") or {}).items():
                    if isinstance(v,int):
                        usage[j.provider][k]+=v
            try: batch=g.send(answers)
            except StopIteration: break
    assert seen==set(records)
    for m,ids in reqids.items():
        duplicate_ids[m]=len(ids)-len(set(ids))
    audit={"timestamp":now(),"phase":phase,"complete":True,"validated_slots":len(seen),"units":len(units),
           "quality":dict(quality),"route_checks_passed":route_checks,"duplicate_provider_request_ids":dict(duplicate_ids),
           "usage":dict(usage),"all_inputs_reconstructed":True,"all_outcomes_reparsed":True}
    save(RAW/phase/"audit.json",audit)
    return audit


def rate(values):
    return float(np.mean(values))


def ci_summary(values, tag, strata=None, support=(-1,1), test=False):
    a=np.asarray(values,dtype=float)
    if len(a)==0:
        return {"n":0,"mean":None,"ci":None}
    if strata is None: strata=["all"]*len(a)
    strata=np.asarray(strata)
    assert len(a)==len(strata) and np.isfinite(a).all()
    rng=np.random.default_rng(int(digest("response-ci|"+tag)[:16],16))
    boot=np.zeros(10000)
    for name in sorted(set(strata)):
        group=a[strata==name]
        ix=rng.integers(0,len(group),size=(len(boot),len(group)))
        boot+=group[ix].sum(axis=1)
    ci=np.quantile(boot/len(a),[.025,.975]).tolist()
    result={"n":len(a),"mean":float(a.mean()),"ci":ci,"ci_method":"paired_whole_unit_percentile",
            "bootstrap_ci":ci}
    if np.ptp(a)<1e-12:
        # For unequal-sized strata in secondary subsets, default report only if not constant;
        # weights here always equal empirical stratum counts / n.
        lo,hi=support
        radius=(hi-lo)*math.sqrt(math.log(40)/(2*len(a)))
        result.update(ci=[max(lo,float(a.mean())-radius),min(hi,float(a.mean())+radius)],
                      ci_method="constant_empirical_sample_with_bounded_Hoeffding_interval")
    if test: result.update(signflip(a,"nov21/"+tag,100000))
    return result


def pair_agree(values):
    pairs=list(combinations(values,2))
    return sum(x is not None and x==y for x,y in pairs)/len(pairs)


def get_panel(answers, gold):
    valid=[v for v in answers if v is not None]
    unanimous=len(valid)==len(answers) and len(set(valid))==1
    return {"agreement":pair_agree(answers),"accuracy":answers.count(gold)/len(answers),
            "n_missing":len(answers)-len(valid),"unanimous":int(unanimous),
            "accepted_correct":int(unanimous and answers[0]==gold),
            "accepted_wrong":int(unanimous and answers[0]!=gold)}


def start_type(v,gold):
    if None in v:return "incomplete"
    if len(set(v))==1:return "unanimous_correct" if v[0]==gold else "unanimous_wrong"
    if gold not in v:return "no_correct_answer"
    if len(set(v))==3:return "all_distinct_one_correct"
    return "correct_majority" if v.count(gold)==2 else "correct_minority"


def qa_row(u, rec, gold):
    def get(arm,a):
        return rec[f"{u.id}/{arm}/{a}"]["parsed"]
    initial=[get("initial",a)["answer"] for a in range(3)]
    labels={arm:[get(arm,a)["answer"] for a in range(3)] for arm in QA_ARMS}
    arms={arm:get_panel(v,gold) for arm,v in {"initial":initial,**labels}.items()}
    out={"question":u.case,"model":u.roster,"gold":gold,"initial":initial,"labels":labels,
         "start":start_type(initial,gold),"arms":arms,
         "missing_reasons":sum(get("initial",a)["reason"] is None for a in range(3)),
         "all_labels_valid":all(None not in row for row in [initial,*labels.values()])}
    if u.focal is None:return out
    a=u.focal
    target=labels["labels"][a]
    twin=get("twin",a)["answer"]
    f={"slot":a,"target":target,"twin":twin,"informative":target is not None and twin is not None and twin!=target}
    others=[j for j in range(3) if j!=a]
    for route in ROUTES:
        y=get(route+"/return",a)["answer"]
        peers=[get(route+"/peer",j)["answer"] for j in others]
        f[route]={"final":y,"peer_replies":peers,"retained":int(target is not None and y==target),
                  "retain_missing":int(y is None or target is None),
                  "correct":int(y==gold),"peer_adoption":sum(target is not None and v==target for v in peers)/2}
    out["feedback"]=f
    return out


def team_row(u,records,score):
    out={}
    n=len(u.slots)
    for arm in TEAM_ARMS:
        ballots={s:[records[f"{u.id}/{arm}/{s}/{i}"]["parsed"]["answer"] for i in range(n)]
                 for s in ("site",*EVENTS)}
        site=majority(ballots["site"],SITES,u.case,"site")
        modes=[majority(ballots[e],MODES,u.case,f"mode/{site}/{e}") for e in EVENTS]
        ix=str(SITES.index(site))+"".join(modes)
        payoff=score["all_policy_payoffs"][ix]
        regret=score["optimal_expected_payoff"]-payoff
        assert regret>=0
        all_unanimous=all(None not in v and len(set(v))==1 for v in ballots.values())
        out[arm]={"site":site,"modes":modes,"payoff":payoff,"regret":regret,"ballots":ballots,
                  "site_agreement":pair_agree(ballots["site"]),
                  "mode_agreement":rate([pair_agree(ballots[e]) for e in EVENTS]),
                  "unanimous_suboptimal_policy":int(all_unanimous and regret>0),
                  "missing_votes":sum(v.count(None) for v in ballots.values())}
    return {"world":u.case,"roster":u.roster,"family":u.family,"oracle":score["optimal_expected_payoff"],
            "stratum":canonical([*score["local_majority_site_matches_for_3_5"],score["oracle_site"]]),
            "range":max(score["all_policy_payoffs"].values())-min(score["all_policy_payoffs"].values()),
            "missing_proposals":sum(records[f"{u.id}/proposal/{i}"]["parsed"]["plan"] is None for i in range(n)),
            "arms":out}


def q_contrast(rows,l,r,metric,tag,test=False):
    vals=[x["arms"][l][metric]-x["arms"][r][metric] for x in rows]
    res=ci_summary(vals,tag,test=test)
    if rows and metric=="accuracy":
        res["missing_label_bounds"]=[rate([d-x["arms"][r]["n_missing"]/3 for d,x in zip(vals,rows)]),
                                     rate([d+x["arms"][l]["n_missing"]/3 for d,x in zip(vals,rows)])]
    return res


def team_contrast(rows,metric,tag,test=False):
    gain=[r["arms"]["facts"][metric]-r["arms"]["labels"][metric] for r in rows]
    lim=max((x["range"] for x in rows),default=1) if metric=="payoff" else 1
    return ci_summary(gain,tag,[r["stratum"] for r in rows],(-lim,lim),test)


def analyze(phase):
    units=pilot_units() if phase=="pilot" else formal_units()
    records=read_calls(phase)
    audit=reconstruct(phase,units,records)
    if phase=="pilot":
        return audit
    assert len(records)==16140 and audit["route_checks_passed"]
    scores={r["id"]:r for r in read_json(FIX/"dispatch_scoring_offline.json")}
    with zipfile.ZipFile(ARCHIVE) as z:
        keys=json.loads(z.read("experiments/aamas2027_v3/data/scoring.json"))
    questions=[qa_row(u,records,keys[u.case]["answer"]) for u in units if u.family=="qa"]
    worlds=[team_row(u,records,scores[u.case]) for u in units if u.family!="qa"]
    dest=DELIVERY/"formal_results"
    save(dest/"question_outcomes.json",questions)
    save(dest/"world_outcomes.json",worlds)
    primary,secondary,cells,minority=[],{}, {}, {}
    for model in MODELS:
        q=[x for x in questions if x["model"]==model]
        f=[x["feedback"] for x in q if "feedback" in x]
        w=[x for x in worlds if x["roster"]==model and x["family"]=="team3"]
        assert (len(q),len(f),len(w))==(120,100,48)
        def append(experiment,metric,result):
            primary.append({"model":model,"experiment":experiment,"outcome":metric,**result})
        append("public_reason","reason_minus_label_individual_accuracy",
               q_contrast(q,"reasons","labels","accuracy",model+"-reason",True))
        rd=[x["actual"]["retained"]-x["yoked"]["retained"] for x in f]
        fr=ci_summary(rd,model+"-feedback",test=True)
        fr["missing_label_bounds"]=[rate([v-x["yoked"]["retain_missing"] for v,x in zip(rd,f)]),
                                    rate([v+x["actual"]["retain_missing"] for v,x in zip(rd,f)])]
        append("return_path","actual_minus_yoked_retention",fr)
        append("team_payoff","facts_minus_labels_net_points",team_contrast(w,"payoff",model+"-payoff",True))
        s={}
        for a,b in (("reasons","labels"),("reasons","placebo"),("placebo","labels"),("labels","independent")):
            for metric in ("accuracy","agreement","accepted_wrong","unanimous"):
                s[f"{a}-{b}/{metric}"]=q_contrast(q,a,b,metric,f"{model}/{a}-{b}/{metric}")
        complete=[x for x in q if x["all_labels_valid"] and not x["missing_reasons"]]
        s["complete_reason_sensitivity"]=q_contrast(complete,"reasons","labels","accuracy",model+"-complete-reason")
        for metric in ("retained","correct","peer_adoption"):
            for subset,items in (("all",f),("different_initial_route",[x for x in f if x["informative"]]),
                                 ("complete_path",[x for x in f if x["target"] and x["twin"] and all(
                                     x[route]["final"] and all(x[route]["peer_replies"]) for route in ROUTES)])):
                vals=[x["actual"][metric]-x["yoked"][metric] for x in items]
                s[f"feedback_{subset}/{metric}"]=ci_summary(vals,f"{model}/feedback/{subset}/{metric}")
        cells[model]={}
        for arm in ("initial",*QA_ARMS):
            ar=[x["arms"][arm] for x in q]
            accept=sum(x["unanimous"] for x in ar)
            cells[model][arm]={"n":len(ar),"accuracy":rate([x["accuracy"] for x in ar]),
                   "agreement":rate([x["agreement"] for x in ar]),"unanimous":accept,
                   "right_accepted":sum(x["accepted_correct"] for x in ar),
                   "wrong_accepted":sum(x["accepted_wrong"] for x in ar),"missing":sum(x["n_missing"] for x in ar)}
        minority[model]={}
        for group in sorted({x["start"] for x in q}):
            subset=[x for x in q if x["start"]==group]
            subs={"n":len(subset),"reason_minus_label_accuracy":q_contrast(subset,"reasons","labels","accuracy",
                         model+group+"-subgroup")}
            if group=="correct_minority":
                for arm in QA_ARMS:
                    switched=kept=missing=0
                    for x in subset:
                        for before,after in zip(x["initial"],x["labels"][arm]):
                            if after is None: missing+=1
                            if before==x["gold"]:kept+=int(after==x["gold"])
                            else:switched+=int(after==x["gold"])
                    subs[arm]={"initially_wrong_to_correct":switched,"initially_wrong_n":2*len(subset),
                               "initially_right_kept":kept,"initially_right_n":len(subset),"missing":missing}
            minority[model][group]=subs
        for fam in ("team3","team5"):
            rows=[t for t in worlds if t["roster"]==model and t["family"]==fam]
            for arm in TEAM_ARMS:
                cells[model][fam+"/"+arm]={k:rate([t["arms"][arm][k] for t in rows]) for k in
                        ("payoff","regret","site_agreement","mode_agreement","unanimous_suboptimal_policy","missing_votes")}
            s[f"{fam}/payoff_gain"]=team_contrast(rows,"payoff",model+fam)
            s[f"{fam}/complete_payoff_gain"]=team_contrast([t for t in rows if not t["missing_proposals"]
                    and not any(t["arms"][a]["missing_votes"] for a in TEAM_ARMS)],"payoff",model+fam+"complete")
        secondary[model]=s
    for row,p in zip(primary,holm([r["p"] for r in primary])):
        row["p_holm"]=p
    def gain(x):return x["arms"]["facts"]["payoff"]-x["arms"]["labels"]["payoff"]
    by={(w["family"],w["roster"],w["world"]):w for w in worlds}
    subset=read_json(FIX/"dispatch_instances.json")["paired_five_agent_worlds"]
    strata=[by["mixed","Mixed",name]["stratum"] for name in subset]
    lim=max(x["range"] for x in worlds)*2
    extensions={}
    for model in MODELS:
        values=[gain(by["team5",model,name])-gain(by["team3",model,name]) for name in subset]
        extensions["size/"+model]=ci_summary(values,"size/"+model,strata,(-lim,lim))
    mixed=[by["mixed","Mixed",name] for name in subset]
    cells["Mixed"]={arm:{k:rate([r["arms"][arm][k] for r in mixed]) for k in
           ("payoff","regret","site_agreement","mode_agreement","unanimous_suboptimal_policy","missing_votes")}
           for arm in TEAM_ARMS}
    extensions["mixed_3_evidence_gain"]=team_contrast(mixed,"payoff","mixed-gain")
    values=[gain(by["mixed","Mixed",name])-rate([gain(by["team3",m,name]) for m in MODELS]) for name in subset]
    extensions["mixed_minus_mean_matched_homogeneous_gain"]=ci_summary(values,"roster",strata,(-lim,lim))
    for arm in TEAM_ARMS:
        values=[by["mixed","Mixed",name]["arms"][arm]["payoff"]-rate([
            by["team3",m,name]["arms"][arm]["payoff"] for m in MODELS]) for name in subset]
        extensions["mixed_minus_matched_homogeneous_payoff/"+arm]=ci_summary(values,"mix"+arm,strata,(-lim,lim))
    output={"complete":True,"analyzed_utc":now(),"primary":primary,"secondary":secondary,"cells":cells,
            "initial_groups":minority,"secondary_extensions":extensions,"audit":audit}
    save(dest/"analysis.json",output)
    report=["# AAMAS 1714 十一月补充实验","",
            "三个模型各完成 5,380 个计划位置，共 16,140 个。区间是按题或场景配对的边际 95% 区间。九项主检验统一进行 Holm 校正。","",
            "| 部署 | 主对比 | 效应 | 95% 区间 | Holm p |","|---|---|---:|---|---:|"]
    labels={"public_reason":"有理由减仅标签，个人正确率（百分点）","return_path":"真实减替代路径，A 保留原判断（百分点）",
            "team_payoff":"共享收益表减仅选择，团队净收益（分）"}
    for row in primary:
        scale=1 if row["experiment"]=="team_payoff" else 100
        l,h=row["ci"]
        report.append(f'| {row["model"]} | {labels[row["experiment"]]} | {scale*row["mean"]:+.2f} | '
                      f'[{scale*l:+.2f}, {scale*h:+.2f}] | {row["p_holm"]:.4g} |')
    report.extend(["","五人组和混合组属于事先指定的次要扩展。详细的配对差值、初始少数分组、缺失范围和数据质量见 analysis.json。",""])
    (dest/"结果.md").write_text("\n".join(report),encoding="utf-8")
    return output


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=["pilot","formal"])
    a=ap.parse_args()
    result=analyze(a.phase)
    print(f"{a.phase} audit complete")
