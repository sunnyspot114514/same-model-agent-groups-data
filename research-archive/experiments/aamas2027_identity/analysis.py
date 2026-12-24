"""Offline reconstruction, one preregistered interaction test, and secondary client bridge."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
import json
import math
import sqlite3
from collections import Counter,defaultdict
from hashlib import sha256
import zipfile
import numpy as np

from experiments.aamas2027_response.run import save
from experiments.aamas2027_response.design import canonical,digest
from experiments.aamas2027_response.transport import now
from scripts.aamas2027_setup.glm_gate_v3 import validate_request
from scripts.aamas2027_setup.analyze_followup import panel
from scripts.aamas2027_setup.answer_format_audit_v3 import explicit_answer
from .design import (ARCHIVE,CARRIERS,CHANNELS,EXPORT,OUT,IDENTITY,PRIMARY_MARGIN,REPEATS,
                     expected_slots,flow,schedules,read_cases,VERSION)
from .route import oc_audit,MODEL
from .run import parsed


def read_db(phase):
    p=(OUT/phase/"calls.sqlite").resolve()
    with sqlite3.connect(p.as_uri()+"?mode=ro",uri=True,timeout=15) as db:
        db.row_factory=sqlite3.Row
        assert db.execute("pragma quick_check").fetchone()[0]=="ok"
        assert not db.execute("select count(*) from calls where state!='done'").fetchone()[0]
        return {r["id"]:{**dict(r),"result":json.loads(r["result"]),"parsed":json.loads(r["parsed"])}
                for r in db.execute("select * from calls")}


def wire_check(phase,records):
    pilot=phase=="pilot"
    assert len(records)==expected_slots(pilot)
    seen=set();prefixes=Counter();quality=defaultdict(Counter);wire=Counter();request_ids=[]
    missing=Counter();lat=defaultdict(list);tokens=defaultdict(Counter)
    for c,rep,profiles in schedules(pilot):
        g=flow(c,rep,profiles);batch=next(g)
        for step in (1,2):
            receipts={};answers=[]
            for j in batch:
                assert j.id in records and j.id not in seen,j.id
                seen.add(j.id);row=records[j.id];d=row["result"];a=row["parsed"];answers.append(a)
                assert (row["kind"],row["provider"],row["prompt_sha"],row["messages"],row["labels"])==(
                    j.kind,"GLM",j.prompt_sha,canonical(j.messages),canonical(j.labels))
                assert parsed(j,d)==a
                p=j.kind;ch=j.id.split("/")[3];agent=int(j.id.split("/")[-1])
                quality[p][a["status"]]+=1
                if d["service_status"]=="OK":
                    assert d["returned_model"]==MODEL and d["request_id"] and d["upstream_requests"]==1
                    request_ids.append(d["request_id"])
                    if p!="native" and d["finish"]!="max_tokens":assert d["terminal_text_matches"]
                assert d["service_status"]!="IDENTITY_OR_TOOL_ERROR"
                if "elapsed_s" in d:lat[p].append(d["elapsed_s"])
                for k,v in (d.get("usage") or {}).items():
                    if isinstance(v,int):tokens[p][k]+=v
                audit=d.get("audit") or {};body=audit.get("forwarded_body")
                if body is None:
                    assert d["service_status"]!="OK"
                    missing[p]+=1
                    continue
                assert audit["wire_canonical_sha256"]==digest(canonical(body))
                if p=="native":
                    validate_request(body,{"messages":j.messages})
                    assert sum(b["text"]==IDENTITY for b in body["system"])==1
                    text=next(b["content"] for b in body["messages"] if b["role"]=="user")
                    receipts[(p,ch,agent)]=(text,None,None)
                else:
                    fresh=oc_audit(body,j)
                    assert fresh["without_treatment_sha256"]==audit["without_treatment_sha256"]
                    text=body["messages"][0]["content"][0]["text"]
                    stripped={**body,"system":[{**body["system"][0],"text":j.system}],
                         "messages":[{"role":"user","content":[{**body["messages"][0]["content"][0],"text":"<HISTORY>"}]}]}
                    receipts[(p,ch,agent)]=(text,audit["without_treatment_sha256"],digest(canonical(stripped)))
                assert audit["verified_role_sentence_count"]==int(p!="off")
                prefixes[p]+=1
            for ch,agent in itertools.product(CHANNELS,range(3)):
                plus=receipts.get(("on",ch,agent));minus=receipts.get(("off",ch,agent));native=receipts.get(("native",ch,agent))
                if plus and minus:
                    assert plus[2]==minus[2]
                    if step==1:assert plus[0]==minus[0] and plus[1]==minus[1]
                    if plus[0]==minus[0]:
                        assert plus[1]==minus[1]
                        wire[f"u{step}_identical_full_body_apart_from_sentence"]+=1
                    wire[f"u{step}_matched_configuration"]+=1
                if native and plus and step==1:
                    assert native[0].replace("\r\n","\n")==plus[0].replace("\r\n","\n")
                    wire["native_bridge_first_update_same_task_and_history"]+=1
            try:batch=g.send(answers)
            except StopIteration:assert step==2
    assert seen==set(records) and len(request_ids)==len(set(request_ids))
    audit={"utc":now(),"phase":phase,"slots":len(seen),"wire_checks_passed":True,
           "missing_audits":sum(missing.values()),"missing_by_profile":dict(missing),"verified_systems":dict(prefixes),
           "paired_wire_checks":dict(wire),"returned_distinct_provider_ids":len(request_ids),
           "quality":dict(quality),"usage":dict(tokens),
           "seconds_per_call":{m:{"median":float(np.median(v)),"p90":float(np.quantile(v,.9))} for m,v in lat.items()}}
    save(OUT/phase/"audit.json",audit);return audit


def mean(values):
    return float(np.mean(values))


def estimate(values,label,support=(-1.,1.)):
    x=np.asarray(values,dtype=float)
    if not len(x):return {"n":0,"mean":None,"ci":None}
    assert np.isfinite(x).all()
    rng=np.random.default_rng(int(digest(VERSION+"|"+label)[:16],16))
    means=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    ci=np.quantile(means,[.025,.975]).tolist();mu=mean(x)
    r={"n":len(x),"mean":mu,"ci":ci,"bootstrap_ci":ci,"method":"whole_question_percentile"}
    if np.ptp(x)<1e-12:
        lo,hi=support;rad=(hi-lo)*math.sqrt(math.log(40)/(2*len(x)))
        r.update(method="constant_sample_bounded_Hoeffding",ci=[max(lo,mu-rad),min(hi,mu+rad)])
    return r


def exact_signflip(values):
    # Each question averages two repeats, with three pairs per arm. Integer
    # scores permit complete enumeration of the null sums by convolution.
    x=[round(v*6) for v in values]
    assert all(abs(v-k/6)<1e-9 for v,k in zip(values,x))
    freq=Counter({0:1});n=0
    for d in map(abs,x):
        if d==0:continue
        n+=1; nxt=Counter()
        for total,count in freq.items():
            nxt[total+d]+=count;nxt[total-d]+=count
        freq=nxt
    return {"p":sum(k for s,k in freq.items() if abs(s)>=abs(sum(x)))/2**n,
            "nonzero_questions":n,"method":"two_sided_exact_question_sign_flip"}


def question_row(c,records,gold):
    out={"question":c.id,"category":c.task["category"],"initial":c.initial,"gold":gold,
         "main_paths_complete":True,"main_endpoints_complete":True,"by_condition":{}}
    for p,reps in REPEATS.items():
        for ch in CHANNELS:
            for step in (1,2):
                results=[];alternatives=[];labels=[]
                for r in range(reps):
                    vals=[];alt=[]
                    for a in range(3):
                        d=records[f"{c.id}/{r}/{p}/{ch}/{step}/{a}"];value=d["parsed"]["answer"]
                        vals.append(value);restored=value
                        if value is None and d["result"]["service_status"]=="OK":
                            restored,_=explicit_answer(d["result"].get("public_output"),d["result"].get("finish"),
                                                     c.task["labels"],c.task["options"])
                        alt.append(restored)
                    results.append(panel(vals,gold));alternatives.append(panel(alt,gold));labels.append(vals)
                    if p!="native" and None in vals:
                        out["main_paths_complete"]=False
                        if step==2:out["main_endpoints_complete"]=False
                row={k:mean([r[k] for r in results]) for k in
                     ("agreement","agreement_upper","accuracy","accuracy_upper","invalid","wrong_unanimity")}
                row.update(labels=labels,explicit_agreement=mean([r["agreement"] for r in alternatives]),
                           explicit_accuracy=mean([r["accuracy"] for r in alternatives]))
                out["by_condition"][f"{p}/{ch}/{step}"]=row
    return out


def get(q,p,ch,step,key):
    return q["by_condition"][f"{p}/{ch}/{step}"][key]


def delta(q,p,step,key):
    return get(q,p,"live",step,key)-get(q,p,"independent",step,key)


def grouped_results(rows):
    effects={};interactions={};levels={};direct={}
    for step in (1,2):
        for key in ("agreement","accuracy","explicit_agreement","explicit_accuracy","wrong_unanimity"):
            for p in CARRIERS:
                vals=[delta(q,p,step,key) for q in rows]
                effects[f"{step}/{key}/{p}"]=estimate(vals,f"within|{step}|{key}|{p}")
                for ch in CHANNELS:
                    levels[f"{step}/{key}/{p}/{ch}"]=mean([get(q,p,ch,step,key) for q in rows])
            for ch in CHANNELS:
                direct[f"{step}/{key}/{ch}"]=estimate([get(q,"on",ch,step,key)-get(q,"off",ch,step,key)
                    for q in rows],f"simple|{step}|{key}|{ch}")
            for p1,p2 in (("on","off"),("native","on"),("native","off")):
                vals=[delta(q,p1,step,key)-delta(q,p2,step,key) for q in rows]
                interactions[f"{step}/{key}/{p1}-{p2}"]=estimate(vals,f"diff|{step}|{key}|{p1}|{p2}",(-2,2))
    primary=dict(interactions["2/agreement/on-off"])
    ds=[delta(q,"on",2,"agreement")-delta(q,"off",2,"agreement") for q in rows]
    primary["test"]=exact_signflip(ds)
    def bound(q,upper):
        signed=[("on","live",1),("on","independent",-1),("off","live",-1),("off","independent",1)]
        return sum(sg*get(q,p,ch,2,"agreement_upper" if (sg>0)==upper else "agreement") for p,ch,sg in signed)
    primary["realized_history_missing_label_bounds"]=[mean([bound(q,up) for q in rows]) for up in (False,True)]
    primary["interval_inside_reference_margin"]=primary["ci"][0]>-PRIMARY_MARGIN and primary["ci"][1]<PRIMARY_MARGIN
    sensitivity={name:estimate([v for q,v in zip(rows,ds) if q[name]],"complete/"+name,(-2,2))
                 for name in ("main_paths_complete","main_endpoints_complete")}
    return {"primary":primary,"interaction_contrasts":interactions,"within_peer_effects":effects,
            "direct_identity_differences":direct,"cell_means":levels,"complete_case_checks":sensitivity}


def render(res):
    def fm(r):
        if not r["n"]:return "无完整题"
        return f'{r["mean"]*100:+.2f} [{r["ci"][0]*100:+.2f}, {r["ci"][1]*100:+.2f}]'
    levels=res["cell_means"];eff=res["within_peer_effects"];d=res["primary"]
    lines=["# GLM 身份提示对照结果","",f'同一批 {d["n"]} 个原始 GLM 分歧开局，三位成员、两次更新。主检验按整题配对，每题先平均可控客户端的两次独立重复。下表为更新两次后的结果。区间为边际 95% 区间。',"",
           "| 客户端与提示 | 独立组两两一致率 | 同伴组两两一致率 | 同伴增量，百分点 |",
           "|---|---:|---:|---:|"]
    for p,name in (("on","OpenCode，加身份句"),("off","OpenCode，省略身份句"),("native","原版 Claude Code 自带身份句")):
        lines.append(f'| {name} | {levels[f"2/agreement/{p}/independent"]*100:.2f}% | '
                     f'{levels[f"2/agreement/{p}/live"]*100:.2f}% | {fm(eff[f"2/agreement/{p}"])} |')
    lines.extend(["",f'**唯一主要对比**为可控客户端内“有身份句的同伴增量”减“无身份句的同伴增量”，结果为 **{fm(d)} 个百分点**，双侧整题精确符号翻转 p={d["test"]["p"]:.5g}。',"",
                  f'原生参照与同样含身份句的 OpenCode 间，同伴增量差为 {fm(res["interaction_contrasts"]["2/agreement/native-on"])} 个百分点。这项比较涉及两个真实客户端的其余上下文差异。',"",
                  f'同一批 98 道题在原提交记录中的标签增量为 {res["historical_same_items"]["peer_increment"]*100:+.2f} 个百分点，仅用于说明历史背景。',
                  f'在完全相同的起点进行第一次更新时，对应身份交互为 {fm(res["interaction_contrasts"]["1/agreement/on-off"])} 个百分点。',
                  f'更新两次后的个人正确率交互为 {fm(res["interaction_contrasts"]["2/accuracy/on-off"])} 个百分点。',"",
                  f'保留已发生的历史、恢复明确答案文本时，两两一致率交互为 {fm(res["interaction_contrasts"]["2/explicit_agreement/on-off"])} 个百分点。',
                  f'四个主要分支的两次重复、两轮输出都有效的题共有 {res["complete_case_checks"]["main_paths_complete"]["n"]} 道，对应交互为 {fm(res["complete_case_checks"]["main_paths_complete"])} 个百分点。',
                  f'按已实现历史计算的保守缺失标签范围为 [{100*d["realized_history_missing_label_bounds"][0]:+.2f}, {100*d["realized_history_missing_label_bounds"][1]:+.2f}] 个百分点。',"",
                  "直接检验的是此语句在 OpenCode 可控上下文中的作用。原版 Claude Code 用于同期桥接。所有条件均从历史初答开始，初筛阶段对这条语句的反应不在本实验的估计范围内。"])
    lines.extend(["","输出状态按控制组分列。",""])
    for p in CARRIERS:lines.append("- "+p+"　"+"，".join(f"{k} {v}" for k,v in sorted(res["audit"]["quality"][p].items())))
    (EXPORT/"结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def analyze(phase):
    rec=read_db(phase);audit=wire_check(phase,rec)
    if phase=="pilot":return audit
    cases=read_cases()
    with zipfile.ZipFile(ARCHIVE) as z:
        keys=json.loads(z.read("experiments/aamas2027_v3/data/scoring.json"))
        eligible={c.id for c in cases}
        old={(r["question_id"],r["channel"]):float(r["agreement"]) for r in
             csv.DictReader(io.StringIO(z.read("results/aamas2027_v3/analysis/panels.csv").decode("utf-8-sig")))
             if r["profile"]=="glm_zai_agent" and r["question_id"] in eligible and r["step"]=="2"}
        historical={"n":len(eligible),"peer_increment":mean([old[c.id,"live"]-old[c.id,"independent"] for c in cases])}
    rows=[question_row(c,rec,keys[c.id]["answer"]) for c in cases]
    res={**grouped_results(rows),"complete":True,"audit":audit,"historical_same_items":historical,
         "freeze_utc":json.loads((OUT/"freeze.json").read_text(encoding="utf-8"))["utc"],
         "estimated_utc":now(),"direction":"(peer-independent | on) - (peer-independent | off)"}
    EXPORT.mkdir(parents=True,exist_ok=True);save(EXPORT/"analysis.json",res);save(EXPORT/"question_outcomes.json",rows)
    render(res)
    with (EXPORT/"contrasts.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["contrast","step","metric","arms","n","difference_pp","lower95_pp","upper95_pp"])
        for kind,group in (("peer_increment",res["within_peer_effects"]),("interaction",res["interaction_contrasts"]),
                           ("identity_within_channel",res["direct_identity_differences"])):
            for tag,v in group.items():
                t,name,arm=tag.split("/");w.writerow([kind,t,name,arm,v["n"],100*v["mean"],100*v["ci"][0],100*v["ci"][1]])
    export=EXPORT/"public_wire_and_answers.jsonl.gz"
    with export.with_suffix(".tmp").open("wb") as binary,gzip.GzipFile(filename="",mode="wb",fileobj=binary,mtime=0) as out:
        for job_id,r in sorted(rec.items()):
            d=r["result"];fields={k:d[k] for k in ("carrier","returned_model","request_id","finish","public_output","usage",
                       "upstream_requests","service_status","audit","recovery_requests_blocked","terminal_text_matches") if k in d}
            out.write((canonical({"id":job_id,"start":r["started"],"finish":r["finished"],"parsed":r["parsed"],**fields})+"\n").encode())
    export.with_suffix(".tmp").replace(export)
    products=["analysis.json","question_outcomes.json","结果.md","contrasts.csv",export.name]
    save(EXPORT/"verification.json",{"utc":now(),"slots":len(rec),"paired_wire_checks":audit["paired_wire_checks"],
          "outputs_sha256":{s:sha256((EXPORT/s).read_bytes()).hexdigest() for s in products}})
    return res


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("phase",choices=("pilot","formal"))
    phase=ap.parse_args().phase;print(analyze(phase).get("primary",{}))
