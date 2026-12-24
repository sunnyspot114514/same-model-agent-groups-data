"""Independent checks and export of the completed research results. Makes no model calls."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import statistics

import numpy as np
from .analysis import ci_summary, read_calls, save
from .design import (DELIVERY, FIX, RAW, MODELS, QA_ARMS, TEAM_ARMS, ROUTES, EVENTS, SITES, MODES,
                     canonical, formal_units, majority, read_json, unique_object)


def csvfile(path, rows):
    if not rows: return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fields_in(message, prefix):
    lines=[s[len(prefix):] for s in message.splitlines() if s.startswith(prefix)]
    assert len(lines)==1,prefix
    return json.loads(lines[0])


def msg(records, job_id):
    return json.loads(records[job_id]["messages"])[1]["content"]


def check_paths(questions, worlds, records):
    counts=Counter()
    for q in questions:
        uid=f'qa/{q["model"]}/{q["question"]}'
        for a in range(3):
            arm_text={arm:msg(records,f"{uid}/{arm}/{a}") for arm in QA_ARMS}
            own=[fields_in(t,"Your initial record: ") for t in arm_text.values()]
            assert len({canonical(x) for x in own})==1
            shared={k:fields_in(v,"Prior records from other participants in time order: ") for k,v in arm_text.items()}
            assert shared["independent"]==[]
            refs=shared["labels"][0]
            for arm in ("placebo","reasons"):
                assert refs==[{k:v for k,v in j.items() if k!="note"} for j in shared[arm][0]]
            assert [len(i["note"].split()) for i in shared["placebo"][0]]==[
                    len(i["note"].split()) for i in shared["reasons"][0]]
            counts["qa_paired_four_arm_inputs"]+=1
        if "feedback" not in q:continue
        f=q["feedback"]
        a=f["slot"]
        assert msg(records,f"{uid}/twin/{a}")==msg(records,f"{uid}/labels/{a}")
        others=[b for b in range(3) if b!=a]
        for b in others:
            texts=[msg(records,f"{uid}/{route}/peer/{b}") for route in ROUTES]
            hs=[fields_in(t,"Prior records from other participants in time order: ") for t in texts]
            assert hs[0][0]==hs[1][0]
            for left,right in zip(hs[0][1],hs[1][1]):
                if left["participant"]==a+1:
                    assert left["answer"]==(f["target"] or "unavailable")
                    assert right["answer"]==(f["twin"] or "unavailable")
                else:assert left==right
            assert [s for s in texts[0].splitlines() if not s.startswith("Prior records from")] == [
                   s for s in texts[1].splitlines() if not s.startswith("Prior records from")]
        returns=[msg(records,f"{uid}/{route}/return/{a}") for route in ROUTES]
        logs=[fields_in(t,"Prior records from other participants in time order: ") for t in returns]
        assert logs[0][:-1]==logs[1][:-1]
        assert [s for s in returns[0].splitlines() if not s.startswith("Prior records from")] == [
               s for s in returns[1].splitlines() if not s.startswith("Prior records from")]
        for route,history in zip(ROUTES,logs):
            assert [i["answer"] for i in history[-1]]==[v or "unavailable" for v in f[route]["peer_replies"]]
        counts["matched_feedback_forks"]+=1
    public=read_json(FIX/"dispatch_instances.json")
    original={w["id"]:w for w in public["worlds"]}
    for w in worlds:
        case=original[w["world"]]
        uid=f'{w["family"]}/{w["roster"]}/{w["world"]}'
        n=5 if w["family"]=="team5" else 3
        for slot,indices in enumerate(case["assignment"][str(n)]):
            own=[sum(case["district_points"][i][cell] for i in indices) for cell in range(8)]
            def flatten(tab):
                return [v for site in SITES for event in EVENTS for v in tab[site][event]]
            for arm in TEAM_ARMS:
                body=msg(records,f"{uid}/{arm}/site/{slot}")
                assert flatten(fields_in(body,"Your private district totals: "))==own
                notes=fields_in(body,"Records shared by other dispatchers: ")
                if arm=="independent":assert not notes
                else:
                    assert [p["participant"] for p in notes]==[i+1 for i in range(n) if i!=slot]
                if arm=="facts":
                    sum_all=own.copy()
                    for note in notes:
                        tt=flatten(note["district_totals"])
                        sum_all=[i+j for i,j in zip(sum_all,tt)]
                    assert sum_all==[sum(card[i] for card in case["district_points"]) for i in range(8)]
                elif notes:assert all("district_totals" not in x for x in notes)
        for arm,r in w["arms"].items():
            s=SITES.index(r["site"])
            expected=sum(sum(card[4*s+2*e+int(r["modes"][e])] for card in case["district_points"])
                         for e in (0,1))/2-case["opening_fees"][s]
            assert expected==r["payoff"]
            for event in EVENTS:
                for a in range(n):
                    text=msg(records,f"{uid}/{arm}/{event}/{a}")
                    assert (f'The team opened site {r["site"]}. Demand is now {event}.' in text)
        counts["world_roster_cases_scored_from_district_cards"]+=1
    assert dict(counts)=={"qa_paired_four_arm_inputs":1080,"matched_feedback_forks":300,
                          "world_roster_cases_scored_from_district_cards":240}
    return dict(counts)


def endpoint_recovery(row, allowed, normalize_aliases=False):
    p=row["parsed"]
    if p["answer"] is not None or p["status"]!="FORMAT":return p["answer"]
    d=row["result"]
    text=d.get("public_output") or ""
    if d["service_status"]!="OK" or d.get("finish") not in ("stop","end_turn","stop_sequence"):
        return None
    if normalize_aliases:
        try:
            obj=json.loads(text.strip(),object_pairs_hook=unique_object)
        except (ValueError,TypeError):
            obj=None
        if isinstance(obj,dict) and set(obj) in ({"answer"},{"answer","reason"}):
            value=str(obj["answer"]).strip()
            if set(allowed)==set(MODES):
                marker=re.fullmatch(r"(?:delivery\s+)?mode\s+([01])",value,re.I)
                if marker:value=marker[1]
            if set(allowed)==set(SITES):
                marker=re.fullmatch(r"(?:warehouse|site)\s+([AB])",value,re.I)
                if marker:value=marker[1].upper()
            reason=obj.get("reason","")
            if value in allowed and isinstance(reason,str):
                explicit=re.findall(r"(?i)\b(?:final answer|answer is)\s*[:=]?\s*\(?([a-z0-9])\)?\b",reason)
                if all(v.upper()==value for v in explicit):return value
    # One explicit single-key JSON answer at an outer boundary. Conflicting explicit
    # JSON answer objects or explicit final-answer markers disqualify the recovery.
    pattern=r'\{\s*"answer"\s*:\s*"([A-Z0-9])"\s*\}'
    matches=list(re.finditer(pattern,text))
    if len(matches)!=1 or matches[0][1] not in allowed:return None
    m=matches[0]
    stripped_before=text[:m.start()].strip().lower()
    stripped_after=text[m.end():].strip().lower()
    if stripped_before not in ("","```","```json") and stripped_after not in ("","```"):return None
    markers=re.findall(r'(?i)\b(?:final answer|answer is)\s*[:=]?\s*\(?([a-z0-9])\)?\b',text)
    return m[1] if all(k.upper()==m[1] for k in markers) else None


def sensitivity(questions, worlds, records, normalize_aliases=False):
    recovered=Counter()
    qvals=defaultdict(list)
    fvals=defaultdict(list)
    wvals=defaultdict(list)
    worldmap={s["id"]:s for s in read_json(FIX/"dispatch_scoring_offline.json")}
    def get(id):
        r=records[id]
        ans=endpoint_recovery(r,json.loads(r["labels"]),normalize_aliases)
        if ans is not None and r["parsed"]["answer"] is None:
            recovered[(r["provider"],r["kind"])]+=1
        return ans
    for q in questions:
        m=q["model"]
        uid=f'qa/{m}/{q["question"]}'
        diff=sum((get(f"{uid}/reasons/{a}")==q["gold"])-(get(f"{uid}/labels/{a}")==q["gold"]) for a in range(3))/3
        qvals[m].append(diff)
        if "feedback" in q:
            f=q["feedback"];a=f["slot"]
            ends=[get(f"{uid}/{path}/return/{a}") for path in ROUTES]
            fvals[m].append(int(f["target"] is not None and ends[0]==f["target"])-int(f["target"] is not None and ends[1]==f["target"]))
    for w in worlds:
        if w["family"]!="team3":continue
        m=w["roster"];name=w["world"];uid=f'team3/{m}/{name}'
        scores=worldmap[name]["all_policy_payoffs"]
        pay=[]
        for arm in ("facts","labels"):
            s=w["arms"][arm]["site"]
            modes=[majority([get(f"{uid}/{arm}/{e}/{a}") for a in range(3)],MODES,name,f"mode/{s}/{e}") for e in EVENTS]
            pay.append(scores[str(SITES.index(s))+"".join(modes)])
        wvals[m].append(pay[0]-pay[1])
    return {"status":"additional technical sensitivity on realized histories, no new primary tests",
            "rescued_among_endpoints_examined":{"/".join(k):v for k,v in recovered.items()},
            "means":{m:{"public_reason":float(np.mean(qvals[m])),"return_path":float(np.mean(fvals[m])),
                        "team_payoff":float(np.mean(wvals[m]))} for m in MODELS}}


def finalize():
    folder=DELIVERY/"formal_results"
    data=read_json(folder/"analysis.json")
    records=read_calls("formal")
    questions=read_json(folder/"question_outcomes.json")
    worlds=read_json(folder/"world_outcomes.json")
    assert data["complete"] and len(records)==16140 and len(questions)==360 and len(worlds)==240
    assert len(data["primary"])==9
    health=data["audit"]
    checks=check_paths(questions,worlds,records)
    technical=sensitivity(questions,worlds,records)
    technical["additional_explicit_field_and_mode_alias_check"]=sensitivity(questions,worlds,records,True)
    technical["independent_checks"]=checks
    extra=defaultdict(dict)
    timings=defaultdict(list)
    for row in records.values():
        d=row["result"]
        if "elapsed_s" in d:timings[row["provider"]].append(d["elapsed_s"])
    for m,vals in timings.items():
        extra[m]={"n":len(vals),"elapsed_median_s":statistics.median(vals),"elapsed_p90_s":float(np.quantile(vals,.9)),
                  "quality":health["quality"][m],"usage":health["usage"][m]}
    technical["providers"]=dict(extra)
    save(folder/"technical_verification.json",technical)
    prows=[]
    for r in data["primary"]:
        unit="net points" if r["experiment"]=="team_payoff" else "percentage points"
        scale=1 if unit=="net points" else 100
        prows.append({"model":r["model"],"experiment":r["experiment"],"outcome":r["outcome"],"n":r["n"],
                      "estimate":r["mean"]*scale,"lower95":r["ci"][0]*scale,"upper95":r["ci"][1]*scale,
                      "unit":unit,"p_raw":r["p"],"p_holm9":r["p_holm"]})
    csvfile(folder/"primary.csv",prows)
    csvfile(folder/"consensus_acceptance.csv",[
        {"model":m,"arm":arm,**data["cells"][m][arm]} for m in MODELS for arm in ("initial",*QA_ARMS)])
    csvfile(folder/"secondary_roster_size.csv",[
        {"contrast":k,"n":r["n"],"estimate":r["mean"],"lower95":r["ci"][0],"upper95":r["ci"][1]}
        for k,r in data["secondary_extensions"].items()])
    from .presentation import outputs
    outputs(folder,data,technical,questions,worlds,prows)
    # Select public fields explicitly. Authentication, hidden reasoning streams,
    # and local application configuration have no place in the exported decisions.
    export=folder/"public_decision_records.jsonl.gz"
    with export.with_suffix(".tmp").open("wb") as binary:
        with gzip.GzipFile(filename="",mode="wb",fileobj=binary,mtime=0) as stream:
            for slot in sorted(records):
                row=records[slot];res=row["result"]
                public={"id":slot,"provider":row["provider"],"kind":row["kind"],"schema":row["schema"],
                    "messages":json.loads(row["messages"]),"prompt_sha256":row["prompt_sha"],"parsed":row["parsed"]}
                public.update({k:row[k] for k in ("attempts","started","finished") if k in row})
                public.update({k:res[k] for k in ("returned_model","requested_model","request_id","public_output",
                    "service_status","finish","usage","elapsed_s","upstream_requests","agent_turns",
                    "recovery_requests_blocked") if k in res})
                stream.write((canonical(public)+"\n").encode("utf-8"))
    export.with_suffix(".tmp").replace(export)
    frozen=read_json(RAW/"freeze.json")
    checksums={}
    for path in sorted(folder.iterdir()):
        if path.suffix in (".csv",".json",".md",".png",".gz") and path.name!="output_manifest.json":
            checksums[path.name]=sha256(path.read_bytes()).hexdigest()
    save(folder/"output_manifest.json",{"local_preanalysis_freeze_utc":frozen["time_utc"],
            "formal_slots":len(records),"supplementary_diagnostics_created_utc":technical_note_time(),
            "files":checksums,"all_paths_validated":checks})
    return data


def technical_note_time():
    path=RAW/"secondary_reporting_note.json"
    return read_json(path)["time_utc"] if path.exists() else None


if __name__=="__main__":
    finalize()
