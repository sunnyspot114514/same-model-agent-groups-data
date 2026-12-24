import copy
import itertools
import json
import sqlite3
from unittest.mock import patch
from pathlib import Path
import pytest

from experiments.aamas2027_identity.design import (IDENTITY, CARRIERS, REPEATS, CHANNELS, ARCHIVE_SHA,
                                                  make_job, pilot_case, study_system, flow, schedules)
from experiments.aamas2027_response.design import canonical, digest
from experiments.aamas2027_identity.route import oc_audit
from experiments.aamas2027_identity.analysis import exact_signflip, question_row, grouped_results
from experiments.aamas2027_identity.run import parsed


def test_model_receipt_diff_is_single_sentence_and_no_other_fields():
    c=pilot_case()
    on,off=(make_job(c,p,"live",0,1,0,[c.initial]) for p in ("on","off"))
    def wire(j):
        return {"model":"glm-5.3-flash","max_tokens":8192,"thinking":{"type":"adaptive"},
                "output_config":{"effort":"low"},"stream":True,
                "system":[{"type":"text","text":study_system(j),"cache_control":{"type":"ephemeral"}}],
                "messages":[{"role":"user","content":[{"type":"text","text":j.user.replace("\n","\r\n"),
                                                       "cache_control":{"type":"ephemeral"}}]}]}
    a,b=wire(on),wire(off);saved=copy.deepcopy(a)
    assert oc_audit(a,on)["without_treatment_sha256"]==oc_audit(b,off)["without_treatment_sha256"]
    assert a==saved
    b["messages"][0]["content"][0]["text"]+="unassigned context"
    with pytest.raises(AssertionError):oc_audit(b,off)


def test_question_is_the_unit_and_repeats_do_not_double_n():
    c=pilot_case();records={}
    for p in CARRIERS:
        for rep,arm,step,agent in itertools.product(range(REPEATS[p]),CHANNELS,(1,2),range(3)):
            j=make_job(c,p,arm,rep,step,agent,[c.initial]*step)
            if arm=="independent":vals=("A","B","C")
            elif p=="on" and rep==0:vals=("A","A","A")
            else:vals=("A","A","B")
            d={"service_status":"OK","finish":"end_turn","public_output":vals[agent]}
            records[j.id]={"result":d,"parsed":parsed(j,d)}
    q=question_row(c,records,"C")
    res=grouped_results([q]*3)
    assert res["primary"]["n"]==3
    assert res["primary"]["mean"]==pytest.approx(1/3)
    assert res["primary"]["realized_history_missing_label_bounds"]==pytest.approx([1/3,1/3])
    assert exact_signflip([1/6]*4)["p"]==.125


def test_full_reporting_with_isolated_synthetic_records(tmp_path):
    from experiments.aamas2027_identity import analysis, report
    raw=tmp_path/"raw";out=tmp_path/"display";(raw/"formal").mkdir(parents=True)
    (raw/"freeze.json").write_text(json.dumps({"utc":"SYNTHETIC","archive_sha256":ARCHIVE_SHA,"files":{}}),encoding="utf-8")
    with sqlite3.connect(raw/"formal/calls.sqlite") as db:
        db.execute('''create table calls(id text primary key, provider text, kind text, schema text,
                      prompt_sha text,messages text,labels text,state text,started text,finished text,parsed text,result text)''')
        for c,rep,ps in schedules(False):
            g=flow(c,rep,ps);batch=next(g)
            while True:
                ans=[]
                for j in batch:
                    sysmsg=study_system(j)
                    req={"model":"glm-5.3-flash","max_tokens":8192,"thinking":{"type":"adaptive"},
                         "output_config":{"effort":"low"},"stream":True,"system":[{"type":"text","text":sysmsg}],
                         "messages":[{"role":"user","content":[{"type":"text","text":j.user}]}]}
                    if j.kind=="native":
                        req["system"]=[{"type":"text","text":x} for x in
                                       ("x-anthropic-billing-header: cc_version=2.1.284.abc; cc_entrypoint=sdk-cli;",IDENTITY,j.system)]
                        req["messages"]=[{"role":"system","content":[{"type":"text","text":"Today's date is 2026-11-22."}]},
                                         {"role":"user","content":j.user}]
                        receipt={"forwarded_body":req,"wire_canonical_sha256":digest(canonical(req)),"verified_role_sentence_count":1}
                    else:receipt=oc_audit(req,j)
                    i=int(digest("SIMULATION-ONLY-"+j.id)[:12],16)
                    response={"service_status":"OK","returned_model":"glm-5.3-flash","upstream_requests":1,
                              "request_id":"SYNTHETIC-"+j.id,"terminal_text_matches":True,"audit":receipt,
                              "public_output":j.labels[i%len(j.labels)],"finish":"max_tokens" if i%311==0 else "end_turn"}
                    val=parsed(j,response);ans.append(val)
                    db.execute("insert into calls values(?,?,?,?,?,?,?,?,?,?,?,?)",(j.id,"GLM",j.kind,"label",j.prompt_sha,
                        canonical(j.messages),canonical(j.labels),"done","SYNTHETIC","SYNTHETIC",canonical(val),canonical(response)))
                try:batch=g.send(ans)
                except StopIteration:break
    with patch.object(analysis,"OUT",raw),patch.object(analysis,"EXPORT",out),patch.object(report,"OUT",raw),patch.object(report,"EXPORT",out):
        res=analysis.analyze("formal");report.verify_and_explain()
    check=json.loads((out/"independent_check.json").read_text(encoding="utf-8"))
    assert check["slots"]==5880 and check["first_update_pairs_verified"]==1176 and check["cases"]==98
    assert check["independent_exact_p"]==res["primary"]["test"]["p"]
