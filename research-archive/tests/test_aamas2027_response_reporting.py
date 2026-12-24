"""End-to-end offline check, with all simulated observations confined to pytest's tmp_path."""
import json
from unittest.mock import patch

from experiments.aamas2027_response import analysis, report
from experiments.aamas2027_response.design import PLAN_KEYS, canonical, digest, flow, formal_units, parse
from experiments.aamas2027_response.transport import IDS
from experiments.aamas2027_response.run import Store


def test_restart_preserves_answers_and_ambiguous_requests(tmp_path):
    # A known admission failure may be retried; an outstanding request might
    # already have produced a response when the process died.
    u=formal_units()[0]
    j1,j2,j3=next(flow(u))
    store=Store(tmp_path)
    store.reserve(j1)
    store.commit(j1,{"service_status":"OK","public_output":canonical({"answer":j1.labels[0],
                        "reason":"A public note."}),"finish":"stop"})
    store.reserve(j2)
    store.defer(j2,{"disposition":"defer","http_status":429})
    store.reserve(j3)
    store.con.close()
    resumed=Store(tmp_path)
    assert resumed.cache[j1.id][1]["answer"]==j1.labels[0]
    assert resumed.cache[j3.id][1]["status"]=="INTERRUPTED_UNKNOWN"
    assert j2.id not in resumed.cache
    resumed.reserve(j2)
    assert resumed.con.execute("SELECT attempts FROM calls WHERE id=?",(j2.id,)).fetchone()[0]==2
    resumed.con.close()


def test_end_to_end_synthetic_outputs(tmp_path):
    records={}
    for unit in formal_units():
        g=flow(unit)
        jobs=next(g)
        while True:
            answers=[]
            for j in jobs:
                index=int(digest("offline-fixture|"+j.id)[:12],16)
                v=j.labels[index%len(j.labels)]
                if j.schema=="initial":
                    output=canonical({"answer":v,"reason":"One brief public note."}) if index%17 else v
                elif j.schema=="plan":
                    output=canonical(dict(zip(PLAN_KEYS,[v,*[str((index>>i)%2) for i in range(4)]])))
                else:
                    output=canonical({"answer":v})
                    if index%73==0:output=canonical({"answer":v,"reason":"One extra field."})
                finish="length" if index%313==0 else "stop"
                parsed=parse(j,output,finish)
                answers.append(parsed)
                assert j.id not in records
                records[j.id]={"id":j.id,"provider":j.provider,"kind":j.kind,"schema":j.schema,
                      "messages":canonical(j.messages),"labels":canonical(j.labels),"prompt_sha":j.prompt_sha,
                      "result":{"returned_model":IDS[j.provider],"request_id":"SYNTHETIC-"+j.id,
                                "public_output":output,"finish":finish,"service_status":"OK","upstream_requests":1},
                      "parsed":parsed}
            try:jobs=g.send(answers)
            except StopIteration:break
    assert len(records)==16140
    root=tmp_path/"raw"
    out=tmp_path/"display"
    root.mkdir()
    (root/"freeze.json").write_text('{"time_utc":"offline-test"}',encoding="utf-8")
    with patch.object(analysis,"RAW",root),patch.object(report,"RAW",root),\
         patch.object(analysis,"DELIVERY",out),patch.object(report,"DELIVERY",out),\
         patch.object(analysis,"read_calls",return_value=records),patch.object(report,"read_calls",return_value=records):
        report1=analysis.analyze("formal")
        report.finalize()
    assert len(report1["primary"])==9
    final=out/"formal_results"
    summary=json.loads((final/"technical_verification.json").read_text(encoding="utf-8"))
    assert summary["independent_checks"]["matched_feedback_forks"]==300
    assert (final/"primary_effects.png").stat().st_size>1000
    assert (final/"完整结果说明.md").is_file()
