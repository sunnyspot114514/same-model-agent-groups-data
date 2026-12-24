"""Resume a single approved GLM route, using the already validated SQLite collection engine."""
import argparse
from collections import Counter
from hashlib import sha256
import heapq
import json
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock
from experiments.aamas2027_response.run import Runner, Store, save
from experiments.aamas2027_response.design import canonical,digest
from experiments.aamas2027_response.transport import now
from experiments.aamas2027_provider_pilot.run import CLI, parse_answer
from .design import ROOT, OUT, SELECTION, ARCHIVE_SHA, OC_BIN, CARRIERS, REPEATS, VERSION, flow, schedules, expected_slots, read_cases
from .route import StudyRoute


def parsed(j,response):
    status=response["service_status"]
    value=None
    if status=="OK":
        r=parse_answer(response.get("public_output"),response.get("finish"),j.labels)
        status,value=r["status"],r["value"]
    return {"status":status,"answer":value,"reason":None,"plan":None}


class IdentityStore(Store):
    def commit(self,j,response):
        result=parsed(j,response)
        with self.con:
            self.con.execute("UPDATE calls SET state='done',finished=?,result=?,parsed=? WHERE id=?",
                             (now(),canonical(response),canonical(result),j.id))
        self.cache[j.id]=(j.prompt_sha,result)
        return result


class IdentityRunner(Runner):
    def __init__(self,folder,is_pilot,concurrency):
        self.folder=folder;self.phase=folder.name;self.planned=expected_slots(is_pilot)
        self.limits={"DeepSeek":0,"MiniMax":0,"GLM":concurrency}
        self.current_limits=dict(self.limits)
        self.store=IdentityStore(folder);self.routes=StudyRoute()
        self.ready={m:[] for m in self.limits};self.busy=Counter();self.streak=Counter()
        self.transport_streak=Counter();self.cool={m:0. for m in self.limits}
        self.halted={};self.last_issue={};self.completed_units=0;self.active={};self.last_publish=0.
        for c,rep,profiles in schedules(is_pilot):
            self.advance(SimpleNamespace(gen=flow(c,rep,profiles),rank=digest(VERSION+f"/{c.id}/{rep}"),
                                         jobs=[],pending=0))

    def enqueue(self,node,j):
        q,rep,p,channel,step,slot=j.id.split("/")
        # Schedule the three conditions for a given item/round/channel/slot contiguously
        # in a fixed, independently shuffled order. Other ready blocks can fill free workers.
        pair=digest(VERSION+f"/pair/{q}/{rep}/{channel}/{step}/{slot}")
        order=digest(VERSION+"/treatment-order/"+j.id)+j.id
        heapq.heappush(self.ready["GLM"],(node.rank,pair,order,node,j))


def hashes():
    here=Path(__file__).parent
    paths=[here/n for n in ("design.py","route.py","run.py","analysis.py","protocol.md","study_system.mjs")]
    paths+=[ROOT/p for p in ("experiments/aamas2027_response/transport.py","experiments/aamas2027_response/run.py",
           "experiments/aamas2027_response/design.py","experiments/aamas2027_v3/design.py",
           "experiments/aamas2027_provider_pilot/run.py","experiments/aamas2027_v2/design.py",
           "scripts/aamas2027_setup/glm_gate_v3.py","scripts/aamas2027_setup/run_glm_calibration.py",
           ".tools/glm-identity-agent/package-lock.json","scripts/aamas2027_setup/analyze_followup.py",
           "scripts/aamas2027_setup/answer_format_audit_v3.py")]
    return {x.relative_to(ROOT).as_posix():sha256(x.read_bytes()).hexdigest() for x in paths+[SELECTION,CLI,OC_BIN]}


def freeze():
    path=OUT/"freeze.json";sh=hashes();cases=read_cases()
    inputs=[{"id":c.id,"public_input_sha":digest(canonical(c.task)),"initial":list(c.initial)} for c in cases]
    if path.exists():
        prev=json.loads(path.read_text(encoding="utf-8"))
        assert prev["files"]==sh and prev["inputs"]==inputs,"Frozen study differs"
        return prev
    assert not (OUT/"formal/calls.sqlite").exists()
    pre=json.loads((OUT/"pilot/audit.json").read_text(encoding="utf-8"))
    assert pre["slots"]==36 and pre["wire_checks_passed"] and pre["missing_audits"]==0
    res={"utc":now(),"kind":"prospective local freeze","n":len(inputs),"formal_slots_before_freeze":0,
         "planned_slots":expected_slots(False),"archive_sha256":ARCHIVE_SHA,"profiles":REPEATS,
         "inputs":inputs,"files":sh,"pilot":pre}
    save(path,res)
    return res


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("pilot","freeze","formal"));ap.add_argument("--parallel",type=int,default=4)
    args=ap.parse_args()
    assert 1<=args.parallel<=8
    if args.phase=="freeze":print(freeze()["utc"]);return
    if args.phase=="formal":freeze()
    folder=OUT/args.phase;folder.mkdir(exist_ok=True,parents=True)
    with FileLock(str(folder/"worker.lock"),timeout=0):
        runner=IdentityRunner(folder,args.phase=="pilot",args.parallel)
        ok=runner.execute()
        if not ok:raise SystemExit(2)
        from .analysis import analyze
        analyze(args.phase)


if __name__=="__main__":main()
