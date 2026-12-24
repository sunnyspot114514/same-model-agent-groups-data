"""Resumable DAG runner for pilots and formal experiments, with one writer per phase."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from hashlib import sha256
import heapq
import json
import os
from pathlib import Path
import sqlite3
import time

from filelock import FileLock

from .design import (ARCHIVE, DELIVERY, FIX, MODELS, RAW, ROOT, VERSION, canonical, digest,
                     flow, formal_units, parse, pilot_units, read_json)
from .transport import Routes, IDS, HOSTS, CAPS, CLI, now


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)


def source_hashes():
    here=Path(__file__).parent
    paths=[here/n for n in ("design.py","transport.py","run.py","analysis.py","protocol.md")]
    paths+=list(FIX.glob("*.json"))+[FIX/"prepare_cases.py",DELIVERY/"三模型补实验方案.md",
            ROOT/"scripts/aamas2027_setup/glm_gate_v3.py",ROOT/"scripts/aamas2027_setup/run_glm_calibration.py",
            ROOT/"scripts/aamas2027_setup/analyze_followup.py",ROOT/"scripts/aamas2027_setup/analyze_core.py",
            ROOT/"experiments/aamas2027_provider_pilot/run.py"]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}


def freeze():
    target=RAW/"freeze.json"
    cli_hash=sha256(CLI.read_bytes()).hexdigest()
    files=source_hashes()
    if target.exists():
        prior=read_json(target)
        if prior["source_sha256"]!=files or prior["cli_sha256"]!=cli_hash:
            raise RuntimeError("Frozen implementation differs. Inspect before scheduling further calls.")
        return prior
    pilot=read_json(RAW/"pilot"/"audit.json")
    assert pilot["complete"] and pilot["validated_slots"]==96 and pilot["route_checks_passed"]
    if (RAW/"formal"/"calls.sqlite").exists():
        raise RuntimeError("Cannot freeze after formal DB creation")
    data={"time_utc":now(),"design":VERSION,"source_sha256":files,"cli_sha256":cli_hash,
          "archive_sha256":sha256(ARCHIVE.read_bytes()).hexdigest(),"pilot_audit":pilot,
          "providers":IDS,"hosts":HOSTS,"caps":CAPS,"formal_slots":16140,
          "formal_observations_at_freeze":0,"registration":"local prospective freeze"}
    save(target,data)
    return data


class Store:
    def __init__(self,folder):
        self.pilot_v1=folder.name=="pilot"
        self.con=sqlite3.connect(folder/"calls.sqlite",timeout=30)
        self.con.row_factory=sqlite3.Row
        self.con.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS calls (
                id TEXT PRIMARY KEY, unit TEXT NOT NULL, provider TEXT NOT NULL, kind TEXT NOT NULL,
                schema TEXT NOT NULL, prompt_sha TEXT NOT NULL, messages TEXT NOT NULL, labels TEXT NOT NULL,
                state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, started TEXT, finished TEXT,
                result TEXT, parsed TEXT);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, at TEXT, id TEXT, provider TEXT, event TEXT, detail TEXT);
        """)
        self.cache={}
        # A dead process may have sent a request just before losing its response.
        # Preserve this uncertainty and never reissue that behavioral slot.
        for row in self.con.execute("SELECT id FROM calls WHERE state='inflight'").fetchall():
            empty={"status":"INTERRUPTED_UNKNOWN","answer":None,"reason":None,"plan":None}
            with self.con:
                self.con.execute("UPDATE calls SET state='done',finished=?,result=?,parsed=? WHERE id=?",
                      (now(),canonical({"service_status":"INTERRUPTED_UNKNOWN","finished_utc":now()}),canonical(empty),row["id"]))
        for row in self.con.execute("SELECT id,prompt_sha,parsed FROM calls WHERE state='done'"):
            self.cache[row["id"]]=(row["prompt_sha"],json.loads(row["parsed"]))

    def reserve(self,j):
        with self.con:
            row=self.con.execute("SELECT state,prompt_sha FROM calls WHERE id=?",(j.id,)).fetchone()
            if row:
                assert row["state"]=="deferred" and row["prompt_sha"]==j.prompt_sha,j.id
                self.con.execute("UPDATE calls SET state='inflight',attempts=attempts+1,started=? WHERE id=?",
                                 (now(),j.id))
            else:
                self.con.execute("""INSERT INTO calls(id,unit,provider,kind,schema,prompt_sha,messages,labels,
                        state,attempts,started) VALUES(?,?,?,?,?,?,?,?, 'inflight',1,?)""",
                        (j.id,j.unit,j.provider,j.kind,j.schema,j.prompt_sha,canonical(j.messages),canonical(j.labels),now()))

    def event(self,j,event,row):
        self.con.execute("INSERT INTO events(at,id,provider,event,detail) VALUES (?,?,?,?,?)",
                          (now(),j.id,j.provider,event,canonical(row)))

    def defer(self,j,row):
        with self.con:
            self.con.execute("UPDATE calls SET state='deferred' WHERE id=?",(j.id,))
            self.event(j,row["disposition"],row)

    def commit(self,j,response):
        result=parse(j,response.get("public_output"),response.get("finish"),response["service_status"],self.pilot_v1)
        with self.con:
            self.con.execute("UPDATE calls SET state='done',finished=?,result=?,parsed=? WHERE id=?",
                    (now(),canonical(response),canonical(result),j.id))
        self.cache[j.id]=(j.prompt_sha,result)
        return result

    def counts(self):
        return {r[0]:r[1] for r in self.con.execute("SELECT provider,COUNT(*) FROM calls WHERE state='done' GROUP BY provider")}


class Node:
    def __init__(self,u):
        self.unit=u
        self.gen=flow(u)
        self.rank=(int(u.family in ("team5","mixed")),digest(VERSION+"|order|"+u.id))
        self.jobs=[]
        self.pending=0


class Runner:
    def __init__(self,folder,units,limits,planned,phase):
        self.folder,self.phase,self.planned=folder,phase,planned
        self.limits=limits
        self.current_limits=dict(limits)
        self.store=Store(folder)
        self.routes=Routes()
        self.ready={m:[] for m in MODELS}
        self.busy=Counter()
        self.streak=Counter()
        self.transport_streak=Counter()
        self.cool={m:0. for m in MODELS}
        self.halted={}
        self.last_issue={}
        self.completed_units=0
        self.active={}
        self.last_publish=0.
        for u in units:
            self.advance(Node(u))

    def enqueue(self,n,j):
        heapq.heappush(self.ready[j.provider],(n.rank,digest(VERSION+"|call|"+j.id),j.id,n,j))

    def advance(self,n):
        while True:
            try:
                n.jobs=(n.gen.send([self.store.cache[j.id][1] for j in n.jobs]) if n.jobs else next(n.gen))
            except StopIteration:
                self.completed_units+=1
                return
            n.pending=0
            for j in n.jobs:
                cached=self.store.cache.get(j.id)
                if cached:
                    assert cached[0]==j.prompt_sha,f"Prompt mismatch for {j.id}"
                else:
                    self.enqueue(n,j)
                    n.pending+=1
            if n.pending:
                return

    def publish(self,state,force=False):
        if not force and time.monotonic()-self.last_publish<12:
            return
        counts=self.store.counts()
        n_done=sum(counts.values())
        parsed=Counter(v[1]["status"] for v in self.store.cache.values())
        status={"phase":self.phase,"updated_utc":now(),"pid":os.getpid(),"state":state,
                "committed":n_done,"planned":self.planned,"units_done":self.completed_units,
                "per_provider":counts,"quality":dict(parsed),"inflight":dict(self.busy),
                "ready":{m:len(q) for m,q in self.ready.items()},"halted":self.halted,"last_issue":self.last_issue,
                "operational_concurrency":self.current_limits,
                "cooldown_until_utc":{m:datetime.fromtimestamp(t,timezone.utc).isoformat() for m,t in self.cool.items() if t>time.time()}}
        save(self.folder/"status.json",status)
        self.last_publish=time.monotonic()

    def collect(self,future):
        node,j=self.active.pop(future)
        m=j.provider
        self.busy[m]-=1
        try:
            response=future.result()
        except Exception as exc:
            # The transport may already have received output. Keep this one slot
            # indeterminate and stop its route for inspection, while other routes drain.
            response={"disposition":"done","service_status":"TRANSPORT_UNKNOWN","error_class":type(exc).__name__,
                      "finished_utc":now(),"halt":True}
        if response["disposition"] in ("defer","stop"):
            self.store.defer(j,response)
            self.last_issue[m]={k:response.get(k) for k in ("http_status","code","detail","error_class")}
            if response["disposition"]=="stop":
                self.halted[m]=self.last_issue[m]
            else:
                self.streak[m]+=1
                if response.get("http_status")==429 or response.get("code") in (1002,1039):
                    self.current_limits[m]=max(1,self.current_limits[m]-1)
                wait_s=max(response.get("retry_after") or 0, min(300, 15*2**min(self.streak[m]-1,6)))
                self.cool[m]=max(self.cool[m],time.time()+wait_s)
            self.enqueue(node,j)
            return
        self.streak[m]=0
        result=self.store.commit(j,response)
        if response.get("halt"):
            self.halted[m]={"reason":response["service_status"],"job":j.id}
        if result["status"] in ("TRANSPORT_UNKNOWN","CLI_MISMATCH","INCOMPLETE"):
            self.transport_streak[m]+=1
            if self.transport_streak[m]>=5:
                self.halted[m]={"reason":"repeated incomplete transport or CLI outputs","job":j.id}
        else:
            self.transport_streak[m]=0
        node.pending-=1
        if node.pending==0:
            self.advance(node)

    def execute(self):
        self.publish("running",True)
        try:
            with ThreadPoolExecutor(max_workers=sum(self.limits.values())) as workers:
                while len(self.store.cache)<self.planned:
                    for m in MODELS:
                        if m in self.halted or time.time()<self.cool[m]:
                            continue
                        # A single probe reopens a provider after a rate-limit response.
                        limit=1 if self.streak[m] else self.current_limits[m]
                        while self.ready[m] and self.busy[m]<limit:
                            _,_,_,node,j=heapq.heappop(self.ready[m])
                            self.store.reserve(j)
                            f=workers.submit(self.routes.call,j)
                            self.active[f]=(node,j)
                            self.busy[m]+=1
                    self.publish("running")
                    if self.active:
                        done,_=wait(list(self.active),timeout=4,return_when=FIRST_COMPLETED)
                        for f in done:
                            self.collect(f)
                    elif any(self.ready[m] and m not in self.halted for m in MODELS):
                        time.sleep(2)
                    else:
                        self.publish("blocked",True)
                        return False
            self.publish("complete",True)
            return True
        finally:
            self.routes.close()
            self.store.con.close()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=["pilot","freeze","formal"])
    ap.add_argument("--deepseek",type=int,default=12)
    ap.add_argument("--glm",type=int,default=2)
    ap.add_argument("--minimax",type=int,default=4)
    args=ap.parse_args()
    if args.phase=="freeze":
        print(freeze()["time_utc"])
        return
    if args.phase=="formal":
        freeze()
    folder=RAW/args.phase
    folder.mkdir(parents=True,exist_ok=True)
    limits=dict(zip(MODELS,(args.deepseek,args.glm,args.minimax)))
    assert all(1<=v<=32 for v in limits.values())
    units=pilot_units() if args.phase=="pilot" else formal_units()
    planned=96 if args.phase=="pilot" else 16140
    with FileLock(str(folder/"worker.lock"),timeout=0):
        ok=Runner(folder,units,limits,planned,args.phase).execute()
        if not ok:
            raise SystemExit(2)
        from .analysis import analyze
        analyze(args.phase)


if __name__=="__main__":
    main()
