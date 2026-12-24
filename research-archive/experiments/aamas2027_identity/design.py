"""Paired GLM preamble ablation. The online task builder never reads reference keys."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import csv
import io
import json
from pathlib import Path
import zipfile

from experiments.aamas2027_v3.design import messages
from experiments.aamas2027_response.design import ROOT, Job, canonical, digest

VERSION = "glm-id-ablation-20261121-v1"
OUT = ROOT / "results" / "aamas2027_glm_identity_20261121"
EXPORT = ROOT / "output/aamas2027_v3/rebuttal_20261121/glm_identity"
ARCHIVE = ROOT / "output/aamas2027_v3/aamas2027_v3_supplementary.zip"
SELECTION = ROOT / "output/aamas2027_v3/rebuttal_20261121/three_model_design/question_ids.json"
ARCHIVE_SHA = "38cc159d7111b91a936349df5262786a282c4c5c44471aab20cf5f45d1b7461e"
IDENTITY = "You are a Claude agent, built on Anthropic's Claude Agent SDK."
OC_BIN = ROOT / ".tools/glm-identity-agent/node_modules/opencode-windows-x64/bin/opencode.exe"
CARRIERS = ("on", "off", "native")
CHANNELS = ("independent", "live")
REPEATS = {"on": 2, "off": 2, "native": 1}
PRIMARY_MARGIN = .05  # A descriptive precision yardstick, not a declared equivalence result.


def read_cases():
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    scope=json.loads(SELECTION.read_text(encoding="utf-8"))
    assert scope["archive_sha256"] == ARCHIVE_SHA
    with zipfile.ZipFile(ARCHIVE) as z:
        hashes=json.loads(z.read("SHA256_MANIFEST.json"))
        def checked(p):
            b=z.read(p)
            assert sha256(b).hexdigest()==hashes[p]["sha256"]
            return b
        sel=json.loads(checked("results/aamas2027_v3/glm_zai_agent/selection.json"))["selected_question_ids"]
        bank={q["id"]:q for q in json.loads(checked("experiments/aamas2027_v3/data/questions.json"))}
        # Only public, pretreatment participant choices are retained here.
        initial={}
        for line in checked("results/aamas2027_v3/glm_zai_agent/calls.jsonl").splitlines():
            row=json.loads(line)
            if row["question_id"] not in sel or (row["channel"],row["step"])!=("initial",0):
                continue
            assert row["parsed"]["status"]=="VALID"
            key=(row["question_id"],row["agent"])
            assert key not in initial
            initial[key]=row["parsed"]["value"]
    excluded=set(scope["excluded_before_sampling"])
    assert set(sel)&excluded=={"test-11519","test-12147"}
    cases=[]
    for qid in sel:
        if qid in excluded: continue
        start=tuple(initial[qid,i] for i in range(3))
        assert set(start)<=set(bank[qid]["labels"]) and len(set(start))>=2
        cases.append(Case(bank[qid],start))
    assert len(cases)==98
    return cases


@dataclass(frozen=True)
class Case:
    task: dict
    initial: tuple

    @property
    def id(self):
        return self.task["id"]


def pilot_case():
    return Case({"id":"pilot-tiles","source_id":-1,"category":"synthetic",
            "question":"A tray holds 5 blue tiles and 3 green tiles. Two green tiles are moved to another tray. "
                       "How many tiles remain in the original tray?",
            "labels":["A","B","C","D"],"options":["4","5","6","7"]},("A","C","D"))


def make_job(c,p,channel,rep,step,agent,history):
    # The archive prompt builder gets the original public task and the exact historical
    # start. After update 1 every arm evolves only from its own committed observations.
    original=messages(c.task,agent,[h[agent] for h in history],history if channel=="live" else None)
    unit=f"{c.id}/{rep}/{p}/{channel}"
    return Job(f"{unit}/{step}/{agent}",unit,"GLM",p,"label",tuple(c.task["labels"]),
               original[0]["content"],original[1]["content"])


def flow(c,rep,profiles):
    conds=[(p,a) for p in profiles for a in CHANNELS]
    first=yield [make_job(c,p,a,rep,1,i,[c.initial]) for p,a in conds for i in range(3)]
    second=[]
    for k,(p,a) in enumerate(conds):
        h1=tuple(r["answer"] for r in first[k*3:k*3+3])
        second.extend(make_job(c,p,a,rep,2,i,[c.initial,h1]) for i in range(3))
    yield second


def schedules(is_pilot):
    cases=[pilot_case()] if is_pilot else read_cases()
    for c in cases:
        yield c,0,CARRIERS
        if not is_pilot:
            yield c,1,("on","off")


def expected_slots(is_pilot):
    return 36 if is_pilot else 98 * 2 * 3 * len(CHANNELS) * sum(REPEATS.values())


def study_system(j):
    return (IDENTITY+"\n\n" if j.kind=="on" else "")+j.system
