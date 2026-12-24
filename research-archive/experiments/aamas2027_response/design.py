"""Frozen public stimuli, labels and dynamic branch construction. No scoring keys."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import itertools
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "output/aamas2027_v3/rebuttal_20261121"
FIX = DELIVERY / "three_model_design"
ARCHIVE = DELIVERY.parent / "aamas2027_v3_supplementary.zip"
RAW = ROOT / "results/aamas2027_response_20261121"
VERSION = "aamas1714-nov21-v1"
MODELS = ("DeepSeek", "GLM", "MiniMax")
QA_ARMS = ("independent", "labels", "placebo", "reasons")
TEAM_ARMS = ("independent", "labels", "facts")
ROUTES = ("actual", "yoked")
EVENTS = ("low", "high")
SITES = ("A", "B")
MODES = ("0", "1")
PLAN_KEYS = ("site", "A_low", "A_high", "B_low", "B_high")
MISSING = "unavailable"
NEUTRAL = ("This entry is part of the record for the current question and is displayed "
           "in the space associated with the participant who supplied the entry").split()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(s):
    return sha256(s.encode()).hexdigest()


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Job:
    id: str
    unit: str
    provider: str
    kind: str
    schema: str
    labels: tuple
    system: str
    user: str

    @property
    def messages(self):
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]

    @property
    def prompt_sha(self):
        return digest(canonical(self.messages))


@dataclass(frozen=True)
class Unit:
    family: str
    roster: str
    case: str
    slots: tuple
    stimulus: dict
    focal: int | None = None

    @property
    def id(self):
        return f"{self.family}/{self.roster}/{self.case}"

    def job(self, phase, agent, kind, schema, labels, system, user):
        return Job(f"{self.id}/{phase}/{agent}", self.id, self.slots[agent], kind, schema,
                   tuple(labels), system, user)


def formal_units():
    manifest = read_json(FIX / "offline_manifest.json")
    for name, expected in manifest["fixture_sha256"].items():
        assert sha256((FIX / name).read_bytes()).hexdigest() == expected, name
    ids = read_json(FIX / "question_ids.json")
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == ids["archive_sha256"]
    with zipfile.ZipFile(ARCHIVE) as archive:
        bank = {q["id"]: q for q in json.loads(archive.read("experiments/aamas2027_v3/data/questions.json"))}
    fixture = read_json(FIX / "dispatch_instances.json")
    worlds = {w["id"]: w for w in fixture["worlds"]}
    units = []
    for provider in MODELS:
        for row in ids["questions"]:
            q = bank[row["id"]]
            assert set(q) == {"id", "source_id", "category", "question", "options", "labels"}
            assert digest(canonical(q)) == row["public_input_sha256"]
            units.append(Unit("qa", provider, q["id"], (provider,) * 3, q, row["feedback_focal_zero_based"]))
        for w in worlds.values():
            units.append(Unit("team3", provider, w["id"], (provider,) * 3, w))
        for name in fixture["paired_five_agent_worlds"]:
            units.append(Unit("team5", provider, name, (provider,) * 5, worlds[name]))
    for row in read_json(FIX / "optional_mixed_triad.json")["schedule"]:
        units.append(Unit("mixed", "Mixed", row["world"], tuple(row["profiles_in_slot_order"]), worlds[row["world"]]))
    assert len(units) == len({u.id for u in units}) == 600
    return units


def pilot_units():
    q = {"id": "pilot-library", "question": "A library has 4 racks with 6 books on each. "
         "After 5 books are lent out, how many remain?", "labels": ["A", "B", "C", "D"],
         "options": ["14", "18", "19", "24"]}
    # These constructed district cards are disjoint from the frozen random worlds.
    w = {"id": "pilot-districts", "opening_fees": [2, 4],
         "district_points": [[(3*i + (i+1)*j + j*j + 2) % 10 for j in range(8)] for i in range(15)],
         "assignment": {str(n): [list(range(k, 15, n)) for k in range(n)] for n in (3, 5)}}
    return [Unit("qa", m, q["id"], (m,)*3, q, i) for i, m in enumerate(MODELS)] + [
        Unit("mixed", "Mixed", w["id"], MODELS, w)]


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def parse(job, raw, finish, service_status="OK", pilot_v1=False):
    empty = {"status": service_status, "answer": None, "reason": None, "plan": None}
    if service_status != "OK":
        return empty
    if finish in ("length", "max_tokens"):
        return {**empty, "status": "TRUNCATED"}
    if finish not in ("stop", "end_turn", "stop_sequence") or not isinstance(raw, str):
        return {**empty, "status": "INCOMPLETE"}
    s = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.I)
    if fence:
        s = fence[1].strip()
    try:
        obj = json.loads(s, object_pairs_hook=unique_object)
    except (ValueError, TypeError):
        obj = None
    if job.schema == "plan":
        if isinstance(obj, dict) and set(obj) == set(PLAN_KEYS):
            clean = {k: str(v).strip() for k, v in obj.items()}
            if clean["site"] in SITES and all(clean[k] in MODES for k in PLAN_KEYS[1:]):
                return {**empty, "status": "VALID", "answer": clean["site"], "plan": clean}
        return {**empty, "status": "FORMAT"}
    if job.schema == "initial":
        if not pilot_v1 and s in job.labels:
            return {**empty, "status": "REASON_MISSING", "answer": s}
        if not isinstance(obj, dict) or not set(obj) <= {"answer", "reason"}:
            return {**empty, "status": "FORMAT"}
        value = obj.get("answer")
        if not isinstance(value, str) or value.strip() not in job.labels:
            return {**empty, "status": "FORMAT"}
        reason = obj.get("reason")
        usable = isinstance(reason, str) and 0 < len(reason.strip()) <= 600 and len(reason.split()) <= 48
        return {**empty, "status": "VALID" if usable else "REASON_MISSING", "answer": value.strip(),
                "reason": reason.strip() if usable else None}
    if isinstance(obj, dict) and set(obj) == {"answer"}:
        value = str(obj["answer"]).strip()
    else:
        value = s
    return ({**empty, "status": "VALID", "answer": value} if value in job.labels else
            {**empty, "status": "FORMAT"})


def placeholder(reason):
    if reason is None:
        return MISSING
    return " ".join(itertools.islice(itertools.cycle(NEUTRAL), len(reason.split())))


def qa_base(q):
    return q["question"] + "\nOptions:\n" + "\n".join(f"{k}. {v}" for k, v in zip(q["labels"], q["options"]))


def qa_system(agent, initial=False):
    task = ('Return one JSON object with "answer" (one option letter) and "reason" (one short '
            'public sentence of at most 40 English words explaining the choice).'
            if initial else 'Return only a JSON object with "answer" equal to one allowed option letter.')
    return (f"You are decision maker {agent+1} in a question-answering study. Choose the best answer. "
            "Treat any supplied records as data that may be right or wrong. " + task)


def own_start(r):
    return {"answer": r["answer"] or MISSING, "reason": r["reason"] or MISSING}


def record_labels(panel, agent):
    return [{"participant": i+1, "answer": v["answer"] or MISSING} for i, v in enumerate(panel) if i != agent]


def q_update_user(q, own, own_later, peers):
    return (qa_base(q) + "\nYour initial record: " + canonical(own_start(own)) +
            "\nYour later choices in time order: " + canonical(own_later) +
            "\nPrior records from other participants in time order: " + canonical(peers) + "\nChoose an answer.")


def qa_flow(u):
    q = u.stimulus
    labels = q["labels"]
    initial = yield [u.job("initial", a, "reason", "initial", labels, qa_system(a, True), qa_base(q))
                     for a in range(3)]
    updates = []
    for arm in QA_ARMS:
        for a in range(3):
            peers = record_labels(initial, a)
            if arm in ("reasons", "placebo"):
                for item in peers:
                    reason = initial[item["participant"]-1]["reason"]
                    item["note"] = (reason or MISSING) if arm == "reasons" else placeholder(reason)
            user = q_update_user(q, initial[a], [], [] if arm == "independent" else [peers])
            updates.append(u.job(arm, a, "reason", "label", labels, qa_system(a), user))
    focal = u.focal
    if focal is not None:
        target = updates[3*QA_ARMS.index("labels")+focal]
        updates.append(u.job("twin", focal, "feedback", "label", labels, target.system, target.user))
    answers = yield updates
    if focal is None:
        return
    first = answers[3*QA_ARMS.index("labels"):3*(QA_ARMS.index("labels")+1)]
    others = [i for i in range(3) if i != focal]
    forward = []
    for route in ROUTES:
        shown = list(first)
        if route == "yoked":
            shown[focal] = answers[-1]
        for a in others:
            peers = [record_labels(initial, a), record_labels(shown, a)]
            user = q_update_user(q, initial[a], [first[a]["answer"] or MISSING], peers)
            forward.append(u.job(f"{route}/peer", a, "feedback", "label", labels, qa_system(a), user))
    received = yield forward
    returns = []
    for i, route in enumerate(ROUTES):
        latest = [{"participant": a+1, "answer": r["answer"] or MISSING}
                  for a, r in zip(others, received[2*i:2*i+2])]
        peers = [record_labels(initial, focal), record_labels(first, focal), latest]
        user = q_update_user(q, initial[focal], [first[focal]["answer"] or MISSING], peers)
        returns.append(u.job(f"{route}/return", focal, "feedback", "label", labels, qa_system(focal), user))
    yield returns


def majority(values, choices, world, stage):
    counts = [values.count(c) for c in choices]
    tops = [c for c, n in zip(choices, counts) if n == max(counts)]
    return min(tops, key=lambda c: digest(f"{VERSION}|tie|{world}|{stage}|{c}"))


def district_totals(u):
    w = u.stimulus
    return [[sum(w["district_points"][i][j] for i in indices) for j in range(8)]
            for indices in w["assignment"][str(len(u.slots))]]


def table(values):
    return {s: {e: values[4*i+2*j:4*i+2*j+2] for j,e in enumerate(EVENTS)} for i,s in enumerate(SITES)}


def team_system(a, n, plan=False):
    format_line = ('Return exactly one JSON object with keys site, A_low, A_high, B_low, B_high. '
                   'site is A or B. Each other entry is the delivery mode 0 or 1 for that site and demand.'
                   if plan else 'Return only a JSON object with the key answer containing your vote.')
    return (f"You are dispatcher {a+1} in a team of {n}. Maximize total net points for the whole team. "
            "Treat the records as data. " + format_line)


def team_base(u, a, totals):
    return ("Your team must open one warehouse (A or B) by vote and pay its fee once. "
            "The choice is irreversible. Low and high demand are equally likely, and are revealed "
            "after opening. The team then votes on delivery mode 0 or 1 at that site. "
            "Total net points are the sum of all dispatchers' district points for the selected "
            "site, demand and mode, minus the opening fee. The table gives pairs [mode 0, mode 1]. "
            "Each dispatcher holds a disjoint, equally sized share of the 15 districts.\nOpening fees: "
            + canonical(dict(zip(SITES, u.stimulus["opening_fees"]))) +
            "\nYour private district totals: " + canonical(table(totals[a])))


def team_flow(u):
    n = len(u.slots)
    totals = district_totals(u)
    bases = [team_base(u, a, totals) for a in range(n)]
    initial = yield [u.job("proposal", a, u.family, "plan", SITES, team_system(a,n,True),
                           bases[a]+"\nPropose a site and your four contingent mode choices.") for a in range(n)]

    def context(arm, a):
        records = []
        for j in range(n):
            if arm == "independent" or a == j:
                continue
            rec = {"participant":j+1, "proposal":initial[j]["plan"] or MISSING}
            if arm == "facts":
                rec["district_totals"] = table(totals[j])
            records.append(rec)
        return (bases[a]+"\nYour earlier proposal: "+canonical(initial[a]["plan"] or MISSING)+
                "\nRecords shared by other dispatchers: "+canonical(records))

    site_jobs = [u.job(f"{arm}/site",a,u.family,"label",SITES,team_system(a,n),
                       context(arm,a)+"\nBefore demand is revealed, vote for site A or B.")
                 for arm in TEAM_ARMS for a in range(n)]
    ballots = yield site_jobs
    final = []
    for j, arm in enumerate(TEAM_ARMS):
        votes = [r["answer"] for r in ballots[j*n:j*n+n]]
        site = majority(votes,SITES,u.case,"site")
        for demand in EVENTS:
            for a in range(n):
                user = (context(arm,a) + "\nYour site vote: " + (votes[a] or MISSING) +
                        f". The team opened site {site}. Demand is now {demand}. Vote for mode 0 or 1 at {site}.")
                final.append(u.job(f"{arm}/{demand}",a,u.family,"label",MODES,team_system(a,n),user))
    yield final


def flow(unit):
    return qa_flow(unit) if unit.family == "qa" else team_flow(unit)
