"""Excluded 8K/32K transport stress comparison; no gold, no primary effects."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import dotenv_values
from experiments.aamas2027_provider_pilot.run import now, save, peak_cny, parse_answer
from experiments.aamas2027_v3.design import messages
from scripts.aamas2027_setup.nvidia_stream_probe import assemble

OUT = ROOT/'results/aamas2027_v3_token_cap_diagnostic'
BUDGET = 3.
lock = threading.Lock()
spent = reserved = 0.


def prepare():
    source = ROOT/'results/aamas2027_v3/deepseek_official/calls.sqlite'
    bad, calls, records_digest = set(), 0, hashlib.sha256()
    with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True) as db:
        for ident, raw in db.execute('SELECT id,record FROM calls ORDER BY id'):
            r = json.loads(raw); records_digest.update(raw.encode()); calls += 1
            assert r['channel'] == 'initial', 'Diagnostic starts before interventions'
            if r['parsed']['status'] == 'TRUNCATED': bad.add(r['question_id'])
    ids = sorted(bad, key=lambda s: hashlib.sha256(('cap-diagnostic-v1/'+s).encode()).hexdigest())[:4]
    questions = json.loads((ROOT/'experiments/aamas2027_v3/data/questions.json').read_text(encoding='utf-8'))
    selected = [next(q for q in questions if q['id'] == ident) for ident in ids]
    plan = {'created': now(), 'phase': 'excluded_transport_stress_diagnostic', 'model': 'deepseek-flash',
            'question_selection': 'Four hash-ordered questions with observed pretreatment truncation; deliberately adverse, not a representative failure-rate estimate',
            'question_ids': ids, 'caps': [8192,32768], 'draws_per_cap_question': 2,
            'unique_calls': 16, 'max_concurrency': 4, 'peak_cny_cap': BUDGET,
            'all_new_costs_count_toward_authorized_CNY120': True,
            'source_call_count': calls, 'source_records_digest': records_digest.hexdigest(),
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'no_replacement_of_original_failures': True, 'no_primary_effect_analysis': True,
            'no_gold_loaded': True, 'formal_protocol_unchanged': True,
            'request_changes_from_formal': 'max_tokens only; initial agent 0 and fixed question-specific scheduling',
            'retries': 0}
    path = OUT/'plan.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert all(old[k]==v for k,v in plan.items() if k!='created')
    else: save(path,plan)
    return selected


def call(q, cap, draw, key):
    global spent, reserved
    ident = f'{q["id"]}-cap{cap}-draw{draw}'
    destination = OUT/(ident+'.json')
    if destination.exists():
        r = json.loads(destination.read_text(encoding='utf-8'))
        with lock: spent += r['ledger_cny_upper']
        return r
    payload = {'model':'deepseek-flash','messages':messages(q,0,[]),'stream':True,
               'max_tokens':cap,'thinking':{'type':'enabled'},'reasoning_effort':'low','top_p':.95}
    estimate = (len(json.dumps(payload,ensure_ascii=False).encode())+4096)*2e-6+cap*8e-6
    with lock:
        assert spent+reserved+estimate <= BUDGET, 'Diagnostic cost ceiling'
        reserved += estimate
    r = {'id':ident,'phase':'excluded_transport_stress_diagnostic','question_id':q['id'],
         'cap':cap,'draw':draw,'request':payload,'started':now(),'events':[], 'stream_done':False}
    inflight = OUT/(ident+'.inflight')
    assert not inflight.exists(), 'Audit any interrupted billed call before resumption'
    save(inflight,{'id':ident,'started':r['started']})
    began = time.monotonic()
    try:
        with requests.post('https://api.deepseek.com/chat/completions',json=payload,
                headers={'Authorization':'Bearer '+key},stream=True,timeout=(15,600),allow_redirects=False) as response:
            r['http_status'] = response.status_code
            if response.status_code == 200:
                for raw in response.iter_lines(chunk_size=128):
                    if raw.startswith(b'data:'):
                        data = raw[5:].strip()
                        if data == b'[DONE]': r['stream_done']=True; break
                        r['events'].append(json.loads(data))
            else:
                r['error_type'] = 'HTTP_ERROR'
    except (requests.RequestException, ValueError) as exc:
        r['error_type'] = type(exc).__name__
    text,models,finish,usage = assemble(r['events'])
    valid_transport = r.get('http_status') == 200 and r['stream_done'] and not r.get('error_type') and models=={'deepseek-flash'}
    r.update(raw_output=text,finish_reason=finish,usage=usage,response_models=sorted(models),
             parsed=parse_answer(text,finish if valid_transport else None,q['labels']),
             elapsed_seconds=time.monotonic()-began,finished=now(),
             ledger_cny_upper=peak_cny(usage) if usage else estimate)
    assert key not in json.dumps(r)
    save(destination,r); inflight.unlink()
    with lock:
        reserved -= estimate; spent += r['ledger_cny_upper']
    print(json.dumps({k:r[k] for k in ('id','cap','finish_reason','parsed','elapsed_seconds','ledger_cny_upper')}),flush=True)
    return r


def main():
    questions = prepare(); key=dotenv_values(ROOT/'.env')['DEEPSEEK_API_KEY']
    jobs=[(q,cap,draw) for q in questions for draw in range(2) for cap in (8192,32768)]
    jobs.sort(key=lambda j: hashlib.sha256(f'cap-schedule/{j[0]["id"]}/{j[1]}/{j[2]}'.encode()).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [f.result() for f in as_completed([pool.submit(call,*j,key) for j in jobs])]
    summary={'completed':len(records),'ledger_cny_upper':sum(r['ledger_cny_upper'] for r in records),
             'groups':{str(cap):dict(Counter(r['parsed']['status'] for r in records if r['cap']==cap)) for cap in (8192,32768)},
             'gold_loaded':False,'primary_effects_inspected':False,'timestamp':now()}
    save(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
