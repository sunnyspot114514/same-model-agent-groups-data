"""Fixed three-provider calibration, isolated sessions, auditable budget and resume."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time

from dotenv import dotenv_values
import requests
from experiments.aamas2027.run import Store
from experiments.aamas2027_v2.design import benchmark_messages, parse_output
from scripts.aamas2027_setup.nvidia_stream_probe import assemble

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUT = ROOT / 'results/aamas2027_provider_pilot'
DATA = ROOT / 'experiments/aamas2027_nvidia_pilot/data/questions.json'
CLI = ROOT / '.tools/glm-agent/node_modules/@anthropic-ai/claude-code/bin/claude.exe'
VERSION = 'provider-calibration-v1'
PROFILES = {'kimi_nvidia': ('moonshotai/kimi-k3', 2), 'deepseek_official': ('deepseek-flash', 4),
            'glm_zai_agent': ('glm-5.3-flash', 2)}


def now():
    return datetime.now(timezone.utc).isoformat()


def seed(value):
    return int(hashlib.sha256((VERSION + '/' + value).encode()).hexdigest()[:8], 16) % 2147483647


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def parse_answer(text, finish, labels):
    if finish == 'max_tokens':
        finish = 'length'
    if finish not in {'stop', 'eos', 'end_turn'}:
        return {**parse_output(text, finish, 'answer', labels), 'format': None}
    if isinstance(text, str) and text.strip() in labels:
        return {'status': 'VALID', 'value': text.strip(), 'strict_json': False, 'format': 'single_letter'}
    parsed = parse_output(text, 'stop', 'answer', labels)
    return {**parsed, 'format': ('json' if parsed['strict_json'] else 'fenced_json') if parsed['status'] == 'VALID' else None}


def make_job(profile, question, agent):
    ident = f"{VERSION}/{profile}/{question['id']}/a{agent}"
    return {'id': ident, 'profile': profile, 'question_id': question['id'], 'category': question['category'],
            'agent': agent, 'labels': question['labels'], 'seed': seed(ident),
            'messages': benchmark_messages(question, agent, []), 'phase': 'excluded_provider_calibration'}


def request_body(job):
    base = {'model': PROFILES[job['profile']][0], 'messages': job['messages'], 'stream': True, 'max_tokens': 8192}
    if job['profile'] == 'kimi_nvidia':
        return {**base, 'temperature': 1., 'reasoning_effort': 'low', 'seed': job['seed']}
    assert job['profile'] == 'deepseek_official'
    return {**base, 'thinking': {'type': 'enabled'}, 'reasoning_effort': 'low', 'top_p': .95}


def peak_cny(usage):
    prompt = usage.get('prompt_tokens', 0) or 0
    hit = usage.get('prompt_cache_hit_tokens', 0) or 0
    miss = usage.get('prompt_cache_miss_tokens', max(0, prompt-hit)) or 0
    return (hit*.04 + miss*2 + (usage.get('completion_tokens', 0) or 0)*8) / 1e6


def glm_answer(events):
    assistants = [e['message'] for e in events if e.get('type') == 'assistant' and 'message' in e]
    finals = [e for e in events if e.get('type') == 'result']
    if len(assistants) != 1 or not finals or finals[-1].get('is_error') or finals[-1].get('num_turns') != 1:
        return None, None, None, True
    message, final = assistants[0], finals[-1]
    if message.get('model', '').lower() != 'glm-5.3-flash':
        return None, None, None, True
    if any(c.get('type') == 'tool_use' for c in message.get('content', [])):
        return None, None, None, True
    text = ''.join(c.get('text', '') for c in message.get('content', []) if c.get('type') == 'text')
    # Claude's assembled assistant event precedes message_delta; terminal finish
    # reason is in the final result event, not necessarily in assistant.message.
    return text, final.get('stop_reason'), final.get('usage'), False


class Client:
    def __init__(self, profile, keys, store):
        self.profile, self.keys, self.store = profile, keys, store
        self.lock, self.rate_lock, self.stop = threading.Lock(), threading.Lock(), threading.Event()
        self.last_start = 0.
        self.reserved = 0.
        self.spent = sum(r.get('ledger_cny_upper', 0.) for r in store.cache.values())

    def sanitize(self, value):
        text = json.dumps(value, ensure_ascii=False)
        for secret in self.keys.values():
            if secret:
                text = text.replace(secret, '[REDACTED]')
        return json.loads(text)

    def glm(self, job):
        work = ROOT / '.tools/glm-agent/isolated-work'
        config = ROOT / '.tools/glm-agent/isolated-config'
        work.mkdir(parents=True, exist_ok=True); config.mkdir(parents=True, exist_ok=True)
        env = {k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('TOKEN','SECRET','KEY','ANTHROPIC','CLAUDE'))}
        env.update(ANTHROPIC_API_KEY=self.keys['GLM_API_KEY'], ANTHROPIC_BASE_URL='https://api.z.ai/api/anthropic',
                   ANTHROPIC_MODEL='glm-5.3-flash', ANTHROPIC_DEFAULT_HAIKU_MODEL='glm-5.3-flash',
                   ANTHROPIC_DEFAULT_SONNET_MODEL='glm-5.3-flash', ANTHROPIC_DEFAULT_OPUS_MODEL='glm-5.3-flash',
                   CLAUDE_CONFIG_DIR=str(config), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',
                   CLAUDE_CODE_MAX_OUTPUT_TOKENS='8192', DISABLE_AUTOUPDATER='1', DISABLE_TELEMETRY='1',
                   DISABLE_ERROR_REPORTING='1', API_TIMEOUT_MS='600000')
        args = [str(CLI), '--bare', '--print', '--output-format', 'stream-json', '--verbose',
                '--no-session-persistence', '--setting-sources', '', '--strict-mcp-config', '--mcp-config',
                '{"mcpServers":{}}', '--disable-slash-commands', '--tools', '', '--permission-mode', 'dontAsk',
                '--no-chrome', '--model', 'glm-5.3-flash', '--effort', 'low', '--system-prompt', job['messages'][0]['content']]
        item = {'client_version': '2.1.284', 'arguments': args[1:], 'endpoint': 'https://api.z.ai/api/anthropic'}
        try:
            result = subprocess.run(args, input=job['messages'][1]['content'], text=True, encoding='utf-8',
                                    errors='replace', capture_output=True, cwd=work, env=env, timeout=600)
        except subprocess.TimeoutExpired:
            return {**item, 'error_type': 'PROCESS_TIMEOUT'}, None, None, None, True
        events = []
        for line in result.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        item.update(returncode=result.returncode, events=events, stderr=result.stderr)
        if result.returncode:
            return item, None, None, None, True
        item['response_models'] = sorted({e['message'].get('model') for e in events
                                         if e.get('type') == 'assistant' and e.get('message', {}).get('model')})
        return (item, *glm_answer(events))

    def http(self, job):
        payload = request_body(job)
        nvidia = self.profile == 'kimi_nvidia'
        url = 'https://integrate.api.nvidia.com/v1/chat/completions' if nvidia else 'https://api.deepseek.com/chat/completions'
        key = self.keys['NVIDIA_API_KEY' if nvidia else 'DEEPSEEK_API_KEY']
        reserve = 0. if nvidia else (len(json.dumps(payload,ensure_ascii=False).encode()) + 4096)*2e-6 + 8192*8e-6
        with self.lock:
            if self.spent + self.reserved + reserve > 10:
                self.stop.set()
                raise RuntimeError('CNY_10_BUDGET_STOP')
            self.reserved += reserve
        item = {'request': payload, 'endpoint': url, 'events': [], 'stream_done': False}
        charge, fatal, retry = reserve, False, False
        if nvidia:
            with self.rate_lock:
                time.sleep(max(0., self.last_start+3-time.monotonic()))
                self.last_start = time.monotonic()
        try:
            with requests.post(url, json=payload, headers={'Authorization': 'Bearer '+key}, stream=True,
                               timeout=(15, 600), allow_redirects=False) as response:
                item['http_status'] = response.status_code
                if response.status_code == 200:
                    started = time.monotonic()
                    for raw in response.iter_lines(chunk_size=128):
                        if raw and raw.startswith(b'data:'):
                            value = raw[5:].strip()
                            if value == b'[DONE]':
                                item['stream_done'] = True
                                break
                            item['events'].append(json.loads(value))
                        if time.monotonic()-started > 900:
                            item['error_type'] = 'STREAM_WALL_TIMEOUT'
                            break
                else:
                    try: item['error_response'] = response.json()
                    except ValueError: item['error_type'] = 'NON_JSON_ERROR'
                    retry = response.status_code == 429 or response.status_code >= 500
                    fatal = not retry
                    if response.status_code in {400,401,402,403,404,422,429}: charge = 0.
        except (requests.RequestException, ValueError) as exc:
            item['error_type'] = type(exc).__name__
            retry = not item['events']
        text, models, finish, usage = assemble(item['events'])
        if usage and not nvidia and all(usage.get(k) is not None for k in ('prompt_tokens','completion_tokens')):
            charge = peak_cny(usage)
        if item.get('http_status') == 200 and item['stream_done'] and models != {payload['model']}:
            fatal = True; item['identity_mismatch'] = True
        with self.lock:
            self.reserved -= reserve
            self.spent += charge
        item.update(ledger_cny_upper=charge, usage=usage, response_models=sorted(models))
        if not item['stream_done'] or item.get('error_type') or fatal:
            finish = None
        return item, text, finish, usage, fatal, retry

    def call(self, job):
        if self.stop.is_set(): return
        began = time.monotonic()
        record = {**job, 'started': now(), 'attempts': [], 'ledger_cny_upper': 0.}
        fatal = False
        for number in range(3):
            if self.profile == 'glm_zai_agent':
                item, text, finish, usage, fatal = self.glm(job)
                retry = False  # CLI retry details are not observed; never layer another retry.
            else:
                item, text, finish, usage, fatal, retry = self.http(job)
            item.update(attempt=number+1, finished=now())
            record['attempts'].append(item)
            record['ledger_cny_upper'] += item.get('ledger_cny_upper', 0.)
            if not retry or number == 2: break
            time.sleep(min(60, 5*2**number))
        if retry:
            fatal = True
        actual = item.get('response_models', [])
        record.update(raw_output=text, finish_reason=finish, usage=usage,
                      parsed=parse_answer(text, finish, job['labels']), elapsed_seconds=time.monotonic()-began,
                      timestamp=now(), requested_model=PROFILES[self.profile][0],
                      response_model=actual[0] if len(actual)==1 else None)
        if fatal:
            record['parsed'] = {'status': 'ENDPOINT_ERROR', 'value': None, 'strict_json': False, 'format': None}
            self.stop.set()
        self.store.put(self.sanitize(record))


def summary(records):
    panels = defaultdict(list)
    for r in records: panels[r['question_id']].append(r)
    counts = Counter()
    for group in panels.values():
        if len(group) != 3: counts['incomplete'] += 1
        elif not all(r['parsed']['status'] == 'VALID' for r in group): counts['invalid'] += 1
        elif len({r['parsed']['value'] for r in group}) > 1: counts['discordant'] += 1
        else: counts['unanimous'] += 1
    return {'timestamp': now(), 'planned_calls': 126, 'completed_calls': len(records), 'complete': len(records)==126,
            'statuses': dict(Counter(r['parsed']['status'] for r in records)), 'panels': dict(counts),
            'formats': dict(Counter(str(r['parsed'].get('format')) for r in records)),
            'median_seconds': statistics.median(r['elapsed_seconds'] for r in records) if records else None,
            'ledger_cny_upper': sum(r.get('ledger_cny_upper',0.) for r in records)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare-only', action='store_true');args=p.parse_args()
    questions=json.loads(DATA.read_text(encoding='utf-8'))
    assert len(questions)==42
    files=list(HERE.glob('*.py'))+[HERE/'PLAN.md',DATA,ROOT/'experiments/aamas2027_v2/design.py',
          ROOT/'experiments/aamas2027/run.py',ROOT/'experiments/aamas2027/design.py',
          ROOT/'scripts/aamas2027_setup/nvidia_stream_probe.py',ROOT/'experiments/aamas2027_nvidia_pilot/run.py']
    manifest={'version':VERSION,'profiles':PROFILES,'questions':[q['id'] for q in questions],
              'hashes':{f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)},
              'claude_client_sha256':hashlib.sha256(CLI.read_bytes()).hexdigest(),'cli_version':'2.1.284',
              'planned_calls':378,'deepseek_ledger_cap_cny':10.}
    # JSON encodes profile tuples as lists.
    manifest=json.loads(json.dumps(manifest))
    if (OUT/'manifest.json').exists():
        assert json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))==manifest,'Frozen calibration changed'
    else:
        save(OUT/'manifest.json',manifest);save(OUT/'freeze.json',{'timestamp':now(),'manifest_sha256':hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest()})
    if args.prepare_only:
        print(json.dumps({'prepared':True,'planned_calls':378}));return
    keys=dotenv_values(ROOT/'.env')
    assert all(keys.get(k) for k in ['NVIDIA_API_KEY','DEEPSEEK_API_KEY','GLM_API_KEY'])
    def run_profile(profile):
        out=OUT/profile;out.mkdir(parents=True,exist_ok=True)
        store=Store(out/'calls.sqlite');client=Client(profile,keys,store)
        ordered=list(questions);random.Random(seed(profile+'/schedule')).shuffle(ordered)
        jobs=[make_job(profile,q,a) for q in ordered for a in range(3)]
        pending=[j for j in jobs if j['id'] not in store.cache]
        started=time.monotonic();status='complete';width=PROFILES[profile][1]
        try:
            with ThreadPoolExecutor(max_workers=width) as pool:
                for first in range(0,len(pending),width):
                    if time.monotonic()-started>3600: status='wall_clock_checkpoint';break
                    for task in as_completed([pool.submit(client.call,j) for j in pending[first:first+width]]): task.result()
                    report=summary(list(store.cache.values()));save(out/'summary.json',report);store.export(out/'calls.jsonl')
                    print(json.dumps({'profile':profile,'completed':len(store.cache),'planned':126,'statuses':report['statuses']}),flush=True)
                    if client.stop.is_set(): status='endpoint_stop';break
        except Exception as exc:
            status=type(exc).__name__
            save(out/'execution_error.json',client.sanitize({'type':status,'detail':str(exc)[:1000],'timestamp':now()}))
        finally:
            report={**summary(list(store.cache.values())),'execution_status':status,'session_elapsed_seconds':time.monotonic()-started}
            save(out/'summary.json',report);store.export(out/'calls.jsonl')
            print(json.dumps({'profile':profile,'summary':report}),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for task in as_completed([pool.submit(run_profile,profile) for profile in PROFILES]): task.result()


if __name__=='__main__': main()
