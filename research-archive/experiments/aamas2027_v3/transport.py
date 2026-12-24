"""Bounded fixed-provider calls, with response commits and no answer regeneration."""
import hashlib
import json
import time
from pathlib import Path
import requests

from experiments.aamas2027_provider_pilot.run import peak_cny, now, save
from scripts.aamas2027_setup.run_glm_calibration import CorrectedClient
from scripts.aamas2027_setup.nvidia_stream_probe import assemble
from .design import PROFILES

BUDGET_CNY = 80.


def deepseek_payload(job):
    assert job['profile'] == 'deepseek_official'
    return {'model': 'deepseek-flash', 'messages': job['messages'], 'stream': True,
            'max_tokens': 8192, 'thinking': {'type': 'enabled'},
            'reasoning_effort': 'low', 'top_p': .95}


class Client(CorrectedClient):
    def __init__(self, profile, keys, store, out):
        super().__init__(profile, keys, store)
        self.out = Path(out)
        self.reason = None

    def http(self, job):
        payload = deepseek_payload(job)
        reserve = (len(json.dumps(payload, ensure_ascii=False).encode()) + 4096)*2e-6 + 8192*8e-6
        with self.lock:
            if self.spent + self.reserved + reserve > BUDGET_CNY:
                self.reason = 'CNY_80_BUDGET_STOP'
                self.stop.set()
                raise RuntimeError(self.reason)
            self.reserved += reserve
        item = {'request': payload, 'endpoint': 'https://api.deepseek.com/chat/completions',
                'events': [], 'stream_done': False}
        charge, fatal, retry = reserve, False, False
        try:
            with requests.post(item['endpoint'], json=payload,
                               headers={'Authorization': 'Bearer '+self.keys['DEEPSEEK_API_KEY']},
                               stream=True, timeout=(15, 600), allow_redirects=False) as response:
                item['http_status'] = response.status_code
                wait = response.headers.get('Retry-After')
                if wait and wait.isdigit():
                    item['retry_after_seconds'] = int(wait)
                if response.status_code == 200:
                    began = time.monotonic()
                    for raw in response.iter_lines(chunk_size=128):
                        if raw and raw.startswith(b'data:'):
                            value = raw[5:].strip()
                            if value == b'[DONE]':
                                item['stream_done'] = True
                                break
                            item['events'].append(json.loads(value))
                        if time.monotonic()-began > 900:
                            item['error_type'] = 'STREAM_WALL_TIMEOUT'
                            break
                else:
                    try:
                        item['error_response'] = response.json()
                    except ValueError:
                        item['error_type'] = 'NON_JSON_ERROR'
                    retry = response.status_code == 429 or response.status_code >= 500
                    fatal = not retry
                    if response.status_code in {400, 401, 402, 403, 404, 422, 429}:
                        charge = 0.
        except (requests.RequestException, ValueError) as exc:
            item['error_type'] = type(exc).__name__
            retry = not item['events']
        text, models, finish, usage = assemble(item['events'])
        if usage and all(usage.get(k) is not None for k in ('prompt_tokens', 'completion_tokens')):
            charge = peak_cny(usage)
        if item.get('http_status') == 200 and item['stream_done'] and models != {'deepseek-flash'}:
            fatal = True
            item['identity_mismatch'] = True
        with self.lock:
            self.reserved -= reserve
            self.spent += charge
        item.update(ledger_cny_upper=charge, usage=usage, response_models=sorted(models))
        if not item['stream_done'] or item.get('error_type') or fatal:
            finish = None
        return item, text, finish, usage, fatal, retry

    def call(self, job):
        from experiments.aamas2027_provider_pilot.run import parse_answer
        if self.stop.is_set():
            return
        marker = self.out / 'inflight' / (hashlib.sha256(job['id'].encode()).hexdigest()+'.json')
        assert not marker.exists(), 'Uncommitted prior request requires explicit recovery audit'
        save(marker, {'id': job['id'], 'started': now(), 'profile': self.profile})
        began = time.monotonic()
        record = {**job, 'started': now(), 'attempts': [], 'ledger_cny_upper': 0.}
        try:
            for number in range(3):
                if self.profile == 'glm_zai_agent':
                    item, text, finish, usage, fatal = self.glm(job)
                    retry = False
                else:
                    item, text, finish, usage, fatal, retry = self.http(job)
                item.update(attempt=number+1, finished=now())
                record['attempts'].append(item)
                record['ledger_cny_upper'] += item.get('ledger_cny_upper', 0.)
                if not retry or number == 2:
                    break
                time.sleep(max(30*2**number, item.get('retry_after_seconds', 0)))
            fatal = fatal or retry
            actual = item.get('response_models', [])
            record.update(raw_output=text, finish_reason=finish, usage=usage,
                          parsed=parse_answer(text, finish, job['labels']),
                          elapsed_seconds=time.monotonic()-began, timestamp=now(),
                          requested_model=PROFILES[self.profile]['model'],
                          response_model=actual[0] if len(actual) == 1 else None)
            if fatal:
                record['parsed'] = {'status': 'ENDPOINT_ERROR', 'value': None, 'strict_json': False, 'format': None}
                self.reason = 'endpoint_stop'
                self.stop.set()
            self.store.put(self.sanitize(record))
            marker.unlink()
        except RuntimeError as exc:
            if str(exc) == 'CNY_80_BUDGET_STOP':
                if record['attempts']:
                    record.update(raw_output=None, finish_reason=None, usage=None,
                                  parsed={'status': 'ENDPOINT_ERROR', 'value': None, 'strict_json': False, 'format': None},
                                  elapsed_seconds=time.monotonic()-began, timestamp=now(),
                                  requested_model=PROFILES[self.profile]['model'], response_model=None,
                                  stopped_before_retry='CNY_80_BUDGET_STOP')
                    self.store.put(self.sanitize(record))
                marker.unlink()  # This reservation failed before the next request.
                return
            self.stop.set()
            raise
