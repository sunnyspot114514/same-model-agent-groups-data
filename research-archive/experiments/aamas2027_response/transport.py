"""Provider-specific single-turn transport. Persist only public outputs and safe metadata."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from dotenv import dotenv_values
import requests
from scripts.aamas2027_setup.glm_gate_v3 import Gate, assemble_provider
from scripts.aamas2027_setup.run_glm_calibration import assembled_answer
from experiments.aamas2027_provider_pilot.run import CLI
from .design import ROOT

IDS = {"DeepSeek":"deepseek-flash", "GLM":"glm-5.3-flash", "MiniMax":"MiniMax-M3.1-Flash"}
HOSTS = {"DeepSeek":"https://api.deepseek.com", "GLM":"https://api.z.ai/api/anthropic",
         "MiniMax":os.environ["MINIMAX_BASE_URL"]}
CAPS = {"DeepSeek":32768, "GLM":8192, "MiniMax":16384}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def retry_seconds(header):
    if not header:
        return None
    try:
        return max(0., float(header))
    except ValueError:
        try:
            return max(0., parsedate_to_datetime(header).timestamp()-time.time())
        except (ValueError, TypeError, OverflowError):
            return None


def usage_only(obj):
    fields = ("prompt_tokens","completion_tokens","total_tokens","input_tokens","output_tokens",
              "cache_creation_input_tokens","cache_read_input_tokens","prompt_cache_hit_tokens",
              "prompt_cache_miss_tokens","reasoning_tokens")
    out = {k:obj[k] for k in fields if isinstance(obj,dict) and isinstance(obj.get(k),(float,int))}
    for k in ("completion_tokens_details","prompt_tokens_details"):
        if isinstance((obj or {}).get(k),dict):
            out[k] = {a:b for a,b in obj[k].items() if isinstance(b,(int,float))}
    return out


def public_text(s):
    if not isinstance(s,str):
        return None
    if "<think>" in s.lower() or "</think>" in s.lower():
        end = s.lower().rfind("</think>")
        return s[end+8:].strip() if end >= 0 and "<think>" not in s[end+8:].lower() else None
    return s


class Routes:
    def __init__(self):
        keys = {k.upper():v for k,v in dotenv_values(ROOT/".env").items() if v}
        self.keys = {m:keys[k] for m,k in {"DeepSeek":"DEEPSEEK_API_KEY","MiniMax":"MINIMAX_API_KEY",
                                           "GLM":"GLM_API_KEY"}.items()}
        self.local = threading.local()
        self.gate = Gate()

    def session(self):
        if not hasattr(self.local,"session"):
            self.local.session = requests.Session()
        return self.local.session

    def scrub(self, s):
        s = str(s or "")
        for secret in self.keys.values():
            s = s.replace(secret,"[credential]")
        return re.sub(r'(?i)(?:sk-|Bearer\s+)[a-zA-Z0-9._-]{10,}', "[credential]",s)[:350]

    def admission(self, status, code=None, detail="", wait=None):
        detail = self.scrub(detail)
        is_limit = (status == 429 or code in (1002, 1039) or
                    any(t in detail.lower() for t in ("rate limit","rate_limit","try again later","频率限制")))
        retry = is_limit or (status is not None and 500 <= status < 600)
        return {"disposition":"defer" if retry else "stop","service_status":"ADMISSION",
                "http_status":status,"code":code,"detail":detail,"retry_after":wait}

    def direct(self, job):
        p=job.provider
        model=IDS[p]
        payload={"model":model,"messages":job.messages,"reasoning_effort":"low","max_tokens":CAPS[p]}
        if p=="DeepSeek":
            payload["thinking"]={"type":"enabled"}
        try:
            res=self.session().post(HOSTS[p]+"/chat/completions",json=payload,
                    headers={"Authorization":"Bearer "+self.keys[p]},timeout=(20,780),allow_redirects=False)
        except requests.RequestException as exc:
            return {"disposition":"done","service_status":"TRANSPORT_UNKNOWN","error_class":type(exc).__name__}
        try:
            data=res.json()
        except ValueError:
            if res.status_code != 200:
                return self.admission(res.status_code,wait=retry_seconds(res.headers.get("Retry-After")))
            return {"disposition":"done","service_status":"TRANSPORT_UNKNOWN","http_status":res.status_code}
        err = data.get("error") or {}
        base = data.get("base_resp") or {}
        if res.status_code != 200 or err or base.get("status_code",0):
            err=err if isinstance(err,dict) else {}
            return self.admission(res.status_code,err.get("code",base.get("status_code")),
                                  err.get("message",base.get("status_msg","")),retry_seconds(res.headers.get("Retry-After")))
        choices = data.get("choices") or []
        choice = choices[0] if len(choices)==1 else {}
        message=choice.get("message") or {}
        row={"returned_model":data.get("model"),"request_id":data.get("id"),"http_status":res.status_code,
             "finish":choice.get("finish_reason"),"usage":usage_only(data.get("usage"))}
        if data.get("model")!=model or message.get("tool_calls"):
            return {**row,"disposition":"done","service_status":"IDENTITY_OR_TOOL_ERROR","halt":True}
        return {**row,"disposition":"done","service_status":"OK","public_output":public_text(message.get("content"))}

    def glm(self,job):
        model=IDS["GLM"]
        token=self.keys["GLM"]
        session=self.gate.register({"messages":job.messages},token)
        env={k:v for k,v in os.environ.items() if k.upper() in {
            "SYSTEMROOT","WINDIR","PATH","PATHEXT","TEMP","TMP","USERPROFILE","COMSPEC","APPDATA",
            "LOCALAPPDATA","PROGRAMFILES","PROGRAMFILES(X86)","PROGRAMDATA"}}
        try:
            with tempfile.TemporaryDirectory(prefix="aamas-1714-cli-") as temp:
                env.update(ANTHROPIC_API_KEY=token,ANTHROPIC_BASE_URL=self.gate.base_url(session),
                           ANTHROPIC_MODEL=model,ANTHROPIC_DEFAULT_HAIKU_MODEL=model,ANTHROPIC_DEFAULT_SONNET_MODEL=model,
                           ANTHROPIC_DEFAULT_OPUS_MODEL=model,CLAUDE_CONFIG_DIR=str(Path(temp)/"config"),
                           CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",DISABLE_TELEMETRY="1",DISABLE_AUTOUPDATER="1",
                           DISABLE_ERROR_REPORTING="1",CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(CAPS["GLM"]),
                           API_TIMEOUT_MS="660000")
                cmd=[str(CLI),"--bare","--print","--output-format","stream-json","--verbose","--no-session-persistence",
                     "--setting-sources","","--strict-mcp-config","--mcp-config",'{"mcpServers":{}}',
                     "--disable-slash-commands","--tools","","--permission-mode","dontAsk","--no-chrome",
                     "--max-turns","1","--model",model,"--effort","low","--system-prompt",job.system]
                try:
                    run=subprocess.run(cmd,input=job.user,text=True,encoding="utf-8",errors="replace",
                            capture_output=True,cwd=temp,env=env,timeout=700,
                            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                except subprocess.TimeoutExpired:
                    return {"disposition":"done","service_status":"TRANSPORT_UNKNOWN","error_class":"CLI_TIMEOUT"}
            if session.upstream_requests:
                session.finished.wait(timeout=15)
            events=[]
            for line in run.stdout.splitlines():
                try: events.append(json.loads(line))
                except ValueError: pass
            final=next((e for e in reversed(events) if e.get("type")=="result"),{})
            if session.http_status != 200:
                if session.http_status is None and session.error_type not in ("AssertionError",None):
                    return {"disposition":"done","service_status":"TRANSPORT_UNKNOWN","error_class":session.error_type}
                detail=final.get("result","") if final.get("is_error") else ""
                row=self.admission(session.http_status,detail=detail or session.error_type or "CLI produced no upstream request")
                return {**row,"upstream_requests":session.upstream_requests}
            txt,models,ids,usage,finish,done,tools=assemble_provider(session.events)
            row={"returned_model":next(iter(models)) if len(models)==1 else None,
                 "request_id":next(iter(ids)) if len(ids)==1 else None,"http_status":session.http_status,
                 "usage":usage_only(usage),"finish":finish,"upstream_requests":session.upstream_requests,
                 "recovery_requests_blocked":session.rejected_recovery_requests,"agent_turns":final.get("num_turns")}
            if models!={model} or tools or session.upstream_requests!=1:
                return {**row,"disposition":"done","service_status":"IDENTITY_OR_TOOL_ERROR","halt":True}
            if not done or len(ids)!=1 or None in ids:
                return {**row,"disposition":"done","service_status":"TRANSPORT_UNKNOWN"}
            if finish=="max_tokens":
                return {**row,"disposition":"done","service_status":"OK","public_output":public_text(txt)}
            finaltxt,finalfinish,_,bad=assembled_answer(events)
            if bad or finaltxt!=txt or finalfinish!=finish or run.returncode!=0:
                return {**row,"disposition":"done","service_status":"CLI_MISMATCH","public_output":public_text(txt)}
            return {**row,"disposition":"done","service_status":"OK","public_output":public_text(txt)}
        finally:
            self.gate.remove(session)

    def call(self,job):
        began=time.monotonic()
        row=self.glm(job) if job.provider=="GLM" else self.direct(job)
        return {**row,"requested_model":IDS[job.provider],"finished_utc":now(),
                "elapsed_s":round(time.monotonic()-began,3)}

    def close(self):
        self.gate.close()
