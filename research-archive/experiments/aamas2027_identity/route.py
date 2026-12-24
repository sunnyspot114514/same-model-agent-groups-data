"""Real, tool-free supported agent clients and a read-only view of their model requests."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values
from scripts.aamas2027_setup.glm_gate_v3 import Gate, assemble_provider
from experiments.aamas2027_response.transport import Routes, public_text, usage_only, retry_seconds, now
from experiments.aamas2027_response.design import ROOT, canonical, digest
from .design import IDENTITY, OC_BIN, study_system

MODEL="glm-5.3-flash"
REMOTE="https://api.z.ai/api/anthropic/v1/messages"
HOOK=Path(__file__).with_name("study_system.mjs")


def oc_audit(body,j):
    """Validate a user-configured OpenCode prompt. The validated bytes are forwarded unchanged."""
    assert set(body) <= {"model","max_tokens","thinking","output_config","system","messages","stream","tools"}
    assert (body["model"],body["max_tokens"],body["stream"])==(MODEL,8192,True)
    assert body["thinking"]=={"type":"adaptive"} and body["output_config"]=={"effort":"low"}
    assert not body.get("tools")
    system=body["system"]
    assert isinstance(system,list) and len(system)==1 and system[0]["type"]=="text"
    assert set(system[0]) <= {"type","text","cache_control"} and system[0]["text"]==study_system(j)
    msgs=body["messages"]
    assert len(msgs)==1 and msgs[0]["role"]=="user" and set(msgs[0])=={"role","content"}
    parts=msgs[0]["content"]
    assert isinstance(parts,list) and len(parts)==1 and parts[0]["type"]=="text"
    assert set(parts[0]) <= {"type","text","cache_control"}
    # Both genuine Windows CLIs receive text-mode stdin. Retain original wire
    # bytes in the receipt and check CRLF exactly across the manipulated arms.
    assert parts[0]["text"].replace("\r\n","\n")==j.user.replace("\r\n","\n")
    assert IDENTITY not in j.user and IDENTITY not in j.system
    neutral={**body,"system":[{**system[0],"text":j.system}]}
    return {"forwarded_body":body,"wire_canonical_sha256":digest(canonical(body)),
            "without_treatment_sha256":digest(canonical(neutral)),
            "verified_role_sentence_count":system[0]["text"].count(IDENTITY)}


class NativeAuditGate(Gate):
    def __init__(self):
        super().__init__()
        self.job_local=threading.local()

    def remove(self,s):
        body=s.request
        self.job_local.receipt={}
        if body:
            # The frozen gate has already checked the entire request, including the
            # actual CLI preamble, model, date, client version and exact public prompt.
            self.job_local.receipt={"forwarded_body":body,"wire_canonical_sha256":digest(canonical(body)),
                       "verified_role_sentence_count":sum(b["text"]==IDENTITY for b in body["system"])}
        super().remove(s)


def keep_public_event(raw):
    typ=raw.get("type")
    if typ=="message_start":
        m=raw.get("message") or {}
        return {"type":typ,"message":{k:m.get(k) for k in ("id","model","usage")}}
    if typ=="content_block_start":
        b=raw.get("content_block",{})
        if b.get("type") in ("text","tool_use","server_tool_use"):
            return {"type":typ,"content_block":{"type":b["type"],"text":b.get("text","")}}
    if typ=="content_block_delta" and raw.get("delta",{}).get("type")=="text_delta":
        return {"type":typ,"delta":{"type":"text_delta","text":raw["delta"].get("text","")}}
    if typ=="message_delta":
        return {"type":typ,"delta":{"stop_reason":raw.get("delta",{}).get("stop_reason")},"usage":raw.get("usage",{})}
    if typ=="message_stop":
        return {"type":typ}
    return None


class OpenCodeGate(Gate):
    """Only the registered genuine CLI can send its exact study input to a fixed Z.ai route."""
    def __init__(self):
        self.lock=threading.Lock()
        self.sessions={}
        owner=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version="HTTP/1.1"
            def log_message(self,*_):pass
            def reject(self,status,message):
                b=json.dumps({"type":"error","error":{"type":"invalid_request_error","message":message}}).encode()
                self.send_response(status);self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(b)));self.send_header("Connection","close")
                self.end_headers();self.wfile.write(b);self.close_connection=True
            def do_POST(self):
                path=urlsplit(self.path)
                seg=path.path.split("/")
                if len(seg)!=5 or seg[:2]!=["","s"] or seg[3:]!=["v1","messages"] or path.query not in ("","beta=true"):
                    return self.reject(404,"Unknown study request")
                with owner.lock:s=owner.sessions.get(seg[2])
                if s is None:return self.reject(404,"Unknown study slot")
                n=int(self.headers.get("Content-Length","0"))
                if not (0<n<1000000):return self.reject(400,"Invalid input length")
                data=self.rfile.read(n)
                key=self.headers.get("x-api-key") or self.headers.get("Authorization","").removeprefix("Bearer ")
                if key!=s.secret or s.secret.encode() in data:return self.reject(403,"Invalid study session")
                try:
                    body=json.loads(data);receipt=oc_audit(body,s.job)
                except (ValueError,KeyError,TypeError,AssertionError,IndexError):
                    s.unexpected_input=True
                    return self.reject(400,"Input differs from the assigned task")
                with s.lock:
                    if s.upstream_requests:
                        s.rejected_recovery_requests+=1
                        return self.reject(400,"One behavioral response per assigned slot")
                    s.upstream_requests=1;s.receipt={**receipt,"wire_raw_sha256":hashlib.sha256(data).hexdigest()}
                headers={k:v for k,v in self.headers.items() if k.lower() not in
                         {"host","content-length","connection","transfer-encoding","accept-encoding"}}
                try:
                    with requests.post(REMOTE+("?"+path.query if path.query else ""),data=data,headers=headers,
                                       stream=True,allow_redirects=False,timeout=(15,600)) as response:
                        s.http_status=response.status_code;s.retry_after=retry_seconds(response.headers.get("Retry-After"))
                        self.send_response(response.status_code)
                        self.send_header("Content-Type",response.headers.get("Content-Type","application/json"))
                        self.send_header("Connection","close");self.end_headers();self.close_connection=True
                        if s.http_status!=200:
                            try:err=response.json()
                            except ValueError:err={}
                            desc=err.get("error") or err
                            if isinstance(desc,dict):
                                s.code=desc.get("code");s.detail=str(desc.get("message",""))[:600]
                            try:self.wfile.write(json.dumps(err).encode())
                            except OSError:pass
                            return
                        connected=True
                        for line in response.iter_lines(chunk_size=128):
                            if line.startswith(b"data:"):
                                try:ev=keep_public_event(json.loads(line[5:].strip()))
                                except (ValueError,TypeError):ev=None
                                if ev is not None:s.events.append(ev)
                            if connected:
                                try:self.wfile.write(line+b"\n");self.wfile.flush()
                                except OSError:connected=False
                except requests.RequestException as exc:
                    s.error_type=type(exc).__name__
                    if s.http_status is None:
                        try:self.reject(502,"Upstream transport failed")
                        except OSError:pass
                finally:s.finished.set()
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()


def oc_config(url,system):
    # All model/client credentials stay in the isolated child's environment.
    return {"share":"disabled","autoupdate":False,"snapshot":False,"enabled_providers":["study"],
        "provider":{"study":{"npm":"@ai-sdk/anthropic","name":"Z.ai GLM study",
            "options":{"baseURL":url,"apiKey":"{env:STUDY_ZAI_KEY}"},
            "models":{MODEL:{"name":"GLM-5.3-Flash","limit":{"context":131072,"output":8192},"reasoning":True,
                             "tool_call":False,"temperature":False,"options":{"thinking":{"type":"adaptive"},"effort":"low"}}}}},
        "model":"study/"+MODEL,"small_model":"study/"+MODEL,"default_agent":"observer",
        "agent":{"observer":{"mode":"primary","prompt":system,"tools":{"*":False},"permission":{"*":"deny"}},
                 "title":{"disable":True},"summary":{"disable":True}},
        "permission":{"*":"deny"},"plugin":[HOOK.resolve().as_uri()],"mcp":{},"compaction":{"auto":False,"prune":False}}


class StudyRoute(Routes):
    def __init__(self):
        self.keys={"GLM":dotenv_values(ROOT/".env")["GLM_API_KEY"]}
        self.local=threading.local()
        self.gate=NativeAuditGate()
        self.oc_gate=OpenCodeGate()
        self.shared_cache=ROOT/".tools"/"glm-identity-agent"/"public-runtime-cache"
        self.shared_cache.mkdir(exist_ok=True)
        # OpenCode installs its pinned plugin runtime inside XDG_CONFIG_HOME.
        # Share only this dedicated config/dependency cache. Session DB, state,
        # prompt/config and workspace remain fresh per behavioral request.
        self.runtime_config=ROOT/".tools"/"glm-identity-agent"/"runtime-config"
        self.runtime_config.mkdir(exist_ok=True)

    def oc(self,j):
        token=self.keys["GLM"]
        s=self.oc_gate.register(j,token)
        s.unexpected_input=False;s.receipt={};s.code=None;s.detail="";s.retry_after=None
        try:
            with tempfile.TemporaryDirectory(prefix="aamas-identity-") as d:
                tmp=Path(d);work=tmp/"work";work.mkdir()
                env={k:v for k,v in os.environ.items() if k.upper() in {
                  "SYSTEMROOT","WINDIR","PATH","PATHEXT","TEMP","TMP","USERPROFILE","COMSPEC","APPDATA",
                  "LOCALAPPDATA","PROGRAMFILES","PROGRAMFILES(X86)","PROGRAMDATA"}}
                env.update(XDG_CONFIG_HOME=str(self.runtime_config),XDG_DATA_HOME=str(tmp/"data"),
                    XDG_CACHE_HOME=str(self.shared_cache),XDG_STATE_HOME=str(tmp/"state"),
                    OPENCODE_DISABLE_AUTOUPDATE="1",OPENCODE_DISABLE_MODELS_FETCH="1",
                    OPENCODE_DISABLE_CLAUDE_CODE="1",OPENCODE_DISABLE_EXTERNAL_SKILLS="1",
                    OPENCODE_DISABLE_LSP_DOWNLOAD="1",OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
                    OPENCODE_CONFIG=str(tmp/"settings.json"),STUDY_ZAI_KEY=token,AAMAS_STUDY_SYSTEM=study_system(j))
                cfg=oc_config(self.oc_gate.base_url(s)+"/v1",study_system(j))
                (tmp/"settings.json").write_text(json.dumps(cfg),encoding="utf-8")
                cmd=[str(OC_BIN),"run","--agent","observer","--model","study/"+MODEL,"--format","json",
                     "--title","Study response"]
                try:
                    cli=subprocess.run(cmd,input=j.user,text=True,encoding="utf-8",errors="replace",cwd=work,env=env,
                        capture_output=True,timeout=690,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                except subprocess.TimeoutExpired:
                    return {"disposition":"done" if s.upstream_requests else "stop","service_status":"TRANSPORT_UNKNOWN",
                            "error_class":"OpenCodeTimeout","detail":"OpenCode timeout","audit":s.receipt}
            if s.upstream_requests:s.finished.wait(15)
            base={"audit":s.receipt,"upstream_requests":s.upstream_requests,"recovery_requests_blocked":s.rejected_recovery_requests,
                  "unexpected_input":s.unexpected_input,"http_status":s.http_status}
            if s.unexpected_input:
                return {**base,"disposition":"stop","service_status":"CLIENT_INPUT","detail":"Unregistered client output or framing"}
            if s.http_status!=200:
                if s.http_status is None and s.upstream_requests and s.error_type:
                    return {**base,"disposition":"done","service_status":"TRANSPORT_UNKNOWN","error_class":s.error_type}
                if not s.upstream_requests:
                    return {**base,"disposition":"stop","service_status":"CLIENT_START","detail":"OpenCode issued no registered request"}
                return {**base,**self.admission(s.http_status,s.code,s.detail,s.retry_after)}
            txt,models,ids,usage,finish,done,tool=assemble_provider(s.events)
            row={**base,"returned_model":next(iter(models)) if len(models)==1 else None,
                 "request_id":next(iter(ids)) if len(ids)==1 else None,"usage":usage_only(usage),"finish":finish}
            if models!={MODEL} or tool or s.upstream_requests!=1:
                return {**row,"disposition":"done","service_status":"IDENTITY_OR_TOOL_ERROR","halt":True}
            if not done or len(ids)!=1 or None in ids:return {**row,"disposition":"done","service_status":"TRANSPORT_UNKNOWN"}
            if finish=="max_tokens":return {**row,"disposition":"done","service_status":"OK","public_output":public_text(txt)}
            cli_text=[];kinds=[]
            for line in cli.stdout.splitlines():
                try:ev=json.loads(line)
                except ValueError:continue
                if ev.get("type"):kinds.append(ev["type"])
                if ev.get("type")=="text":cli_text.append(ev.get("part",{}).get("text",""))
            result_ok=(cli.returncode==0 and "error" not in kinds and "tool_use" not in kinds and
                       "".join(cli_text).strip()==txt.strip())
            return {**row,"disposition":"done","service_status":"OK" if result_ok else "CLI_MISMATCH",
                    "public_output":public_text(txt),"terminal_text_matches":result_ok,"client_events":kinds}
        finally:self.oc_gate.remove(s)

    def call(self,j):
        start=time.monotonic()
        if j.kind=="native":
            self.gate.job_local.receipt={}
            row=self.glm(j)
            row["audit"]=self.gate.job_local.receipt
        else:
            row=self.oc(j)
        return {**row,"requested_model":MODEL,"carrier":"Claude Code" if j.kind=="native" else "OpenCode",
                "finished_utc":now(),"elapsed_s":round(time.monotonic()-start,3)}

    def close(self):
        self.gate.close();self.oc_gate.close()
