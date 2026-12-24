import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import pytest
from scripts.aamas2027_setup import glm_gate_v3 as module


def frames(stop='end_turn'):
    return [
        {'type':'message_start','message':{'id':'first','model':'glm-5.3-flash','usage':{'input_tokens':20,'output_tokens':0}}},
        {'type':'content_block_start','content_block':{'type':'thinking','thinking':'private'}},
        {'type':'content_block_delta','delta':{'type':'thinking_delta','thinking':'not final text'}},
        {'type':'content_block_start','content_block':{'type':'text','text':''}},
        {'type':'content_block_delta','delta':{'type':'text_delta','text':'{"answer":"A"}'}},
        {'type':'message_delta','delta':{'stop_reason':stop},'usage':{'output_tokens':45}},
        {'type':'message_stop'}]


def test_provider_assembly_ignores_reasoning_and_keeps_usage_and_stop():
    text,models,ids,usage,finish,done,tools = module.assemble_provider(frames('max_tokens'))
    assert (text,models,ids,usage,finish,done,tools) == ('{"answer":"A"}',{'glm-5.3-flash'},{'first'},
        {'input_tokens':20,'output_tokens':45},'max_tokens',True,False)


def test_relay_forwards_first_body_unchanged_and_blocks_second_without_network(monkeypatch):
    calls = []
    class Response:
        status_code=200
        headers={'Content-Type':'text/event-stream'}
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def iter_lines(self,**kw):
            for e in frames():
                yield b'data: '+json.dumps(e).encode()
                yield b''
    def post(url, **kwargs):
        calls.append((url,kwargs)); return Response()
    monkeypatch.setattr(module.requests,'post',post)
    gate=module.Gate()
    try:
        session=gate.register({'id':'unit','messages':[{'role':'system','content':'public system'}, {'role':'user','content':'public'}]},'unit-secret')
        body=json.dumps({'model':'glm-5.3-flash','stream':True,'max_tokens':8192,
            'thinking':{'type':'adaptive'},'output_config':{'effort':'low'},
            'system':[{'type':'text','text':'x-anthropic-billing-header: cc_version=2.1.284.b39; cc_entrypoint=sdk-cli;'},
                      {'type':'text','text':"You are a Claude agent, built on Anthropic's Claude Agent SDK."},
                      {'type':'text','text':'public system'}],
            'messages':[{'role':'user','content':'public'}, {'role':'system','content':[{'type':'text','text':"Today's date is 2026-09-30."}]}]}).encode()
        request=Request(gate.base_url(session)+'/v1/messages?beta=true',data=body,
                        headers={'Content-Type':'application/json','X-Api-Key':'unit-secret'})
        with urlopen(request,timeout=5) as response:
            assert response.status==200 and b'message_stop' in response.read()
        with pytest.raises(HTTPError) as exc: urlopen(request,timeout=5)
        assert exc.value.code==400
        assert len(calls)==1 and calls[0][1]['data']==body
        assert calls[0][0]=='https://api.z.ai/api/anthropic/v1/messages?beta=true'
        assert session.upstream_requests==1 and session.rejected_recovery_requests==1
        assert session.finished.wait(1) and session.events==frames()
        assert 'unit-secret' not in json.dumps(session.request)
    finally: gate.close()


def test_request_scope_rejects_private_extra_context():
    import copy
    request={'model':'glm-5.3-flash','stream':True,'max_tokens':8192,
        'thinking':{'type':'adaptive'},'output_config':{'effort':'low'},
        'system':[{'type':'text','text':'x-anthropic-billing-header: cc_version=2.1.284.b39; cc_entrypoint=sdk-cli;'},
                  {'type':'text','text':"You are a Claude agent, built on Anthropic's Claude Agent SDK."},
                  {'type':'text','text':'public system'}],
        'messages':[{'role':'user','content':'public'}, {'role':'system','content':[{'type':'text','text':"Today's date is 2026-09-30."}]}]}
    job={'messages':[{'role':'system','content':'public system'}, {'role':'user','content':'public'}]}
    module.validate_request(request,job)
    extra=copy.deepcopy(request); extra['messages'][0]['content']+=' unrelated local file'
    with pytest.raises(AssertionError):module.validate_request(extra,job)
    extra=copy.deepcopy(request);extra['system'].append({'type':'text','text':'private context'})
    with pytest.raises(AssertionError):module.validate_request(extra,job)
