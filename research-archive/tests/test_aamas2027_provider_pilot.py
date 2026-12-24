import pytest
from experiments.aamas2027_provider_pilot.run import parse_answer, make_job, request_body, peak_cny

Q={'id':'validation-demo','source_id':1,'category':'math','question':'1+1?', 'options':['2','3'], 'labels':['A','B']}


def test_unambiguous_content_only():
    for text in ['A',' A\n','{"answer":"A"}','```json\n{"answer":"A"}\n```']:
        assert parse_answer(text,'stop',['A','B'])['value']=='A'
    for text in ['The answer is A','A or B','{"answer":"A","answer":"B"}','C','{"answer":"A","why":"yes"}']:
        assert parse_answer(text,'stop',['A','B'])['value'] is None
    assert parse_answer('A','length',['A','B'])['value'] is None
    assert parse_answer('{"answer":"A"}','end_turn',['A','B'])['value']=='A'


def test_gold_excluded_and_requests_bound_to_profiles():
    with pytest.raises(AssertionError): make_job('deepseek_official',{**Q,'answer':'A'},0)
    ds=request_body(make_job('deepseek_official',Q,0))
    assert ds['model']=='deepseek-flash' and ds['reasoning_effort']=='low'
    assert 'temperature' not in ds and ds['stream']
    first=request_body(make_job('kimi_nvidia',Q,0))
    second=request_body(make_job('kimi_nvidia',Q,1))
    assert first['seed']!=second['seed']


def test_conservative_peak_ledger_accounts_for_cache_and_output():
    assert peak_cny({'prompt_tokens':1000,'prompt_cache_hit_tokens':600,'prompt_cache_miss_tokens':400,'completion_tokens':100})==pytest.approx(.001624)


def test_budget_stops_before_any_network_call(monkeypatch,tmp_path):
    from experiments.aamas2027.run import Store
    from experiments.aamas2027_provider_pilot.run import Client
    client=Client('deepseek_official',{'DEEPSEEK_API_KEY':'synthetic'},Store(tmp_path/'calls.sqlite'))
    client.spent=10
    def forbidden(*args,**kwargs): raise AssertionError('Network must not be reached')
    monkeypatch.setattr('requests.post',forbidden)
    with pytest.raises(RuntimeError,match='BUDGET_STOP'): client.http(make_job('deepseek_official',Q,0))
    assert client.reserved==0 and client.stop.is_set()


def test_agent_finish_reason_comes_from_terminal_event():
    from experiments.aamas2027_provider_pilot.run import glm_answer
    events=[{'type':'assistant','message':{'model':'glm-5.3-flash','stop_reason':None,
             'content':[{'type':'text','text':'{"answer":"A"}'}]}},
            {'type':'result','is_error':False,'num_turns':1,'stop_reason':'end_turn','usage':{'output_tokens':8}}]
    text,finish,usage,fatal=glm_answer(events)
    assert not fatal and parse_answer(text,finish,['A','B'])['value']=='A'
    events[-1]['stop_reason']='max_tokens'
    text,finish,usage,fatal=glm_answer(events)
    assert parse_answer(text,finish,['A','B'])['status']=='TRUNCATED'
    events[0]['message']['model']='glm-5.3'
    assert glm_answer(events)[-1]
