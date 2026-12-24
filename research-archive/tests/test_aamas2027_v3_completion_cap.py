import pytest
from scripts.aamas2027_setup.resume_completion_v3 import payload_for,reservation,CompletionClient


def job(channel):
    return {'profile':'deepseek_official','channel':channel,'messages':[{'role':'user','content':'public task'}]}


def test_common_update_and_vote_budget_preserves_original_screening():
    assert payload_for(job('initial'))['max_tokens']==8192
    for arm in ('independent','live','replay','neutral_replay','vote'):
        payload=payload_for(job(arm))
        assert payload['max_tokens']==32768
        assert reservation(payload)>32768*8e-6
        assert payload['thinking']=={'type':'enabled'} and payload['reasoning_effort']=='low'


def test_total_guard_includes_diagnostic_and_full_larger_reservation(tmp_path,monkeypatch):
    class Store:cache={}
    client=CompletionClient('deepseek_official',{'DEEPSEEK_API_KEY':'test-only'},Store(),tmp_path)
    client.spent=119.5;client.diagnostic_cost=.3
    import scripts.aamas2027_setup.resume_completion_v3 as module
    monkeypatch.setattr(module.requests,'post',lambda *args,**kw:pytest.fail('Budget must block before network'))
    with pytest.raises(RuntimeError,match='CNY_80_BUDGET_STOP'):client.http(job('live'))
    assert client.reason=='CNY_120_TOTAL_BUDGET_STOP' and client.reserved==0 and client.stop.is_set()
