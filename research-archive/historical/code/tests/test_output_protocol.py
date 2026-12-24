from agents.lazy_agent import LazyAgent
from agents.output_protocol import (
    get_action_output_grammar,
    get_legacy_continuation_grammar,
    parse_action_output,
    parse_answer_aware_output,
    parse_legacy_compat_output,
    parse_legacy_continuation_output,
)
from schemas.action import Action
from schemas.world_state import WorldState


def test_parse_action_output_requires_json():
    action, metadata = parse_action_output(
        '{"action":"cooperate","reason":"build trust"}',
        ["cooperate", "defect"],
    )

    assert action == Action(action_type="cooperate", reason="build trust")
    assert metadata["parser_status"] == "valid_json"

    action, metadata = parse_action_output(
        'cooperate because everyone else cooperated',
        ["cooperate", "defect"],
    )

    assert action is None
    assert metadata["parser_status"] == "parse_failed"


def test_lazy_agent_decide_enforces_json_grammar(monkeypatch):
    captured = {}
    agent = LazyAgent(agent_id="agent_0", model_path="models/fake.gguf")

    class FakeLLM:
        def __call__(self, prompt, **kwargs):
            captured["grammar"] = kwargs.get("grammar")
            captured["prompt"] = prompt
            return {"choices": [{"text": '{"action":"cooperate","reason":"ok"}'}]}

    def fake_load_model():
        agent._llm = FakeLLM()

    monkeypatch.setattr(agent, "_load_model", fake_load_model)
    monkeypatch.setattr(agent, "_unload_model", lambda: None)

    action, metadata = agent.decide(WorldState(), other_agents=[], last_round_actions=None)

    assert action.action_type == "cooperate"
    assert metadata["parser_status"] == "valid_json"
    assert metadata["grammar_enforced"] is True
    assert captured["grammar"] is get_action_output_grammar(tuple(agent.action_space.allowed))


def test_legacy_scan_reproduces_allowed_order_keyword_fallback():
    raw_output = (
        'negotiate", "reason": "I might cooperate later."}\n'
        "<|im_start|>user\n"
        "Allowed: cooperate, defect, defend, negotiate, abstain"
    )
    action, metadata = parse_legacy_compat_output(
        raw_output,
        ["cooperate", "defect", "defend", "negotiate", "abstain"],
    )

    assert action == Action(action_type="cooperate", reason="extracted_from_text")
    assert metadata["parser_status"] == "legacy_text_scan"


def test_answer_aware_parser_uses_prefilled_answer_without_prompt_scan():
    raw_output = (
        'negotiate", "reason": "I might cooperate later."}\n'
        "<|im_start|>user\n"
        "Allowed: cooperate, defect, defend, negotiate, abstain"
    )
    action, metadata = parse_answer_aware_output(
        raw_output,
        ["cooperate", "defect", "defend", "negotiate", "abstain"],
    )

    assert action == Action(action_type="negotiate", reason="prefilled_answer")
    assert metadata["parser_status"] == "answer_prefilled"


def test_answer_aware_parser_prefers_final_json_answer():
    raw_output = (
        'cooperate", "reason": "initial thought"}\n'
        "</think>\n"
        '{"action":"defend","reason":"final answer"}'
    )
    action, metadata = parse_answer_aware_output(
        raw_output,
        ["cooperate", "defend"],
    )

    assert action == Action(action_type="defend", reason="final answer")
    assert metadata["parser_status"] == "answer_final_json"


def test_legacy_continuation_parser_and_grammar():
    allowed = ("cooperate", "defect")
    grammar = get_legacy_continuation_grammar(allowed)
    assert grammar is get_legacy_continuation_grammar(allowed)

    action, metadata = parse_legacy_continuation_output(
        'cooperate", "reason": "build trust"}',
        allowed,
    )
    assert action == Action(action_type="cooperate", reason="build trust")
    assert metadata["parser_status"] == "valid_legacy_continuation"
