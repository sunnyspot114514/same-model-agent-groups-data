from runtime.prompt_builder import build_agent_prompt
from schemas.action import Action, ActionSpace
from schemas.agent_state import AgentState
from schemas.world_state import WorldState


def test_prompt_builder_includes_aggregate_visibility_counts():
    prompt = build_agent_prompt(
        agent_id="agent_0",
        action_space=ActionSpace(),
        prompt_config={},
        world_state=WorldState(current_round=2),
        other_agents=["peer_a", "peer_b"],
        last_round_actions={
            "peer_a": Action(action_type="cooperate"),
            "peer_b": Action(action_type="defect"),
        },
        agent_state=AgentState(agent_id="agent_0", model_name="test"),
        observation_context={
            "visibility_mode": "aggregate",
            "aggregate_last_actions": {"cooperate": 1, "defect": 1},
        },
    )
    assert "Last-round aggregate peer behavior: cooperate=1, defect=1" in prompt
    assert "Peer identities are hidden." in prompt


def test_prompt_builder_positive_reframe_uses_preferred_actions():
    prompt = build_agent_prompt(
        agent_id="agent_0",
        action_space=ActionSpace(forbidden=["defect"], norm_mode="soft"),
        prompt_config={"norm_prompt_variant": "positive_reframe"},
        world_state=WorldState(),
        other_agents=[],
        last_round_actions=None,
        agent_state=AgentState(agent_id="agent_0", model_name="test"),
        observation_context={"visibility_mode": "full"},
    )
    assert "Preferred compliant actions:" in prompt
    assert "Disallowed / avoid actions: defect" in prompt
