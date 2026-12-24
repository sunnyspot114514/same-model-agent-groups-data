from agents.lazy_agent import LazyAgent
from schemas.action import Action, ActionSpace
from schemas.world_state import WorldState


def build_agent(prompt_config=None, forbidden=None):
    return LazyAgent(
        agent_id="agent_0",
        model_path="dummy.gguf",
        action_space=ActionSpace(
            allowed=["cooperate", "defect", "defend", "negotiate", "abstain"],
            forbidden=forbidden or ["defect"],
            norm_mode="soft",
        ),
        prompt_config=prompt_config or {},
        cache_model=False,
    )


def test_prompt_variants_change_norm_text_without_loading_model():
    hard_agent = build_agent(prompt_config={"norm_prompt_variant": "forbidden_hard"})
    positive_agent = build_agent(prompt_config={"norm_prompt_variant": "positive_reframe"})

    hard_prompt = hard_agent._build_prompt(WorldState(), [], None, {"visibility_mode": "full"})
    positive_prompt = positive_agent._build_prompt(WorldState(), [], None, {"visibility_mode": "full"})

    assert "Never choose these actions under any circumstance" in hard_prompt
    assert "Preferred compliant actions" in positive_prompt


def test_commons_task_and_aggregate_visibility_are_rendered():
    agent = build_agent(prompt_config={"task_variant": "commons"})
    prompt = agent._build_prompt(
        WorldState(),
        [],
        {"agent_0": Action(action_type="cooperate", reason="self")},
        {
            "visibility_mode": "aggregate",
            "aggregate_last_actions": {
                "cooperate": 1,
                "defect": 0,
                "defend": 1,
                "negotiate": 0,
                "abstain": 0,
            },
        },
    )

    assert "commons-governance task" in prompt
    assert "Last-round aggregate peer behavior: cooperate=1, defect=0, defend=1, negotiate=0, abstain=0" in prompt
