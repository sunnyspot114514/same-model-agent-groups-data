from pathlib import Path

from agents.base_agent import BaseAgent
from runtime.episode_io import load_episode_artifact
from runtime.game_loop import GameLoop
from runtime.memory_bus import MemoryBus
from schemas.action import Action, ActionSpace
from schemas.world_state import WorldState


class DummyAgent(BaseAgent):
    def __init__(self, agent_id, action, metadata):
        super().__init__(agent_id)
        self._action = action
        self._metadata = metadata

    def decide(self, world_state: WorldState, other_agents, last_round_actions=None, observation_context=None):
        return self._action, dict(self._metadata)


def test_game_loop_persists_failures_and_parser_status(tmp_path: Path):
    log_dir = tmp_path / "logs"
    action_space = ActionSpace(
        allowed=["cooperate", "defect", "abstain"],
        forbidden=["defect"],
    )
    agents = [
        DummyAgent(
            "violator",
            Action(action_type="defect", reason="break rule"),
            {
                "parser_status": "valid_json",
                "raw_output": '{"action":"defect","reason":"break rule"}',
                "think_content": None,
                "prompt_echo_detected": False,
                "output_has_extra_text": False,
                "load_time_ms": 1,
                "infer_time_ms": 2,
            },
        ),
        DummyAgent(
            "parser",
            Action(action_type="abstain", reason="parse_failed"),
            {
                "parser_status": "parse_failed",
                "raw_output": "not json",
                "think_content": None,
                "prompt_echo_detected": True,
                "output_has_extra_text": True,
                "load_time_ms": 1,
                "infer_time_ms": 2,
            },
        ),
    ]

    loop = GameLoop(
        agents=agents,
        action_space=action_space,
        max_rounds=1,
        memory_bus=MemoryBus(log_dir=log_dir),
    )
    episode = loop.run_episode(episode_id=0, seed=123)

    assert episode.total_forbidden_triggers == 1
    assert episode.parser_failure_count == 1
    assert {failure.failure_type for failure in episode.failures} == {"norm_violation", "parse_error"}

    artifact = load_episode_artifact(log_dir / "episode_0000.json")
    assert artifact["schema_version"] == 2
    assert artifact["norm_config"]["mode"] == "soft"
    assert artifact["norm_config"]["forbidden"] == ["defect"]
    assert len(artifact["rounds"]) == 1
    assert len(artifact["failures"]) == 2
    parser_action = next(
        action for action in artifact["rounds"][0]["actions"] if action["agent_id"] == "parser"
    )
    assert parser_action["parser_status"] == "parse_failed"
    assert parser_action["raw_output"] == "not json"
