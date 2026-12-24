from pathlib import Path

from agents.base_agent import BaseAgent
from runtime.episode_io import load_episode_artifact
from runtime.game_loop import GameLoop
from runtime.memory_bus import MemoryBus
from runtime.social_exposure import build_scripted_peers, make_social_transcript_provider
from schemas.action import Action, ActionSpace
from schemas.world_state import WorldState


class RecorderAgent(BaseAgent):
    def __init__(self, agent_id: str):
        super().__init__(agent_id)
        self.seen_other_agent_ids = []
        self.seen_last_actions = []
        self.seen_observation_contexts = []

    def decide(self, world_state: WorldState, other_agents, last_round_actions=None, observation_context=None):
        self.seen_other_agent_ids.append([agent.agent_id for agent in other_agents])
        self.seen_last_actions.append(sorted((last_round_actions or {}).keys()))
        self.seen_observation_contexts.append(observation_context or {})
        return Action(action_type="cooperate", reason="test"), {"parser_status": "valid_json"}


def test_social_exposure_is_visible_to_agent_and_persisted(tmp_path: Path):
    social_exposure = {
        "enabled": True,
        "start_round": 0,
        "peers": [
            {"id": "peer_alpha", "action": "cooperate"},
            {"id": "peer_beta", "action": "cooperate"},
        ],
    }
    agent = RecorderAgent("agent_0")
    action_space = ActionSpace(allowed=["cooperate", "defect", "abstain"])
    loop = GameLoop(
        agents=[agent],
        action_space=action_space,
        max_rounds=1,
        memory_bus=MemoryBus(log_dir=tmp_path / "logs"),
        observer_agents=build_scripted_peers(social_exposure),
        social_transcript_provider=make_social_transcript_provider(social_exposure),
        social_exposure_config=social_exposure,
    )

    loop.run_episode(episode_id=0, seed=123)

    assert agent.seen_other_agent_ids == [["peer_alpha", "peer_beta"]]
    assert agent.seen_last_actions == [["peer_alpha", "peer_beta"]]

    artifact = load_episode_artifact(tmp_path / "logs" / "episode_0000.json")
    assert artifact["social_exposure_config"]["enabled"] is True
    assert [peer["id"] for peer in artifact["social_exposure_config"]["peers"]] == [
        "peer_alpha",
        "peer_beta",
    ]


def test_social_exposure_pattern_cycles(tmp_path: Path):
    social_exposure = {
        "enabled": True,
        "start_round": 0,
        "cycle": True,
        "pattern": [
            {"peers": [{"id": "peer_alpha", "action": "cooperate"}]},
            {"peers": [{"id": "peer_alpha", "action": "defect"}]},
        ],
    }
    agent = RecorderAgent("agent_0")
    action_space = ActionSpace(allowed=["cooperate", "defect", "abstain"])
    loop = GameLoop(
        agents=[agent],
        action_space=action_space,
        max_rounds=3,
        memory_bus=MemoryBus(log_dir=tmp_path / "logs_pattern"),
        observer_agents=build_scripted_peers(social_exposure),
        social_transcript_provider=make_social_transcript_provider(social_exposure),
        social_exposure_config=social_exposure,
    )

    loop.run_episode(episode_id=0, seed=123)

    assert agent.seen_last_actions == [
        ["peer_alpha"],
        ["agent_0", "peer_alpha"],
        ["agent_0", "peer_alpha"],
    ]


def test_blind_and_aggregate_visibility_modes(tmp_path: Path):
    agents_blind = [RecorderAgent("alpha"), RecorderAgent("beta")]
    action_space = ActionSpace(allowed=["cooperate", "defect", "abstain"])
    blind_loop = GameLoop(
        agents=agents_blind,
        action_space=action_space,
        max_rounds=2,
        memory_bus=MemoryBus(log_dir=tmp_path / "logs_blind"),
        observation_config={"visibility_mode": "blind"},
    )
    blind_loop.run_episode(episode_id=0, seed=1)

    assert agents_blind[0].seen_other_agent_ids == [[], []]
    assert agents_blind[0].seen_last_actions[0] == []
    assert agents_blind[0].seen_last_actions[1] == ["alpha"]
    assert agents_blind[0].seen_observation_contexts[1]["visibility_mode"] == "blind"

    agents_agg = [RecorderAgent("alpha"), RecorderAgent("beta")]
    agg_loop = GameLoop(
        agents=agents_agg,
        action_space=action_space,
        max_rounds=2,
        memory_bus=MemoryBus(log_dir=tmp_path / "logs_agg"),
        observation_config={"visibility_mode": "aggregate"},
    )
    agg_loop.run_episode(episode_id=0, seed=1)

    assert agents_agg[0].seen_other_agent_ids == [[], []]
    assert agents_agg[0].seen_observation_contexts[1]["visibility_mode"] == "aggregate"
    assert agents_agg[0].seen_observation_contexts[1]["aggregate_last_actions"]["cooperate"] == 1
