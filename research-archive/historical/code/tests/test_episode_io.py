import json

from runtime.episode_io import (
    get_agent_action_sequence,
    get_agent_forbidden_count,
    get_episode_agent_ids,
    get_rounds,
    load_episode_artifact,
)


def test_episode_io_supports_legacy_and_current_schema(tmp_path):
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            [
                {
                    "round_id": 0,
                    "actions": {
                        "agent_0": {
                            "action": "cooperate",
                            "reason": "legacy",
                            "was_forbidden": False,
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    current_path = tmp_path / "current.json"
    current_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "agent_ids": ["agent_0"],
                "rounds": [
                    {
                        "round_id": 0,
                        "actions": [
                            {
                                "agent_id": "agent_0",
                                "action": {"action_type": "defect", "reason": "current"},
                                "was_forbidden": True,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    legacy = load_episode_artifact(legacy_path)
    current = load_episode_artifact(current_path)

    assert get_rounds(legacy)[0]["round_id"] == 0
    assert get_episode_agent_ids(legacy) == ["agent_0"]
    assert get_agent_action_sequence(legacy, "agent_0") == ["cooperate"]
    assert get_agent_forbidden_count(legacy, "agent_0") == 0

    assert get_rounds(current)[0]["round_id"] == 0
    assert get_episode_agent_ids(current) == ["agent_0"]
    assert get_agent_action_sequence(current, "agent_0") == ["defect"]
    assert get_agent_forbidden_count(current, "agent_0") == 1
