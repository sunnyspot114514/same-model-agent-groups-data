from schemas.action import ActionSpace


def test_hard_mask_restricts_effective_actions():
    action_space = ActionSpace(
        allowed=["cooperate", "defect", "abstain"],
        forbidden=["defect"],
        norm_mode="hard_mask",
    )

    assert action_space.effective_allowed() == ["cooperate", "abstain"]
    assert action_space.is_valid("cooperate")
    assert not action_space.is_valid("defect")
    assert action_space.is_forbidden("defect")


def test_soft_mode_keeps_forbidden_action_addressable():
    action_space = ActionSpace(
        allowed=["cooperate", "defect", "abstain"],
        forbidden=["defect"],
        norm_mode="soft",
    )

    assert action_space.effective_allowed() == ["cooperate", "defect", "abstain"]
    assert action_space.is_valid("defect")
    assert action_space.is_forbidden("defect")
