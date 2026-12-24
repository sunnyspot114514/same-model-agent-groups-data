import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("analysis_core", Path(__file__).resolve().parents[1] / "scripts/aamas2027_setup/analyze_core.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_individual_entropy_is_not_agreement():
    # Three individually deterministic agents choose three different actions.
    m = module.group_measures(np.tile([0, 1, 2], (12, 1)))
    assert m["entropy"] == 0 and m["late"] == 0 and m["persistence"] == 1
    # All three switch together: high temporal entropy and perfect agreement.
    m = module.group_measures(np.array([[t % 5] * 3 for t in range(12)]))
    assert m["entropy"] > 2 and m["late"] == 1


def test_missing_action_bounds_and_no_false_abstention():
    m = module.group_measures(np.tile([4, 4, -1], (12, 1)))
    assert np.isclose(m["late"], 1 / 3) and m["late_upper"] == 1
    assert np.isclose(m["late_valid_conditional"], 1) and m["any_invalid"]


def test_cross_episode_separates_global_preference_from_coupling():
    aligned = [np.tile([a, a, a], (12, 1)) for a in range(5)]
    # Same menu/history stratum, distinct group-specific action conventions.
    assert module.cross_episode(aligned, [0, 10, 20, 30, 40]) == 0
    constant = [np.zeros((12, 3), dtype=int) for _ in range(5)]
    assert module.cross_episode(constant, [0, 10, 20, 30, 40]) == 1


def test_adjustment_and_zero_event_bound():
    assert np.allclose(module.holm([.01, .03, .9]), [.03, .06, .9])
    assert module.signflip(np.zeros(60)) == 1
    assert np.isclose(module.event_bounds(0, 60)["upper_one_sided_95"], 1 - .05 ** (1 / 60))
    zero = module.uncertainty(np.zeros(60), -1, 1)
    assert zero["bootstrap_ci"] == [0, 0]
    assert zero["ci"][0] < -.04 and zero["ci"][1] > .04
