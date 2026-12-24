"""Check attainable null-label completions and exact sensitivity primitives."""
import itertools

from scripts.aamas2027_setup.review_diagnostics_v3 import attainable_agreement_upper, holm
from scripts.aamas2027_setup.verify_v3_numeric import exact_tail, outcomes


def test_attainable_bound_matches_all_three_agent_completions():
    alphabet = ('A', 'B', 'C')
    for labels in itertools.product((*alphabet, None), repeat=3):
        unknown = [i for i, value in enumerate(labels) if value is None]
        maximum = 0.
        for replacement in itertools.product(alphabet, repeat=len(unknown)):
            completed = list(labels)
            for index, value in zip(unknown, replacement):
                completed[index] = value
            maximum = max(maximum, outcomes(completed, 'A')['agreement'])
        assert attainable_agreement_upper(list(labels)) == maximum
    assert attainable_agreement_upper([None, 'D', 'A']) == 1 / 3
    assert outcomes([None, 'D', 'A'], 'A')['agreement_upper'] == 2 / 3


def test_exact_integer_tail_matches_exhaustive_signs():
    for values in ([0, 1, 2, -3], [1, 1, -1, 3], [0, 0], [1, 2, 3]):
        totals = [sum(v * s for v, s in zip(values, signs))
                  for signs in itertools.product((-1, 1), repeat=len(values))]
        expected = sum(abs(total) >= abs(sum(values)) for total in totals) / len(totals)
        assert exact_tail(values) == expected


def test_holm_preserves_input_order_and_running_maximum():
    assert holm([.04, .001, .02, 1.]) == [.08, .004, .06, 1.]
    assert holm([1.] * 8) == [1.] * 8
