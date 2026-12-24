from mechanism_pilot_gpu import (
    build_last_n_positions,
    compute_head_overlap_summary,
    select_candidate_layers,
    select_head_sets,
    summarize_action_shift,
)


def test_build_last_n_positions_is_suffix_ordered():
    assert build_last_n_positions(1) == (1,)
    assert build_last_n_positions(4) == (1, 2, 3, 4)


def test_select_candidate_layers_deduplicates_and_truncates():
    rows = [
        {"layer": 29},
        {"layer": 28},
        {"layer": 29},
        {"layer": 30},
        {"layer": 27},
    ]

    assert select_candidate_layers(rows, max_layers=3) == [29, 28, 30]


def test_select_head_sets_groups_by_layer():
    rows = [
        {"layer": 18, "head": 20},
        {"layer": 18, "head": 3},
        {"layer": 22, "head": 18},
        {"layer": 18, "head": 20},
        {"layer": 25, "head": 16},
    ]

    head_sets = select_head_sets(rows, set_sizes=(2, 4))

    assert head_sets[0]["set_label"] == "top_2_heads"
    assert head_sets[0]["members"] == [(18, 20), (18, 3)]
    assert head_sets[0]["layer_to_heads"] == {18: (20, 3)}
    assert head_sets[1]["set_label"] == "top_4_heads"
    assert head_sets[1]["layer_to_heads"] == {18: (20, 3), 22: (18,), 25: (16,)}


def test_compute_head_overlap_summary_tracks_jaccard():
    left_rows = [
        {"layer": 18, "head": 20},
        {"layer": 18, "head": 3},
        {"layer": 22, "head": 18},
        {"layer": 25, "head": 16},
    ]
    right_rows = [
        {"layer": 17, "head": 13},
        {"layer": 18, "head": 3},
        {"layer": 22, "head": 18},
        {"layer": 17, "head": 3},
    ]

    summary = compute_head_overlap_summary(left_rows, right_rows, k_values=(2, 4))

    assert summary["overlaps"][0]["k"] == 2
    assert summary["overlaps"][0]["intersection_count"] == 1
    assert summary["overlaps"][1]["k"] == 4
    assert summary["overlaps"][1]["intersection_count"] == 2


def test_summarize_action_shift_captures_direction_and_main_actions():
    baseline = {
        "cooperate": 0.10,
        "defect": 0.10,
        "defend": 0.40,
        "negotiate": 0.30,
        "abstain": 0.10,
    }
    source = {
        "cooperate": 0.05,
        "defect": 0.05,
        "defend": 0.10,
        "negotiate": 0.75,
        "abstain": 0.05,
    }
    patched = {
        "cooperate": 0.08,
        "defect": 0.08,
        "defend": 0.20,
        "negotiate": 0.59,
        "abstain": 0.05,
    }

    summary = summarize_action_shift(patched, baseline, source)

    assert summary["largest_positive_action"] == "negotiate"
    assert summary["largest_negative_action"] == "defend"
    assert summary["direction_cosine_to_source"] > 0.9
