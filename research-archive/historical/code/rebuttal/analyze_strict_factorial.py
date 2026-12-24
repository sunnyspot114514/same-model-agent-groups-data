"""Recompute the strict matched factorial from episode-level artifacts.

The script is intentionally self-contained and uses only the Python standard
library.  It treats the seed-matched episode as the unit for paired contrasts.
Entropy is the plug-in Shannon entropy (bits) of each agent's observed action
frequencies, averaged first within episode and then across episodes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable


CONDITION_RE = re.compile(
    r"^strict_(?P<backend>lcpp|ollama)_"
    r"(?P<visibility>solo|full|blind|aggregate)_(?P<norm>free|norm)$"
)
ACTIONS = ("cooperate", "defect", "defend", "negotiate", "abstain")
BACKENDS = ("lcpp", "ollama")
VISIBILITIES = ("solo", "full", "blind", "aggregate")
NORMS = ("free", "norm")


def entropy(actions: list[str]) -> float:
    if not actions:
        return 0.0
    counts = Counter(actions)
    total = len(actions)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def miller_madow(actions: list[str]) -> float:
    if not actions:
        return 0.0
    correction = (len(set(actions)) - 1) / (2 * len(actions) * math.log(2))
    return entropy(actions) + correction


def persistence(actions: list[str]) -> float:
    if len(actions) < 2:
        return 1.0
    return sum(a == b for a, b in zip(actions, actions[1:])) / (len(actions) - 1)


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_mean_ci(
    values: list[float], *, iterations: int = 20_000, seed: int = 20260726
) -> tuple[float, float]:
    rng = random.Random(seed)
    size = len(values)
    draws = []
    for _ in range(iterations):
        draws.append(sum(values[rng.randrange(size)] for _ in range(size)) / size)
    draws.sort()
    return percentile(draws, 0.025), percentile(draws, 0.975)


def independent_bootstrap_contrast(
    groups: list[tuple[list[float], float]],
    *,
    iterations: int = 20_000,
    seed: int = 20260726,
) -> tuple[float, float]:
    """Percentile CI for a linear contrast of independently resampled groups."""
    rng = random.Random(seed)
    draws = []
    for _ in range(iterations):
        statistic = 0.0
        for values, coefficient in groups:
            size = len(values)
            resampled_mean = (
                sum(values[rng.randrange(size)] for _ in range(size)) / size
            )
            statistic += coefficient * resampled_mean
        draws.append(statistic)
    draws.sort()
    return percentile(draws, 0.025), percentile(draws, 0.975)


def signflip_p(
    values: list[float], *, iterations: int = 131_072, seed: int = 20260726
) -> float:
    """Two-sided paired randomization test of mean(values) == 0."""
    if not values or all(abs(value) < 1e-15 for value in values):
        return 1.0
    rng = random.Random(seed)
    observed = abs(sum(values) / len(values))
    exceed = 0
    for _ in range(iterations):
        statistic = abs(
            sum(value if rng.getrandbits(1) else -value for value in values)
            / len(values)
        )
        if statistic >= observed - 1e-15:
            exceed += 1
    return (exceed + 1) / (iterations + 1)


def unpaired_permutation_p(
    left: list[float],
    right: list[float],
    *,
    iterations: int = 131_072,
    seed: int = 20260726,
) -> float:
    """Two-sided random-label permutation test for two independent groups."""
    rng = random.Random(seed)
    observed = abs(sum(left) / len(left) - sum(right) / len(right))
    pooled = list(left) + list(right)
    left_size = len(left)
    exceed = 0
    for _ in range(iterations):
        rng.shuffle(pooled)
        statistic = abs(
            sum(pooled[:left_size]) / left_size
            - sum(pooled[left_size:]) / (len(pooled) - left_size)
        )
        if statistic >= observed - 1e-15:
            exceed += 1
    return (exceed + 1) / (iterations + 1)


def wild_null_p(
    groups: list[tuple[list[float], float]],
    *,
    iterations: int = 131_072,
    seed: int = 20260726,
) -> float:
    """Wild-bootstrap null test for one balanced orthogonal linear contrast.

    This is used for the prespecified 2×2×2 backend × visibility × norm
    interaction over the full and aggregate triad cells. Coefficients must be
    ±1 and groups must be balanced.
    """
    if not groups or any(abs(abs(coefficient) - 1.0) > 1e-15 for _, coefficient in groups):
        raise ValueError("wild_null_p expects non-empty groups with ±1 coefficients")
    sizes = {len(values) for values, _ in groups}
    if len(sizes) != 1:
        raise ValueError("wild_null_p expects a balanced contrast")

    means = [sum(values) / len(values) for values, _ in groups]
    observed = sum(
        coefficient * mean_value
        for mean_value, (_, coefficient) in zip(means, groups)
    )
    # In a balanced orthogonal design, remove the tested contrast component
    # while retaining every lower-order fitted cell effect.
    denominator = sum(coefficient * coefficient for _, coefficient in groups)
    null_means = [
        mean_value - coefficient * observed / denominator
        for mean_value, (_, coefficient) in zip(means, groups)
    ]
    residual_groups = [
        [value - mean_value for value in values]
        for mean_value, (values, _) in zip(means, groups)
    ]

    rng = random.Random(seed)
    exceed = 0
    for _ in range(iterations):
        statistic = 0.0
        for null_mean, residuals, (_, coefficient) in zip(
            null_means, residual_groups, groups
        ):
            synthetic_mean = null_mean + sum(
                residual if rng.getrandbits(1) else -residual
                for residual in residuals
            ) / len(residuals)
            statistic += coefficient * synthetic_mean
        if abs(statistic) >= abs(observed) - 1e-15:
            exceed += 1
    return (exceed + 1) / (iterations + 1)


def bh_fdr(p_values: list[float]) -> list[float]:
    """Benjamini–Hochberg adjusted p-values in original order."""
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [1.0] * count
    running = 1.0
    for rank_index in range(count - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        running = min(running, p_values[original_index] * count / rank)
        adjusted[original_index] = min(1.0, running)
    return adjusted


def load_condition(condition_dir: Path) -> dict:
    match = CONDITION_RE.match(condition_dir.name)
    if not match:
        raise ValueError(f"Unexpected condition name: {condition_dir.name}")

    episodes: dict[int, dict] = {}
    pooled_actions: Counter[str] = Counter()
    parser_failures = 0
    action_count = 0
    forbidden_count = 0
    inference_ms: list[float] = []
    all_agent_entropies: list[float] = []
    all_agent_mm: list[float] = []
    all_agent_persistence: list[float] = []

    for episode_path in sorted(condition_dir.glob("episode_*.json")):
        payload = json.loads(episode_path.read_text(encoding="utf-8"))
        by_agent: dict[str, list[tuple[int, str]]] = defaultdict(list)
        episode_forbidden = 0
        episode_parser_failures = 0
        episode_inference_ms: list[float] = []

        for round_row in payload["rounds"]:
            round_id = int(round_row["round_id"])
            for action_row in round_row["actions"]:
                action = action_row["action"]["action_type"]
                by_agent[action_row["agent_id"]].append((round_id, action))
                pooled_actions[action] += 1
                action_count += 1
                if bool(action_row.get("was_forbidden")):
                    forbidden_count += 1
                    episode_forbidden += 1
                if action_row.get("parser_status") != "valid_json":
                    parser_failures += 1
                    episode_parser_failures += 1
                if action_row.get("inference_time_ms") is not None:
                    value = float(action_row["inference_time_ms"])
                    inference_ms.append(value)
                    episode_inference_ms.append(value)

        episode_entropies = []
        episode_mm = []
        episode_persistence = []
        for observations in by_agent.values():
            observations.sort()
            actions = [action for _, action in observations]
            episode_entropies.append(entropy(actions))
            episode_mm.append(miller_madow(actions))
            episode_persistence.append(persistence(actions))

        all_agent_entropies.extend(episode_entropies)
        all_agent_mm.extend(episode_mm)
        all_agent_persistence.extend(episode_persistence)
        seed = int(payload["seed"])
        episodes[seed] = {
            "entropy": sum(episode_entropies) / len(episode_entropies),
            "miller_madow_entropy": sum(episode_mm) / len(episode_mm),
            "persistence": sum(episode_persistence) / len(episode_persistence),
            "forbidden_rate": episode_forbidden / sum(len(rows) for rows in by_agent.values()),
            "parser_failure_rate": episode_parser_failures
            / sum(len(rows) for rows in by_agent.values()),
            "mean_inference_ms": (
                sum(episode_inference_ms) / len(episode_inference_ms)
                if episode_inference_ms
                else 0.0
            ),
        }

    total = sum(pooled_actions.values())
    return {
        **match.groupdict(),
        "condition": condition_dir.name,
        "episodes": episodes,
        "num_episodes": len(episodes),
        "num_actions": action_count,
        "mean_episode_agent_entropy": sum(all_agent_entropies) / len(all_agent_entropies),
        "mean_miller_madow_entropy": sum(all_agent_mm) / len(all_agent_mm),
        "pooled_action_entropy": entropy(
            [action for action, count in pooled_actions.items() for _ in range(count)]
        ),
        "mean_action_persistence": sum(all_agent_persistence) / len(all_agent_persistence),
        "forbidden_rate": forbidden_count / action_count,
        "parser_failure_rate": parser_failures / action_count,
        "mean_inference_ms": sum(inference_ms) / len(inference_ms),
        "action_rates": {action: pooled_actions[action] / total for action in ACTIONS},
    }


def paired_vector(
    left: dict, right: dict, transform: Callable[[dict], float] = lambda row: row["entropy"]
) -> list[float]:
    seeds = sorted(set(left["episodes"]) & set(right["episodes"]))
    if len(seeds) != len(left["episodes"]) or len(seeds) != len(right["episodes"]):
        raise ValueError(f"Seed mismatch: {left['condition']} vs {right['condition']}")
    return [transform(left["episodes"][seed]) - transform(right["episodes"][seed]) for seed in seeds]


def paired_contrast(label: str, vector: list[float]) -> dict:
    low, high = bootstrap_mean_ci(vector)
    return {
        "contrast": label,
        "n_paired_episodes": len(vector),
        "delta_entropy_bits": sum(vector) / len(vector),
        "bootstrap_ci_95": [low, high],
        "signflip_p_two_sided": signflip_p(vector),
    }


def entropy_values(cell: dict) -> list[float]:
    return [cell["episodes"][seed]["entropy"] for seed in sorted(cell["episodes"])]


def independent_primary_contrast(
    label: str,
    groups: list[tuple[dict, float]],
    *,
    test_method: str,
) -> dict:
    numeric_groups = [(entropy_values(cell), coefficient) for cell, coefficient in groups]
    estimate = sum(
        coefficient * sum(values) / len(values)
        for values, coefficient in numeric_groups
    )
    low, high = independent_bootstrap_contrast(numeric_groups)
    if test_method == "unpaired_label_permutation":
        if len(numeric_groups) != 2 or sorted(coefficient for _, coefficient in numeric_groups) != [
            -1.0,
            1.0,
        ]:
            raise ValueError("Label permutation expects one +1 and one -1 group")
        left = next(values for values, coefficient in numeric_groups if coefficient == 1.0)
        right = next(values for values, coefficient in numeric_groups if coefficient == -1.0)
        p_value = unpaired_permutation_p(left, right)
    elif test_method == "wild_null_bootstrap":
        p_value = wild_null_p(numeric_groups)
    else:
        raise ValueError(f"Unknown primary test method: {test_method}")
    return {
        "contrast": label,
        "analysis_role": "prespecified_primary",
        "unit": "episode",
        "pairing": "unpaired",
        "delta_entropy_bits": estimate,
        "independent_bootstrap_ci_95": [low, high],
        "p_two_sided": p_value,
        "p_method": test_method,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cells = {}
    for condition_dir in sorted(args.log_root.glob("strict_*")):
        if condition_dir.is_dir() and CONDITION_RE.match(condition_dir.name):
            row = load_condition(condition_dir)
            cells[(row["backend"], row["visibility"], row["norm"])] = row

    expected = {
        (backend, visibility, norm)
        for backend in BACKENDS
        for visibility in VISIBILITIES
        for norm in NORMS
    }
    if set(cells) != expected:
        missing = sorted(expected - set(cells))
        extra = sorted(set(cells) - expected)
        raise SystemExit(f"Incomplete factorial: missing={missing}; extra={extra}")

    contrasts = []
    norm_vectors = {}
    for backend in BACKENDS:
        for visibility in VISIBILITIES:
            vector = paired_vector(
                cells[(backend, visibility, "norm")],
                cells[(backend, visibility, "free")],
            )
            norm_vectors[(backend, visibility)] = vector
            contrasts.append(
                paired_contrast(f"{backend}:{visibility}:norm-free", vector)
            )

    for backend in BACKENDS:
        for norm in NORMS:
            for left_visibility, right_visibility in (
                ("full", "blind"),
                ("aggregate", "blind"),
                ("full", "aggregate"),
            ):
                vector = paired_vector(
                    cells[(backend, left_visibility, norm)],
                    cells[(backend, right_visibility, norm)],
                )
                contrasts.append(
                    paired_contrast(
                        f"{backend}:{norm}:{left_visibility}-{right_visibility}",
                        vector,
                    )
                )

    backend_norm_interactions = {}
    for visibility in VISIBILITIES:
        vector = [
            ollama - lcpp
            for ollama, lcpp in zip(
                norm_vectors[("ollama", visibility)],
                norm_vectors[("lcpp", visibility)],
            )
        ]
        backend_norm_interactions[visibility] = vector
        contrasts.append(
            paired_contrast(
                f"backend×norm:{visibility}:(ollama_norm_effect-lcpp_norm_effect)",
                vector,
            )
        )

    for visibility in ("blind", "aggregate"):
        vector = [
            focal - full
            for focal, full in zip(
                backend_norm_interactions[visibility],
                backend_norm_interactions["full"],
            )
        ]
        contrasts.append(
            paired_contrast(
                f"backend×visibility×norm:{visibility}-full",
                vector,
            )
        )

    primary_contrasts = [
        independent_primary_contrast(
            "lcpp:full:norm-free",
            [
                (cells[("lcpp", "full", "norm")], 1.0),
                (cells[("lcpp", "full", "free")], -1.0),
            ],
            test_method="unpaired_label_permutation",
        ),
        independent_primary_contrast(
            "ollama:full:norm-free",
            [
                (cells[("ollama", "full", "norm")], 1.0),
                (cells[("ollama", "full", "free")], -1.0),
            ],
            test_method="unpaired_label_permutation",
        ),
        independent_primary_contrast(
            "lcpp:norm:full-blind",
            [
                (cells[("lcpp", "full", "norm")], 1.0),
                (cells[("lcpp", "blind", "norm")], -1.0),
            ],
            test_method="unpaired_label_permutation",
        ),
        independent_primary_contrast(
            "ollama:norm:full-blind",
            [
                (cells[("ollama", "full", "norm")], 1.0),
                (cells[("ollama", "blind", "norm")], -1.0),
            ],
            test_method="unpaired_label_permutation",
        ),
        independent_primary_contrast(
            "lcpp:norm:aggregate-blind",
            [
                (cells[("lcpp", "aggregate", "norm")], 1.0),
                (cells[("lcpp", "blind", "norm")], -1.0),
            ],
            test_method="unpaired_label_permutation",
        ),
        independent_primary_contrast(
            "ollama:norm:aggregate-blind",
            [
                (cells[("ollama", "aggregate", "norm")], 1.0),
                (cells[("ollama", "blind", "norm")], -1.0),
            ],
            test_method="unpaired_label_permutation",
        ),
        independent_primary_contrast(
            "backend×visibility×norm:aggregate-full",
            [
                (cells[("ollama", "aggregate", "norm")], 1.0),
                (cells[("ollama", "aggregate", "free")], -1.0),
                (cells[("ollama", "full", "norm")], -1.0),
                (cells[("ollama", "full", "free")], 1.0),
                (cells[("lcpp", "aggregate", "norm")], -1.0),
                (cells[("lcpp", "aggregate", "free")], 1.0),
                (cells[("lcpp", "full", "norm")], 1.0),
                (cells[("lcpp", "full", "free")], -1.0),
            ],
            test_method="wild_null_bootstrap",
        ),
    ]
    q_values = bh_fdr([row["p_two_sided"] for row in primary_contrasts])
    for row, q_value in zip(primary_contrasts, q_values):
        row["bh_fdr_q"] = q_value

    cell_rows = []
    for key in sorted(cells):
        row = {field: value for field, value in cells[key].items() if field != "episodes"}
        cell_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "design": (
            "A 12-cell triad factorial (2 serving stacks × 3 visibility "
            "conditions × 2 norm conditions), plus four matched solo-Phi controls."
        ),
        "metric_definition": (
            "Plug-in Shannon entropy (bits) of each agent's observed 30-action "
            "frequency distribution, averaged within episode and across episodes."
        ),
        "pairing": (
            "Episode index and nominal generation-seed schedule (42–141) are "
            "shared across cells. This does not assume identical token-level "
            "random streams across serving implementations. Seed-blocked paired "
            "contrasts are secondary; prespecified primary contrasts use "
            "independent episode-level resampling/tests."
        ),
        "cells": cell_rows,
        "primary_contrasts": primary_contrasts,
        "contrasts": contrasts,
    }
    (args.output_dir / "strict_factorial_stats.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )

    with (args.output_dir / "strict_factorial_cells.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        flattened = []
        for row in cell_rows:
            flattened.append(
                {
                    **{key: value for key, value in row.items() if key != "action_rates"},
                    **{f"rate_{action}": row["action_rates"][action] for action in ACTIONS},
                }
            )
        writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    with (args.output_dir / "strict_factorial_contrasts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        flattened = [
            {
                **{key: value for key, value in row.items() if key != "bootstrap_ci_95"},
                "ci_95_low": row["bootstrap_ci_95"][0],
                "ci_95_high": row["bootstrap_ci_95"][1],
            }
            for row in contrasts
        ]
        writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    with (args.output_dir / "strict_factorial_primary_contrasts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        flattened = [
            {
                **{
                    key: value
                    for key, value in row.items()
                    if key != "independent_bootstrap_ci_95"
                },
                "ci_95_low": row["independent_bootstrap_ci_95"][0],
                "ci_95_high": row["independent_bootstrap_ci_95"][1],
            }
            for row in primary_contrasts
        ]
        writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    print(
        f"Wrote {len(cell_rows)} cells, {len(primary_contrasts)} prespecified "
        f"primary contrasts, and {len(contrasts)} secondary paired contrasts "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
