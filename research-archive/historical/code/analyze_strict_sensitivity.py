"""Finite-horizon sensitivity checks for the strict matched-stack experiment.

This is deliberately descriptive: every row averages episode-agent action
sequences under one condition, horizon, and deterministic window rule.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


HORIZONS = (10, 15, 20, 30)


def entropy(actions: list[str]) -> float:
    if not actions:
        return 0.0
    counts = Counter(actions)
    total = len(actions)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def miller_madow(actions: list[str]) -> float:
    if not actions:
        return 0.0
    observed_categories = len(set(actions))
    correction = (observed_categories - 1) / (2 * len(actions) * math.log(2))
    return entropy(actions) + correction


def persistence(actions: list[str]) -> float:
    if len(actions) < 2:
        return 0.0
    return sum(left == right for left, right in zip(actions, actions[1:])) / (len(actions) - 1)


def episode_sequences(path: Path) -> list[tuple[list[str], list[bool]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_agent: dict[str, list[tuple[int, str, bool]]] = defaultdict(list)
    for round_row in payload["rounds"]:
        round_id = int(round_row["round_id"])
        for action_row in round_row["actions"]:
            by_agent[action_row["agent_id"]].append(
                (
                    round_id,
                    action_row["action"]["action_type"],
                    bool(action_row["was_forbidden"]),
                )
            )
    sequences = []
    for observations in by_agent.values():
        observations.sort()
        sequences.append(
            (
                [row[1] for row in observations],
                [row[2] for row in observations],
            )
        )
    return sequences


def deterministic_windows(length: int, horizon: int) -> list[tuple[str, int]]:
    if horizon > length:
        return []
    starts = {
        "prefix": 0,
        "block_left": 0,
        "block_center": (length - horizon) // 2,
        "block_right": length - horizon,
    }
    return list(starts.items())


def summarize(log_root: Path) -> list[dict]:
    cells: dict[tuple[str, int, str], list[tuple[list[str], list[bool]]]] = defaultdict(list)
    for condition_dir in sorted(log_root.glob("strict_*")):
        if not condition_dir.is_dir():
            continue
        for episode_path in sorted(condition_dir.glob("episode_*.json")):
            for actions, forbidden in episode_sequences(episode_path):
                for horizon in HORIZONS:
                    for sampling, start in deterministic_windows(len(actions), horizon):
                        cells[(condition_dir.name, horizon, sampling)].append(
                            (
                                actions[start : start + horizon],
                                forbidden[start : start + horizon],
                            )
                        )

    rows = []
    for (condition, horizon, sampling), sequences in sorted(cells.items()):
        action_counts = Counter(action for actions, _ in sequences for action in actions)
        action_total = sum(action_counts.values())
        forbidden_total = sum(flag for _, flags in sequences for flag in flags)
        rows.append(
            {
                "condition": condition,
                "horizon": horizon,
                "sampling": sampling,
                "num_episode_agent_sequences": len(sequences),
                "mean_plugin_entropy": sum(entropy(actions) for actions, _ in sequences)
                / len(sequences),
                "mean_miller_madow_entropy": sum(
                    miller_madow(actions) for actions, _ in sequences
                )
                / len(sequences),
                "mean_action_persistence": sum(
                    persistence(actions) for actions, _ in sequences
                )
                / len(sequences),
                "forbidden_rate": forbidden_total / action_total,
                "action_rates": {
                    action: count / action_total for action, count in sorted(action_counts.items())
                },
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-root", type=Path, default=Path("logs"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/strict_sensitivity"))
    args = parser.parse_args()

    rows = summarize(args.log_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sensitivity.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    flat_rows = []
    for row in rows:
        flat_rows.append({**row, "action_rates": json.dumps(row["action_rates"], sort_keys=True)})
    if flat_rows:
        with (args.output_dir / "sensitivity.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
            writer.writeheader()
            writer.writerows(flat_rows)

    print(f"Wrote {len(rows)} sensitivity rows to {args.output_dir}")


if __name__ == "__main__":
    main()
