from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

EXPERIMENT_SUMMARY = RESULTS / "experiment_summary.csv"
BOOTSTRAP_CI = RESULTS / "robustness_bootstrap_ci.csv"
TEMP_SUMMARY = RESULTS / "temp_ablation_summary.csv"

OUT_CSV = RESULTS / "edtrack_assumption_robustness.csv"
OUT_MD = RESULTS / "edtrack_assumption_robustness.md"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def build_tables() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    experiment_rows = {row["experiment"]: row for row in _read_csv(EXPERIMENT_SUMMARY)}
    ci_rows = {row["experiment"]: row for row in _read_csv(BOOTSTRAP_CI)}
    temp_rows = _read_csv(TEMP_SUMMARY)

    normalized_spec = [
        ("multi_norm", 5, "soft prompt"),
        ("multi_norm_strong", 5, "strong prompt + penalty"),
        ("multi_norm_mask", 4, "hard mask"),
        ("multi_norm_multi", 5, "multi-rule bundle"),
    ]
    normalized_rows: list[dict[str, str]] = []
    for experiment, allowed_count, label in normalized_spec:
        exp = experiment_rows[experiment]
        ci = ci_rows[experiment]
        denom = math.log2(allowed_count)
        mean_entropy = float(exp["mean_entropy"])
        ci_low = float(ci["ci_low"])
        ci_high = float(ci["ci_high"])
        normalized_rows.append(
            {
                "table": "normalized_entropy",
                "experiment": experiment,
                "binding_mode": label,
                "allowed_actions": str(allowed_count),
                "raw_entropy": _fmt(mean_entropy),
                "ci_low": _fmt(ci_low),
                "ci_high": _fmt(ci_high),
                "normalized_entropy": _fmt(mean_entropy / denom),
                "normalized_ci_low": _fmt(ci_low / denom),
                "normalized_ci_high": _fmt(ci_high / denom),
                "mean_forbidden_rate": _fmt(float(exp["mean_forbidden_rate"])),
            }
        )

    temp_map = {"temp_low": 0.2, "temp_mid": 0.7, "temp_high": 1.2}
    decoding_rows: list[dict[str, str]] = []
    for row in temp_rows:
        experiment = row["experiment"]
        temperature = temp_map[experiment]
        decoding_rows.append(
            {
                "table": "decoding_robustness",
                "experiment": experiment,
                "temperature": f"{temperature:.1f}",
                "episodes": row["num_episodes"],
                "mean_entropy": _fmt(float(row["mean_entropy"])),
                "parser_failures": row["parser_failures"],
                "cooperate_rate": _fmt(float(row["cooperate_rate"])),
                "forbidden_rate": _fmt(float(row["mean_forbidden_rate"])),
            }
        )

    return normalized_rows, decoding_rows


def write_outputs(normalized_rows: list[dict[str, str]], decoding_rows: list[dict[str, str]]) -> None:
    fieldnames = list(normalized_rows[0].keys())
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(normalized_rows)
        writer.writerow({key: "" for key in fieldnames})
        writer = csv.DictWriter(handle, fieldnames=list(decoding_rows[0].keys()))
        writer.writeheader()
        writer.writerows(decoding_rows)

    lines = [
        "# E&D Assumption Robustness",
        "",
        "This report adds two small assumption-aware checks for the NeurIPS 2026 E&D submission.",
        "",
        "1. `Normalized entropy` rescales support concentration by `log2(|A_eff|)` so that hard-mask conditions are not compared against a larger feasible action set.",
        "2. `Matched decoding robustness` reports a small temperature pilot on the heterogeneous triad under the same constrained JSON interface.",
        "",
        "## Normalized Entropy",
        "",
        "| Condition | Binding mode | |A_eff| | Raw H | 95% CI | H / log2(|A_eff|) | Normalized 95% CI | Forbidden rate |",
        "| --- | --- | ---: | ---: | --- | ---: | --- | ---: |",
    ]
    for row in normalized_rows:
        lines.append(
            f"| {row['experiment']} | {row['binding_mode']} | {row['allowed_actions']} | "
            f"{row['raw_entropy']} | [{row['ci_low']}, {row['ci_high']}] | "
            f"{row['normalized_entropy']} | [{row['normalized_ci_low']}, {row['normalized_ci_high']}] | "
            f"{row['mean_forbidden_rate']} |"
        )

    lines.extend(
        [
            "",
            "Interpretation: the hard mask is still compressive, but once the feasible action set is normalized it is no longer more extreme than the strong-penalty condition. The multi-rule bundle remains the most support-compressive condition even without a reduced action set.",
            "",
            "## Matched Decoding Robustness",
            "",
            "| Condition | Temperature | Episodes | Mean H | Parser failures | Cooperate rate | Forbidden rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in decoding_rows:
        lines.append(
            f"| {row['experiment']} | {row['temperature']} | {row['episodes']} | {row['mean_entropy']} | "
            f"{row['parser_failures']} | {row['cooperate_rate']} | {row['forbidden_rate']} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: under matched-temperature reruns, entropy increases monotonically with temperature and parser reliability degrades, but the triad remains cooperation-heavy and never triggers forbidden actions. This check is intentionally small (`n=5` per setting) and is reported as an assumption-robustness diagnostic rather than a new main result.",
            "",
        ]
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    normalized_rows, decoding_rows = build_tables()
    write_outputs(normalized_rows, decoding_rows)


if __name__ == "__main__":
    main()
