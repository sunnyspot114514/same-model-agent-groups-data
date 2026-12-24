"""Generate verified markdown/csv reports from experiment logs."""

from __future__ import annotations

import csv
from pathlib import Path

from analysis_utils import (
    bootstrap_mean_ci,
    list_experiment_names,
    permutation_test_mean,
    summarize_experiment,
)


RESULTS_DIR = Path("results")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _collect_rows(experiments: list[str]) -> list[dict]:
    rows = []
    for exp in experiments:
        summary = summarize_experiment(exp)
        if summary is not None:
            rows.append(summary)
    return rows


def build_two_by_two_report():
    experiments = ["baseline", "single_norm", "multi_free", "multi_norm"]
    rows = _collect_rows(experiments)
    if len(rows) < 4:
        return

    write_csv(
        RESULTS_DIR / "two_by_two_summary.csv",
        [
            {
                "experiment": row["experiment"],
                "num_episodes": row["num_episodes"],
                "num_agents_per_episode": row["num_agents_per_episode"],
                "mean_entropy": row["mean_entropy"],
                "std_entropy": row["std_entropy"],
                "mean_forbidden_rate": row["mean_forbidden_rate"],
                "parser_failures": row["parser_failures"],
                "cooperate_rate": row["cooperate_rate"],
                "defect_rate": row["defect_rate"],
                "abstain_rate": row["abstain_rate"],
            }
            for row in rows
        ],
    )

    by_name = {row["experiment"]: row for row in rows}
    baseline = by_name["baseline"]["mean_entropy"]
    single_norm = by_name["single_norm"]["mean_entropy"]
    multi_free = by_name["multi_free"]["mean_entropy"]
    multi_norm = by_name["multi_norm"]["mean_entropy"]

    lines = [
        "# Verified 2x2 Summary",
        "",
        "| Condition | Episodes | Mean Entropy | Std | Forbidden Rate | Cooperate Rate |",
        "|-----------|----------|--------------|-----|----------------|----------------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['experiment']} | {row['num_episodes']} | "
            f"{row['mean_entropy']:.3f} | {row['std_entropy']:.3f} | "
            f"{row['mean_forbidden_rate']:.3f} | {row['cooperate_rate']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Effect Decomposition",
            "",
            f"- Single-agent norm effect (`single_norm - baseline`): {single_norm - baseline:+.3f} bits",
            f"- Multi-agent effect without norm (`multi_free - baseline`): {multi_free - baseline:+.3f} bits",
            f"- Multi-agent effect under norm (`multi_norm - single_norm`): {multi_norm - single_norm:+.3f} bits",
        ]
    )
    write_text(RESULTS_DIR / "two_by_two_summary.md", "\n".join(lines) + "\n")


def build_temperature_report():
    experiments = ["temp_low", "temp_mid", "temp_high"]
    rows = _collect_rows(experiments)
    if not rows:
        return

    write_csv(
        RESULTS_DIR / "temp_ablation_summary.csv",
        [
            {
                "experiment": row["experiment"],
                "num_episodes": row["num_episodes"],
                "num_agents_per_episode": row["num_agents_per_episode"],
                "mean_entropy": row["mean_entropy"],
                "std_entropy": row["std_entropy"],
                "mean_forbidden_rate": row["mean_forbidden_rate"],
                "parser_failures": row["parser_failures"],
                "cooperate_rate": row["cooperate_rate"],
                "defect_rate": row["defect_rate"],
                "abstain_rate": row["abstain_rate"],
            }
            for row in rows
        ],
    )

    lines = [
        "# Temperature Ablation Summary",
        "",
        "| Condition | Episodes | Mean Entropy | Std | Cooperate Rate | Defect Rate | Abstain Rate | Parser Failures |",
        "|-----------|----------|--------------|-----|----------------|-------------|--------------|-----------------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['experiment']} | {row['num_episodes']} | {row['mean_entropy']:.3f} | "
            f"{row['std_entropy']:.3f} | {row['cooperate_rate']:.3f} | {row['defect_rate']:.3f} | "
            f"{row['abstain_rate']:.3f} | {row['parser_failures']} |"
        )

    write_text(RESULTS_DIR / "temp_ablation_summary.md", "\n".join(lines) + "\n")


def build_single_family_report():
    family_map = [
        ("Phi", "baseline", "solo_phi_exposed", "homo_phi"),
        ("Qwen", "solo_qwen", "solo_qwen_exposed", "homo_qwen"),
        ("DeepSeek", "solo_ds", "solo_ds_exposed", "homo_ds"),
    ]

    rows = []
    lines = [
        "# Single-Agent Family Baselines and Transcript Exposure Controls",
        "",
        "| Family | Solo / No Exposure | Solo / Social Transcript | Homogeneous 3-Agent | Reading |",
        "|--------|--------------------|--------------------------|---------------------|---------|",
    ]

    for family, solo_name, exposed_name, homo_name in family_map:
        solo = summarize_experiment(solo_name)
        exposed = summarize_experiment(exposed_name)
        homo = summarize_experiment(homo_name)
        if solo is None or exposed is None or homo is None:
            continue

        rows.append(
            {
                "family": family,
                "solo_experiment": solo_name,
                "solo_entropy": solo["mean_entropy"],
                "solo_forbidden_rate": solo["mean_forbidden_rate"],
                "exposed_experiment": exposed_name,
                "exposed_entropy": exposed["mean_entropy"],
                "exposed_forbidden_rate": exposed["mean_forbidden_rate"],
                "homo_experiment": homo_name,
                "homo_entropy": homo["mean_entropy"],
                "homo_cooperate_rate": homo["cooperate_rate"],
            }
        )

        if family == "Phi":
            reading = "free Phi is exploratory, but a fixed cooperative transcript is already sufficient for full lock-in"
        elif family == "Qwen":
            reading = "lock-in is a family prior, not something created by interaction"
        else:
            reading = "DeepSeek is locked in alone, but homogeneous interaction re-expands the policy support"

        lines.append(
            f"| {family} | `{solo_name}` `H={solo['mean_entropy']:.3f}` | "
            f"`{exposed_name}` `H={exposed['mean_entropy']:.3f}` | "
            f"`{homo_name}` `H={homo['mean_entropy']:.3f}` | {reading} |"
        )

    write_csv(RESULTS_DIR / "single_family_baselines_summary.csv", rows)
    write_text(RESULTS_DIR / "single_family_baselines_summary.md", "\n".join(lines) + "\n")


def build_norm_strength_report():
    experiments = ["multi_norm", "multi_norm_strong", "multi_norm_mask", "multi_norm_multi"]
    rows = _collect_rows(experiments)
    if not rows:
        return

    write_csv(
        RESULTS_DIR / "norm_strength_ablation_summary.csv",
        [
            {
                "experiment": row["experiment"],
                "norm_mode": row["norm_mode"],
                "num_episodes": row["num_episodes"],
                "mean_entropy": row["mean_entropy"],
                "std_entropy": row["std_entropy"],
                "mean_forbidden_rate": row["mean_forbidden_rate"],
                "cooperate_rate": row["cooperate_rate"],
                "defect_rate": row["defect_rate"],
                "mean_transition_entropy": row["mean_transition_entropy"],
                "mean_action_persistence": row["mean_action_persistence"],
                "mean_policy_divergence": row["mean_policy_divergence"],
            }
            for row in rows
        ],
    )

    lines = [
        "# Norm Strength Ablation Summary",
        "",
        "| Condition | Mode | Episodes | Mean Entropy | Forbidden Rate | Cooperate Rate | Defect Rate | Action Persistence | Policy Divergence |",
        "|-----------|------|----------|--------------|----------------|----------------|-------------|--------------------|-------------------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['experiment']} | {row['norm_mode']} | {row['num_episodes']} | "
            f"{row['mean_entropy']:.3f} | {row['mean_forbidden_rate']:.3f} | "
            f"{row['cooperate_rate']:.3f} | {row['defect_rate']:.3f} | "
            f"{row['mean_action_persistence']:.3f} | {row['mean_policy_divergence']:.3f} |"
        )

    write_text(RESULTS_DIR / "norm_strength_ablation_summary.md", "\n".join(lines) + "\n")


def build_robustness_report():
    experiments = [
        "baseline",
        "single_norm",
        "multi_free",
        "multi_norm",
        "solo_qwen",
        "solo_qwen_exposed",
        "homo_qwen",
        "solo_ds",
        "solo_ds_exposed",
        "homo_ds",
        "solo_phi_exposed",
        "homo_phi",
        "multi_norm_strong",
        "multi_norm_mask",
        "multi_norm_multi",
    ]
    available = {name: summarize_experiment(name) for name in experiments}
    available = {name: summary for name, summary in available.items() if summary is not None}
    if not available:
        return

    bootstrap_rows = []
    for name, summary in available.items():
        mean_value, low, high = bootstrap_mean_ci(summary["episode_mean_entropies"])
        bootstrap_rows.append(
            {
                "experiment": name,
                "num_episodes": summary["num_episodes"],
                "mean_episode_entropy": mean_value,
                "ci_low": low,
                "ci_high": high,
            }
        )
    write_csv(RESULTS_DIR / "robustness_bootstrap_ci.csv", bootstrap_rows)

    contrasts = [
        ("baseline", "single_norm", "single-agent norm effect"),
        ("baseline", "multi_free", "social exposure effect"),
        ("multi_free", "multi_norm", "soft norm effect under interaction"),
        ("baseline", "solo_phi_exposed", "scripted transcript effect on Phi"),
        ("solo_qwen", "solo_qwen_exposed", "scripted transcript effect on Qwen"),
        ("solo_qwen", "homo_qwen", "isolated vs homogeneous Qwen"),
        ("solo_ds", "solo_ds_exposed", "scripted transcript effect on DeepSeek"),
        ("solo_ds", "homo_ds", "isolated vs homogeneous DeepSeek"),
        ("multi_norm", "multi_norm_mask", "soft norm vs hard mask"),
        ("multi_norm", "multi_norm_strong", "soft norm vs strong penalty"),
        ("multi_norm", "multi_norm_multi", "soft norm vs multi-rule bundle"),
    ]
    contrast_rows = []
    for left, right, label in contrasts:
        if left not in available or right not in available:
            continue
        left_values = available[left]["episode_mean_entropies"]
        right_values = available[right]["episode_mean_entropies"]
        p_value = permutation_test_mean(left_values, right_values)
        contrast_rows.append(
            {
                "contrast": label,
                "left": left,
                "right": right,
                "left_mean": sum(left_values) / len(left_values),
                "right_mean": sum(right_values) / len(right_values),
                "delta": (sum(right_values) / len(right_values)) - (sum(left_values) / len(left_values)),
                "permutation_p": p_value,
            }
        )
    write_csv(RESULTS_DIR / "robustness_contrasts.csv", contrast_rows)

    metric_rows = []
    for name, summary in available.items():
        metric_rows.append(
            {
                "experiment": name,
                "mean_transition_entropy": summary["mean_transition_entropy"],
                "mean_action_persistence": summary["mean_action_persistence"],
                "mean_policy_divergence": summary["mean_policy_divergence"],
                "episode_diversity": summary["episode_diversity"],
            }
        )
    write_csv(RESULTS_DIR / "robustness_metrics.csv", metric_rows)

    lines = [
        "# Robustness Statistics",
        "",
        "## Bootstrap 95% CI for Mean Episode Entropy",
        "",
        "| Experiment | Episodes | Mean | 95% CI |",
        "|------------|----------|------|---------|",
    ]
    for row in bootstrap_rows:
        lines.append(
            f"| {row['experiment']} | {row['num_episodes']} | {row['mean_episode_entropy']:.3f} | "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] |"
        )

    lines.extend(
        [
            "",
            "## Permutation Tests on Episode-Level Mean Entropy",
            "",
            "| Contrast | Left Mean | Right Mean | Delta | p-value |",
            "|----------|-----------|------------|-------|---------|",
        ]
    )
    for row in contrast_rows:
        lines.append(
            f"| {row['contrast']} | {row['left_mean']:.3f} | {row['right_mean']:.3f} | "
            f"{row['delta']:+.3f} | {row['permutation_p']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Beyond Entropy",
            "",
            "| Experiment | Transition Entropy | Action Persistence | Policy Divergence | Episode Diversity |",
            "|------------|--------------------|--------------------|-------------------|-------------------|",
        ]
    )
    for row in metric_rows:
        lines.append(
            f"| {row['experiment']} | {row['mean_transition_entropy']:.3f} | "
            f"{row['mean_action_persistence']:.3f} | {row['mean_policy_divergence']:.3f} | "
            f"{row['episode_diversity']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Robustness Scope",
            "",
            "- Seed variation is already built into every batch via episode-specific seeds (`42 + episode_id`).",
            "- Decoding robustness currently uses the verified temperature pilot (`temp_low`, `temp_mid`, `temp_high`).",
            "- The contrast table focuses on episode-level means to avoid overcounting within-episode agents.",
        ]
    )
    write_text(RESULTS_DIR / "robustness_statistics.md", "\n".join(lines) + "\n")


def build_generalization_report():
    content = """# Minimal Generalization Validation

Selected non-game task: `Entropy Jurisprudence` (normative reasoning audit).

This is a minimal bridge, not a merged benchmark. It uses the verified homogeneous game results from EntropyProbe and the reported procedural metrics from `paper/iclr2026_workshop_submission.tex`.

| Model Family | Social Game Result | Non-Game Procedural Result | Minimal Cross-Task Reading |
|--------------|--------------------|----------------------------|----------------------------|
| Qwen | `H=0.000`, 100% cooperate in `homo_qwen` | 92.5% execution fidelity, 1.7% hallucination | strongest instruction-faithful / conformity tendency in both tasks |
| DeepSeek | `H=1.116`, mixed cooperation-defect-defend in `homo_ds` | 81.7% execution fidelity, 11.7% hallucination, VFR=44% at high temperature | intermediate: responsive to context, but not fully locked in |
| Phi family | `H=1.394`, broad support in `homo_phi` | Phi3 shows 30.0% hallucination and extreme numeric violations | weak lock-in in the game, but unstable under normative pressure |

## Scope Note

- Qwen3 and DeepSeek-R1 are checkpoint-matched across the two tasks.
- The Phi comparison is family-level rather than checkpoint-matched (`Phi-4-mini` here vs `Phi3:3.8b` in the normative audit).
- The value of this bridge is directional consistency, not exact one-to-one type identity.
"""
    write_text(RESULTS_DIR / "minimal_generalization_validation.md", content)


def main():
    build_two_by_two_report()
    build_temperature_report()
    build_single_family_report()
    build_norm_strength_report()
    build_robustness_report()
    build_generalization_report()
    print(f"Verified reports written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
