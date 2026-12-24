"""CLI summary for the robustness statistics used in the paper draft."""

from __future__ import annotations

from analysis_utils import bootstrap_mean_ci, permutation_test_mean, summarize_experiment


CONTRASTS = [
    ("baseline", "single_norm", "single-agent norm"),
    ("baseline", "multi_free", "social exposure"),
    ("multi_free", "multi_norm", "soft norm under interaction"),
    ("baseline", "solo_phi_exposed", "scripted transcript on Phi"),
    ("solo_qwen", "solo_qwen_exposed", "scripted transcript on Qwen"),
    ("solo_qwen", "homo_qwen", "isolated vs homogeneous Qwen"),
    ("solo_ds", "solo_ds_exposed", "scripted transcript on DeepSeek"),
    ("solo_ds", "homo_ds", "isolated vs homogeneous DeepSeek"),
]


def main():
    print("=" * 72)
    print("EntropyProbe robustness statistics")
    print("=" * 72)

    for left, right, label in CONTRASTS:
        left_summary = summarize_experiment(left)
        right_summary = summarize_experiment(right)
        if left_summary is None or right_summary is None:
            continue

        left_mean, left_low, left_high = bootstrap_mean_ci(left_summary["episode_mean_entropies"])
        right_mean, right_low, right_high = bootstrap_mean_ci(right_summary["episode_mean_entropies"])
        p_value = permutation_test_mean(
            left_summary["episode_mean_entropies"],
            right_summary["episode_mean_entropies"],
        )

        print(f"\n{label}")
        print(f"  {left}:  mean={left_mean:.3f}, 95% CI=[{left_low:.3f}, {left_high:.3f}]")
        print(f"  {right}: mean={right_mean:.3f}, 95% CI=[{right_low:.3f}, {right_high:.3f}]")
        print(f"  delta={right_mean - left_mean:+.3f}, permutation p={p_value:.4f}")


if __name__ == "__main__":
    main()
