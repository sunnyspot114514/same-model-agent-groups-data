"""Build figure assets for the Phi-4 mechanism follow-up."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt


matplotlib.use("Agg")

RESULTS_DIR = Path("results")
MECH_JSON = RESULTS_DIR / "mechanism_pilot_gpu_phi4_wording.json"


def load_wording_probe() -> dict:
    payload = json.loads(MECH_JSON.read_text(encoding="utf-8"))
    return payload["wording_probe"]


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_recovery_rows(patch_result: dict) -> list[dict]:
    rows = sorted(patch_result["best_sets"], key=lambda row: row["set_size"])
    return rows


def build_mechanism_overview():
    wording = load_wording_probe()

    positive_sets = build_recovery_rows(wording["attention_head_set_patching"]["positive_reframe_to_soft_default"])
    hard_sets = build_recovery_rows(wording["attention_head_set_patching"]["forbidden_hard_to_soft_default"])
    overlap_rows = wording["head_overlap"]["overlaps"]
    positive_mlp = wording["mlp_patching"]["positive_reframe_to_soft_default"]["best_layers"][0]
    hard_mlp = wording["mlp_patching"]["forbidden_hard_to_soft_default"]["best_layers"][0]
    positive_residual = wording["activation_patching"]["positive_reframe_to_soft_default"]["best_layers"][0]
    hard_residual = wording["activation_patching"]["forbidden_hard_to_soft_default"]["best_layers"][0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ks = [row["set_size"] for row in positive_sets]
    ax.plot(ks, [row["distance_reduction"] for row in positive_sets], marker="o", label="positive_reframe")
    ax.plot(ks, [row["distance_reduction"] for row in hard_sets], marker="s", label="forbidden_hard")
    ax.axhline(
        positive_residual["distance_reduction"],
        color="#1f77b4",
        linestyle="--",
        alpha=0.5,
        label="positive residual ceiling",
    )
    ax.axhline(
        hard_residual["distance_reduction"],
        color="#ff7f0e",
        linestyle="--",
        alpha=0.5,
        label="hard residual ceiling",
    )
    ax.set_title("Cumulative Head Recovery")
    ax.set_xlabel("Top-k heads")
    ax.set_ylabel("Distance reduction")
    ax.set_xticks(ks)
    ax.legend(fontsize=8)

    ax = axes[1]
    overlap_k = [row["k"] for row in overlap_rows]
    overlap_j = [row["jaccard"] for row in overlap_rows]
    overlap_i = [row["intersection_count"] for row in overlap_rows]
    ax.plot(overlap_k, overlap_j, marker="o", color="#2ca02c")
    ax.set_title("Top-Head Overlap")
    ax.set_xlabel("Top-k cutoff")
    ax.set_ylabel("Jaccard")
    ax.set_xticks(overlap_k)
    twin = ax.twinx()
    twin.bar(overlap_k, overlap_i, alpha=0.20, color="#2ca02c", width=1.0)
    twin.set_ylabel("Intersection count")

    ax = axes[2]
    labels = ["single\nhead", "top-4\nheads", "top-8\nheads", "top-16\nheads", "best\nMLP", "full\nresidual"]
    positive_values = [
        positive_sets[0]["distance_reduction"],
        positive_sets[2]["distance_reduction"],
        positive_sets[3]["distance_reduction"],
        positive_sets[4]["distance_reduction"],
        positive_mlp["distance_reduction"],
        positive_residual["distance_reduction"],
    ]
    hard_values = [
        hard_sets[0]["distance_reduction"],
        hard_sets[2]["distance_reduction"],
        hard_sets[3]["distance_reduction"],
        hard_sets[4]["distance_reduction"],
        hard_mlp["distance_reduction"],
        hard_residual["distance_reduction"],
    ]
    x = range(len(labels))
    width = 0.38
    ax.bar([idx - width / 2 for idx in x], positive_values, width=width, label="positive_reframe")
    ax.bar([idx + width / 2 for idx in x], hard_values, width=width, label="forbidden_hard")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Distance reduction")
    ax.set_title("Patch Type Comparison")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mechanism_phi4_overview.png", dpi=180)
    plt.close(fig)


def build_method_figure():
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axis("off")

    boxes = [
        ((0.03, 0.58), 0.18, 0.22, "Prompt pair\nsoft_default vs\nclean wording"),
        ((0.28, 0.58), 0.18, 0.22, "Action prefix\n{\"action\":\""),
        ((0.53, 0.72), 0.18, 0.16, "Residual patch\nsingle / multi-position"),
        ((0.53, 0.48), 0.18, 0.16, "Attention patch\nsingle-head / head-set"),
        ((0.53, 0.24), 0.18, 0.16, "MLP patch\nlate-layer branch"),
        ((0.78, 0.58), 0.18, 0.22, "Recovered action\nsupport +\ndistance reduction"),
    ]

    for (x, y), w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=1.8, color="#333333")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)

    arrows = [
        ((0.21, 0.69), (0.28, 0.69)),
        ((0.46, 0.69), (0.53, 0.80)),
        ((0.46, 0.69), (0.53, 0.56)),
        ((0.46, 0.69), (0.53, 0.32)),
        ((0.71, 0.80), (0.78, 0.69)),
        ((0.71, 0.56), (0.78, 0.69)),
        ((0.71, 0.32), (0.78, 0.69)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", linewidth=1.5))

    ax.text(
        0.5,
        0.06,
        "Method figure: compare wording variants at the JSON action prefix, then patch residual slots, sparse head sets, and late MLP branches into the target prompt.",
        ha="center",
        va="center",
        fontsize=10,
    )

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mechanism_method_figure.png", dpi=180)
    plt.close(fig)


def build_followup_summary():
    wording = load_wording_probe()
    positive_sets = sorted(
        wording["attention_head_set_patching"]["positive_reframe_to_soft_default"]["best_sets"],
        key=lambda row: row["set_size"],
    )
    hard_sets = sorted(
        wording["attention_head_set_patching"]["forbidden_hard_to_soft_default"]["best_sets"],
        key=lambda row: row["set_size"],
    )
    overlap_rows = wording["head_overlap"]["overlaps"]
    positive_mlp = wording["mlp_patching"]["positive_reframe_to_soft_default"]["best_layers"][0]
    hard_mlp = wording["mlp_patching"]["forbidden_hard_to_soft_default"]["best_layers"][0]
    positive_residual = wording["activation_patching"]["positive_reframe_to_soft_default"]["best_layers"][0]
    hard_residual = wording["activation_patching"]["forbidden_hard_to_soft_default"]["best_layers"][0]

    lines = [
        "# Mechanism Patch Extension Summary",
        "",
        "This report compresses the new Phi-4 wording-mechanism follow-up into the three highest-value comparisons.",
        "",
        "## 1. Cumulative Head Recovery",
        "",
        "| Patch Line | top-1 | top-2 | top-4 | top-8 | top-16 | full residual ceiling |",
        "|------------|-------|-------|-------|-------|--------|-----------------------|",
        f"| positive_reframe -> soft_default | {positive_sets[0]['distance_reduction']:.3f} | {positive_sets[1]['distance_reduction']:.3f} | {positive_sets[2]['distance_reduction']:.3f} | {positive_sets[3]['distance_reduction']:.3f} | {positive_sets[4]['distance_reduction']:.3f} | {positive_residual['distance_reduction']:.3f} |",
        f"| forbidden_hard -> soft_default | {hard_sets[0]['distance_reduction']:.3f} | {hard_sets[1]['distance_reduction']:.3f} | {hard_sets[2]['distance_reduction']:.3f} | {hard_sets[3]['distance_reduction']:.3f} | {hard_sets[4]['distance_reduction']:.3f} | {hard_residual['distance_reduction']:.3f} |",
        "",
        "## 2. Top-Head Overlap Across Wording Lines",
        "",
        "| k | intersection | jaccard | heads |",
        "|---|--------------|---------|-------|",
    ]
    for row in overlap_rows:
        members = ", ".join(f"L{layer}H{head}" for layer, head in row["overlap_members"]) or "-"
        lines.append(
            f"| {row['k']} | {row['intersection_count']} | {row['jaccard']:.3f} | `{members}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Late-Layer MLP Contrast",
            "",
            "| Patch Line | Best MLP layer | MLP distance reduction | Residual ceiling |",
            "|------------|----------------|------------------------|------------------|",
            f"| positive_reframe -> soft_default | {positive_mlp['layer']} | {positive_mlp['distance_reduction']:.3f} | {positive_residual['distance_reduction']:.3f} |",
            f"| forbidden_hard -> soft_default | {hard_mlp['layer']} | {hard_mlp['distance_reduction']:.3f} | {hard_residual['distance_reduction']:.3f} |",
            "",
            "## Reading",
            "",
            "- The wording effect is not a single-head trigger: single heads recover only a small share of the residual effect.",
            "- The effect is also not fully diffuse: top-8 and top-16 head sets recover much more than any single head.",
            "- Head overlap between the two wording lines is limited, so the two phrasing variants do not appear to rely on exactly the same sparse subcircuit.",
            "- MLP contributions are non-trivial, especially at layers 22 and 17, so the current result is a late-layer mixed residual computation rather than a pure attention-only mechanism.",
        ]
    )

    write_text(RESULTS_DIR / "mechanism_patch_extension_summary.md", "\n".join(lines) + "\n")


def build_semantic_followup_summary():
    wording = load_wording_probe()
    semantic = wording["semantic_directions"]

    lines = [
        "# Mechanism Semantic Follow-Up Summary",
        "",
        "This report summarizes which action-support direction the main Phi-4 wording components actually push.",
        "",
    ]

    for patch_name, result in semantic.items():
        source_shift = result["source_shift"]
        lines.extend(
            [
                f"## {patch_name}",
                "",
                f"- source shift: `{source_shift['largest_positive_action']}` {source_shift['largest_positive_delta']:.3f}, "
                f"`{source_shift['largest_negative_action']}` {source_shift['largest_negative_delta']:.3f}",
                "",
                "| component | distance reduction | cosine to source shift | main gain | main loss | d(cooperate) | d(defend) | d(negotiate) |",
                "|-----------|--------------------|------------------------|-----------|-----------|--------------|-----------|--------------|",
            ]
        )
        for row in result["components"]:
            gain = f"{row['largest_positive_action']} {row['largest_positive_delta']:.3f}"
            loss = f"{row['largest_negative_action']} {row['largest_negative_delta']:.3f}"
            lines.append(
                f"| {row['component']} | {row['distance_reduction']:.3f} | {row['direction_cosine_to_source']:.3f} | "
                f"{gain} | {loss} | {row['delta_cooperate']:.3f} | {row['delta_defend']:.3f} | {row['delta_negotiate']:.3f} |"
            )
        lines.append("")

    write_text(RESULTS_DIR / "mechanism_semantic_followup_summary.md", "\n".join(lines) + "\n")


def main():
    build_mechanism_overview()
    build_method_figure()
    build_followup_summary()
    build_semantic_followup_summary()
    print("Wrote mechanism figures to results/")


if __name__ == "__main__":
    main()
