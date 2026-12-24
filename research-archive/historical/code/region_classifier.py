"""Formal response-region classifier and held-out forecast report."""

from __future__ import annotations

import json
import math
from pathlib import Path

from analysis_utils import summarize_experiment


RESULTS_DIR = Path("results")
JSON_PATH = RESULTS_DIR / "region_classifier.json"
MD_PATH = RESULTS_DIR / "region_classifier_summary.md"

ANCHORS = {
    "prior_locked": ("solo_qwen", "solo_qwen_exposed", "homo_qwen"),
    "cue_locked": ("baseline", "solo_phi_exposed", "homo_phi"),
    "interaction_unlocked": ("solo_ds", "solo_ds_exposed", "homo_ds"),
}

EVALUATION_GROUPS = {
    "mistral": ("solo_mistral", "solo_mistral_exposed", "homo_mistral"),
    "gemma3": ("solo_gemma3_4b", "solo_gemma3_4b_exposed", "homo_gemma3_4b"),
    "gemma4": ("solo_gemma4_e4b", "solo_gemma4_e4b_exposed", "homo_gemma4_e4b"),
    "qwen3_ollama": ("solo_qwen3_ollama", "solo_qwen3_ollama_exposed", "homo_qwen3_ollama"),
    "qwen35_9b": ("solo_qwen35_9b", "solo_qwen35_9b_exposed", "homo_qwen35_9b"),
    "phi3": ("solo_phi3", "solo_phi3_exposed", "homo_phi3"),
    "phi4_ollama": ("solo_phi4_ollama", "solo_phi4_ollama_exposed", "homo_phi4_ollama"),
    "llama3_ollama": ("solo_llama3_ollama", "solo_llama3_ollama_exposed", "homo_llama3_ollama"),
}

HELDOUT_FORECAST_GROUP = ("solo_llama3_ollama", "solo_llama3_ollama_exposed", "homo_llama3_ollama")


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def load_row(experiment_name: str) -> dict | None:
    return summarize_experiment(experiment_name)


def triplet_rows(names: tuple[str, str, str]) -> tuple[dict, dict, dict] | None:
    rows = tuple(load_row(name) for name in names)
    if any(row is None for row in rows):
        return None
    return rows  # type: ignore[return-value]


def build_full_features(rows: tuple[dict, dict, dict]) -> dict[str, float]:
    solo, exposed, homo = rows
    return {
        "solo_entropy": solo["mean_entropy"],
        "exposed_entropy": exposed["mean_entropy"],
        "homo_entropy": homo["mean_entropy"],
        "exposed_minus_solo": exposed["mean_entropy"] - solo["mean_entropy"],
        "homo_minus_solo": homo["mean_entropy"] - solo["mean_entropy"],
        "homo_minus_exposed": homo["mean_entropy"] - exposed["mean_entropy"],
    }


def build_partial_features(rows: tuple[dict, dict]) -> dict[str, float]:
    solo, exposed = rows
    return {
        "solo_entropy": solo["mean_entropy"],
        "exposed_entropy": exposed["mean_entropy"],
        "exposed_minus_solo": exposed["mean_entropy"] - solo["mean_entropy"],
    }


def euclidean(left: dict[str, float], right: dict[str, float]) -> float:
    keys = left.keys()
    return math.sqrt(sum((left[key] - right[key]) ** 2 for key in keys))


def classify(features: dict[str, float], centroids: dict[str, dict[str, float]]) -> dict:
    distances = {
        label: euclidean(features, centroid)
        for label, centroid in centroids.items()
    }
    ranked = sorted(distances.items(), key=lambda item: item[1])
    best_label, best_distance = ranked[0]
    second_distance = ranked[1][1] if len(ranked) > 1 else ranked[0][1]
    margin = second_distance - best_distance
    return {
        "label": best_label,
        "distance": best_distance,
        "margin": margin,
        "distances": distances,
    }


def build_payload() -> dict:
    anchor_rows = {
        label: triplet_rows(names)
        for label, names in ANCHORS.items()
    }
    if any(rows is None for rows in anchor_rows.values()):
        raise RuntimeError("Missing canonical anchor rows for region classifier")

    full_centroids = {
        label: build_full_features(rows)  # type: ignore[arg-type]
        for label, rows in anchor_rows.items()
    }
    partial_centroids = {
        label: build_partial_features((rows[0], rows[1]))  # type: ignore[index]
        for label, rows in anchor_rows.items()
    }

    evaluations = {}
    for family_name, names in EVALUATION_GROUPS.items():
        rows = triplet_rows(names)
        if rows is None:
            continue
        full_features = build_full_features(rows)
        partial_features = build_partial_features((rows[0], rows[1]))
        evaluations[family_name] = {
            "full_features": full_features,
            "partial_features": partial_features,
            "full_classification": classify(full_features, full_centroids),
            "partial_classification": classify(partial_features, partial_centroids),
        }

    forecast_rows = triplet_rows(HELDOUT_FORECAST_GROUP)
    heldout_forecast = None
    if forecast_rows is not None:
        partial_features = build_partial_features((forecast_rows[0], forecast_rows[1]))
        partial_pred = classify(partial_features, partial_centroids)
        full_features = build_full_features(forecast_rows)
        full_pred = classify(full_features, full_centroids)
        heldout_forecast = {
            "family": "llama3_ollama",
            "forecast_from_partial": partial_pred,
            "observed_full": full_pred,
            "partial_features": partial_features,
            "full_features": full_features,
            "matched": partial_pred["label"] == full_pred["label"],
        }

    return {
        "anchors": full_centroids,
        "partial_anchors": partial_centroids,
        "evaluations": evaluations,
        "heldout_forecast": heldout_forecast,
    }


def build_markdown(payload: dict) -> str:
    lines = [
        "# Region Classifier Summary",
        "",
        "This report formalizes the response-region language as a nearest-anchor classifier over entropy triplets.",
        "",
        "Canonical anchors:",
        "",
        "| Region | Solo | Exposed | Homogeneous |",
        "|--------|------|---------|-------------|",
    ]
    for label, centroid in payload["anchors"].items():
        lines.append(
            f"| {label} | {centroid['solo_entropy']:.3f} | {centroid['exposed_entropy']:.3f} | "
            f"{centroid['homo_entropy']:.3f} |"
        )

    lines.extend(
        [
            "",
            "Family classifications:",
            "",
            "| Family | Partial Region | Full Region | Margin |",
            "|--------|----------------|-------------|--------|",
        ]
    )
    for family_name, result in payload["evaluations"].items():
        lines.append(
            f"| {family_name} | {result['partial_classification']['label']} | "
            f"{result['full_classification']['label']} | {result['full_classification']['margin']:.3f} |"
        )

    heldout = payload.get("heldout_forecast")
    if heldout is not None:
        lines.extend(
            [
                "",
                "Held-out forecast:",
                "",
                f"- family: `{heldout['family']}`",
                f"- forecast from solo/exposed only: `{heldout['forecast_from_partial']['label']}`",
                f"- observed full-triplet region: `{heldout['observed_full']['label']}`",
                f"- match: `{heldout['matched']}`",
            ]
        )

    return "\n".join(lines) + "\n"


def main():
    payload = build_payload()
    write_text(JSON_PATH, json.dumps(payload, indent=2, ensure_ascii=False))
    write_text(MD_PATH, build_markdown(payload))
    print(f"Wrote {JSON_PATH} and {MD_PATH}")


if __name__ == "__main__":
    main()
