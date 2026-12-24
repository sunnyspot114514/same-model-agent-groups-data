"""鐢熸垚璁烘枃鍥捐〃."""

from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from runtime.episode_io import get_agent_action_sequence, get_episode_agent_ids, load_episode_artifact

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def calculate_entropy(actions: list[str]) -> float:
    if not actions:
        return 0.0
    counter = Counter(actions)
    total = len(actions)
    probs = [count / total for count in counter.values()]
    return -sum(p * np.log2(p) for p in probs if p > 0)


def load_experiment_entropies(exp_name: str) -> list[float]:
    """鍔犺浇瀹為獙鐨勬墍鏈?agent 鐔靛€?"""
    log_dir = Path("logs") / exp_name
    if not log_dir.exists():
        return []

    entropies = []
    for ep_file in sorted(log_dir.glob("episode_*.json")):
        artifact = load_episode_artifact(ep_file)
        for agent_id in get_episode_agent_ids(artifact):
            actions = get_agent_action_sequence(artifact, agent_id)
            if actions:
                entropies.append(calculate_entropy(actions))
    return entropies


def plot_entropy_comparison(output_path: Path = Path("results")):
    """缁樺埗涓夌粍瀹為獙鐔靛姣旀煴鐘跺浘"""
    output_path.mkdir(exist_ok=True)

    experiments = {
        "Baseline\n(1 agent, no norm)": "baseline",
        "Single-Norm\n(1 agent, norm)": "single_norm",
        "Multi-Free\n(3 agents, no norm)": "multi_free",
        "Multi-Norm\n(3 agents, norm)": "multi_norm",
    }

    means = []
    stds = []
    labels = []

    for label, exp_name in experiments.items():
        entropies = load_experiment_entropies(exp_name)
        if entropies:
            means.append(np.mean(entropies))
            stds.append(np.std(entropies))
            labels.append(label)

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#4CAF50", "#9C27B0", "#2196F3", "#FF5722"][: len(labels)])

    ax.set_ylabel("Strategy Entropy (bits)", fontsize=12)
    ax.set_title("Strategy Entropy Across Experimental Conditions", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 2.0)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.05,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    plt.tight_layout()
    fig.savefig(output_path / "entropy_comparison.png", dpi=150)
    plt.close()
    print("Saved entropy_comparison.png")


def plot_effect_decomposition(output_path: Path = Path("results")):
    """缁樺埗鏁堝簲鍒嗚В鍥?"""
    output_path.mkdir(exist_ok=True)

    baseline = np.mean(load_experiment_entropies("baseline"))
    multi_free = np.mean(load_experiment_entropies("multi_free"))
    multi_norm = np.mean(load_experiment_entropies("multi_norm"))

    multi_effect = multi_free - baseline
    norm_effect = multi_norm - multi_free

    fig, ax = plt.subplots(figsize=(10, 6))

    x = [0, 2, 4]
    heights = [baseline, multi_free, multi_norm]
    bar_colors = ["#4CAF50", "#2196F3", "#FF5722"]
    bar_labels = ["Baseline", "Multi-Free", "Multi-Norm"]

    bars = ax.bar(x, heights, color=bar_colors, width=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=11)

    ax.annotate("", xy=(2, multi_free), xytext=(0, baseline), arrowprops=dict(arrowstyle="->", color="red", lw=2))
    ax.text(1, (baseline + multi_free) / 2 + 0.1, f"{multi_effect:+.2f}", ha="center", fontsize=10, color="red")

    ax.annotate("", xy=(4, multi_norm), xytext=(2, multi_free), arrowprops=dict(arrowstyle="->", color="green", lw=2))
    ax.text(3, (multi_free + multi_norm) / 2 + 0.05, f"{norm_effect:+.2f}", ha="center", fontsize=10, color="green")

    ax.set_ylabel("Strategy Entropy (bits)", fontsize=12)
    ax.set_title("Effect Decomposition: Multi-agent vs Norm Effects", fontsize=14)
    ax.set_ylim(0, 1.8)

    for bar, height in zip(bars, heights):
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.05, f"{height:.2f}", ha="center", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path / "effect_decomposition.png", dpi=150)
    plt.close()
    print("Saved effect_decomposition.png")


def plot_entropy_distribution(output_path: Path = Path("results")):
    """缁樺埗鐔靛垎甯冪洿鏂瑰浘"""
    output_path.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    experiments = [
        ("baseline", "Baseline (1 agent)", "#4CAF50"),
        ("multi_free", "Multi-Free (3 agents)", "#2196F3"),
        ("multi_norm", "Multi-Norm (3 agents + norm)", "#FF5722"),
    ]

    for ax, (exp_name, title, color) in zip(axes, experiments):
        entropies = load_experiment_entropies(exp_name)
        if entropies:
            ax.hist(entropies, bins=20, color=color, alpha=0.7, edgecolor="black")
            ax.axvline(np.mean(entropies), color="red", linestyle="--", label=f"Mean: {np.mean(entropies):.2f}")
            ax.set_xlabel("Entropy (bits)")
            ax.set_title(title)
            ax.legend()

    axes[0].set_ylabel("Frequency")
    plt.tight_layout()
    fig.savefig(output_path / "entropy_distribution.png", dpi=150)
    plt.close()
    print("Saved entropy_distribution.png")


def plot_entropy_by_agent(output_path: Path = Path("results")):
    """缁樺埗 multi_norm 涓悇 agent 鐨勭喌鍒嗗竷"""
    output_path.mkdir(exist_ok=True)

    log_dir = Path("logs/multi_norm")
    if not log_dir.exists():
        return

    agent_entropies = {}
    for ep_file in sorted(log_dir.glob("episode_*.json")):
        artifact = load_episode_artifact(ep_file)
        for agent_id in get_episode_agent_ids(artifact):
            actions = get_agent_action_sequence(artifact, agent_id)
            if not actions:
                continue
            agent_entropies.setdefault(agent_id, []).append(calculate_entropy(actions))

    fig, ax = plt.subplots(figsize=(8, 5))

    agents = list(agent_entropies.keys())
    means = [np.mean(agent_entropies[agent]) for agent in agents]
    stds = [np.std(agent_entropies[agent]) for agent in agents]

    bars = ax.bar(agents, means, yerr=stds, capsize=5, color=["#4CAF50", "#2196F3", "#FF5722"][: len(agents)])

    ax.set_ylabel("Strategy Entropy (bits)")
    ax.set_title("Entropy by Agent in Multi-Norm Condition")
    ax.set_ylim(0, 2.0)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{mean:.2f}", ha="center", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path / "entropy_by_agent.png", dpi=150)
    plt.close()
    print("Saved entropy_by_agent.png")


if __name__ == "__main__":
    plot_entropy_comparison()
    plot_effect_decomposition()
    plot_entropy_distribution()
    plot_entropy_by_agent()
    print("\nAll figures saved to results/ directory")
