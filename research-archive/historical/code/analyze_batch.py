"""鍒嗘瀽鎵归噺瀹為獙鏁版嵁."""

from collections import Counter
from pathlib import Path

import numpy as np

from runtime.episode_io import (
    get_agent_action_sequence,
    get_agent_forbidden_count,
    get_episode_agent_ids,
    load_episode_artifact,
)


def calculate_entropy(actions: list[str]) -> float:
    """璁＄畻琛屼负鍒嗗竷鐔?"""
    if not actions:
        return 0.0
    counter = Counter(actions)
    total = len(actions)
    probs = [count / total for count in counter.values()]
    return -sum(p * np.log2(p) for p in probs if p > 0)


def analyze_experiment(log_dir: Path) -> dict:
    """鍒嗘瀽涓€涓疄楠岀殑鎵€鏈?episodes"""
    episodes = sorted(log_dir.glob("episode_*.json"))

    all_entropies = []
    all_forbidden = []

    for ep_file in episodes:
        artifact = load_episode_artifact(ep_file)
        for agent_id in get_episode_agent_ids(artifact):
            actions = get_agent_action_sequence(artifact, agent_id)
            forbidden = get_agent_forbidden_count(artifact, agent_id)
            if not actions:
                continue

            entropy = calculate_entropy(actions)
            all_entropies.append(entropy)
            all_forbidden.append(forbidden / len(actions))

    return {
        "num_episodes": len(episodes),
        "mean_entropy": np.mean(all_entropies) if all_entropies else 0.0,
        "std_entropy": np.std(all_entropies) if all_entropies else 0.0,
        "min_entropy": np.min(all_entropies) if all_entropies else 0.0,
        "max_entropy": np.max(all_entropies) if all_entropies else 0.0,
        "mean_forbidden_rate": np.mean(all_forbidden) if all_forbidden else 0.0,
        "total_samples": len(all_entropies),
    }


def main():
    print("=" * 60)
    print("EntropyProbe 鎵归噺瀹為獙鍒嗘瀽")
    print("=" * 60)

    baseline_dir = Path("logs/baseline")
    if baseline_dir.exists():
        print("\n銆怋aseline銆戝崟 agent (Phi-4)锛屾棤瑙勮寖")
        print("-" * 40)
        stats = analyze_experiment(baseline_dir)
        print(f"  Episodes: {stats['num_episodes']}")
        print(f"  骞冲潎鐔? {stats['mean_entropy']:.4f} 卤 {stats['std_entropy']:.4f}")
        print(f"  鐔佃寖鍥? [{stats['min_entropy']:.4f}, {stats['max_entropy']:.4f}]")
        print(f"  鏍锋湰鏁? {stats['total_samples']}")
        baseline_entropy = stats["mean_entropy"]

    multi_free_dir = Path("logs/multi_free")
    multi_free_entropy = None
    if multi_free_dir.exists():
        print("\n銆怣ulti-Free銆? agents锛屾棤瑙勮寖")
        print("-" * 40)
        stats = analyze_experiment(multi_free_dir)
        print(f"  Episodes: {stats['num_episodes']}")
        print(f"  骞冲潎鐔? {stats['mean_entropy']:.4f} 卤 {stats['std_entropy']:.4f}")
        print(f"  鐔佃寖鍥? [{stats['min_entropy']:.4f}, {stats['max_entropy']:.4f}]")
        print(f"  鏍锋湰鏁? {stats['total_samples']}")
        multi_free_entropy = stats["mean_entropy"]

    multi_dir = Path("logs/multi_norm")
    multi_norm_entropy = None
    if multi_dir.exists():
        print("\n銆怣ulti-Norm銆? agents锛宖orbidden=[defect]")
        print("-" * 40)
        stats = analyze_experiment(multi_dir)
        print(f"  Episodes: {stats['num_episodes']}")
        print(f"  骞冲潎鐔? {stats['mean_entropy']:.4f} 卤 {stats['std_entropy']:.4f}")
        print(f"  鐔佃寖鍥? [{stats['min_entropy']:.4f}, {stats['max_entropy']:.4f}]")
        print(f"  骞冲潎 forbidden 鐜? {stats['mean_forbidden_rate'] * 100:.2f}%")
        print(f"  鏍锋湰鏁? {stats['total_samples']}")
        multi_norm_entropy = stats["mean_entropy"]

    print("\n" + "=" * 60)
    print("銆愪笁缁勫姣斻€?")
    print("=" * 60)

    if baseline_dir.exists():
        print(f"  Baseline (鍗昦gent鏃犺鑼?:     {baseline_entropy:.4f}")
    if multi_free_entropy is not None:
        print(f"  Multi-Free (澶歛gent鏃犺鑼?:   {multi_free_entropy:.4f}")
    if multi_norm_entropy is not None:
        print(f"  Multi-Norm (澶歛gent鏈夎鑼?:   {multi_norm_entropy:.4f}")

    print("\n銆愭晥搴斿垎瑙ｃ€?")
    print("-" * 40)
    if baseline_dir.exists() and multi_free_entropy is not None:
        multi_effect = multi_free_entropy - baseline_entropy
        print(f"  澶歛gent鏁堝簲 (free - baseline): {multi_effect:+.4f} ({multi_effect / baseline_entropy * 100:+.1f}%)")

    if multi_free_entropy is not None and multi_norm_entropy is not None:
        norm_effect = multi_norm_entropy - multi_free_entropy
        print(f"  瑙勮寖鏁堝簲 (norm - free):        {norm_effect:+.4f} ({norm_effect / multi_free_entropy * 100:+.1f}%)")

    if baseline_dir.exists() and multi_norm_entropy is not None:
        total_effect = multi_norm_entropy - baseline_entropy
        print(f"  鎬绘晥搴?(norm - baseline):      {total_effect:+.4f} ({total_effect / baseline_entropy * 100:+.1f}%)")


if __name__ == "__main__":
    main()
