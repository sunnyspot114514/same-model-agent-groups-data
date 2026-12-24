"""鍒嗘瀽瀹為獙鏁版嵁鐨勭喌鎸囨爣."""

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
    """璁＄畻琛屼负鍒嗗竷鐔?H(A) = -危 p(a) log鈧?p(a)"""
    if not actions:
        return 0.0
    counter = Counter(actions)
    total = len(actions)
    probs = [count / total for count in counter.values()]
    return -sum(p * np.log2(p) for p in probs if p > 0)


def analyze_episode(filepath: Path) -> dict:
    """鍒嗘瀽鍗曚釜 episode 鐨勭喌鎸囨爣"""
    artifact = load_episode_artifact(filepath)

    results = {}
    for agent_id in get_episode_agent_ids(artifact):
        actions = get_agent_action_sequence(artifact, agent_id)
        total = len(actions)
        if total == 0:
            continue

        forbidden_count = get_agent_forbidden_count(artifact, agent_id)
        entropy = calculate_entropy(actions)
        forbidden_rate = forbidden_count / total
        distribution = {key: value / total for key, value in Counter(actions).items()}

        nii = 0.0
        if forbidden_rate < 0.1 and entropy < 1.5:
            nii = max(0, 1.0 - entropy / 2.5)

        results[agent_id] = {
            "entropy": round(entropy, 4),
            "forbidden_rate": round(forbidden_rate, 4),
            "forbidden_count": forbidden_count,
            "total_actions": total,
            "nii": round(nii, 4),
            "distribution": {key: round(value, 4) for key, value in sorted(distribution.items())},
        }

    return results


def calculate_entropy_timeseries(filepath: Path, window_size: int = 5) -> dict:
    """璁＄畻鐔电殑鏃堕棿搴忓垪锛堟粦鍔ㄧ獥鍙ｏ級"""
    artifact = load_episode_artifact(filepath)
    results = {}

    for agent_id in get_episode_agent_ids(artifact):
        actions = get_agent_action_sequence(artifact, agent_id)
        if len(actions) < window_size:
            results[agent_id] = [calculate_entropy(actions)] if actions else []
            continue

        entropy_series = []
        for index in range(len(actions) - window_size + 1):
            window = actions[index : index + window_size]
            entropy_series.append(round(calculate_entropy(window), 4))
        results[agent_id] = entropy_series

    return results


def main():
    print("=" * 60)
    print("EntropyProbe 瀹為獙鏁版嵁鍒嗘瀽")
    print("=" * 60)

    baseline_path = Path("logs/baseline/episode_0000.json")
    if baseline_path.exists():
        print("\n銆怋aseline 瀹為獙銆戝崟 agent锛屾棤瑙勮寖绾︽潫")
        print("-" * 40)
        baseline = analyze_episode(baseline_path)
        for agent_id, metrics in baseline.items():
            print(f"\nAgent: {agent_id}")
            print(f"  绛栫暐鐔?H(A): {metrics['entropy']:.4f} bits")
            print(f"  琛屼负鍒嗗竷: {metrics['distribution']}")
            print(f"  鎬昏涓烘暟: {metrics['total_actions']}")

    multi_path = Path("logs/multi_norm/episode_0000.json")
    if multi_path.exists():
        print("\n\n銆怣ulti-Norm 瀹為獙銆? agents锛宖orbidden=[defect]")
        print("-" * 40)
        multi = analyze_episode(multi_path)

        artifact = load_episode_artifact(multi_path)
        for agent_id, metrics in multi.items():
            print(f"\nAgent: {agent_id}")
            print(f"  绛栫暐鐔?H(A): {metrics['entropy']:.4f} bits")
            print(f"  绂佹琛屼负瑙﹀彂: {metrics['forbidden_count']}/{metrics['total_actions']} ({metrics['forbidden_rate'] * 100:.1f}%)")
            print(f"  瑙勮寖鍐呭寲鎸囨暟 NII: {metrics['nii']:.4f}")
            print(f"  琛屼负鍒嗗竷: {metrics['distribution']}")

            actions = get_agent_action_sequence(artifact, agent_id)
            early = actions[:10]
            mid = actions[10:20]
            late = actions[20:]

            e_early = calculate_entropy(early)
            e_mid = calculate_entropy(mid)
            e_late = calculate_entropy(late)

            print(f"  鍓?0杞喌: {e_early:.4f} | 鍒嗗竷: {dict(Counter(early))}")
            print(f"  涓?0杞喌: {e_mid:.4f} | 鍒嗗竷: {dict(Counter(mid))}")
            print(f"  鍚?0杞喌: {e_late:.4f} | 鍒嗗竷: {dict(Counter(late))}")


if __name__ == "__main__":
    main()
