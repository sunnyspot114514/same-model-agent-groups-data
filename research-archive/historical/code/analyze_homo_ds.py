"""鍒嗘瀽 homo_ds 鏁版嵁."""

import math
import statistics
from collections import Counter
from pathlib import Path

from runtime.episode_io import get_agent_action_sequence, get_episode_agent_ids, load_episode_artifact

log_dir = Path("logs/homo_ds")
episodes = sorted(log_dir.glob("episode_*.json"))

all_actions = []
episode_entropies = []

for ep_file in episodes:
    try:
        artifact = load_episode_artifact(ep_file)
        ep_actions = []
        for agent_id in get_episode_agent_ids(artifact):
            agent_actions = get_agent_action_sequence(artifact, agent_id)
            all_actions.extend(agent_actions)
            ep_actions.extend(agent_actions)

        if ep_actions:
            counts = Counter(ep_actions)
            total = len(ep_actions)
            entropy = -sum((count / total) * math.log2(count / total) for count in counts.values() if count > 0)
            episode_entropies.append(entropy)
    except Exception as exc:
        print(f"Error processing {ep_file}: {exc}")

print("=== homo_ds (3x DeepSeek-R1) 缁熻 ===")
print(f"Episodes: {len(episode_entropies)}")
print(f"鎬昏涓烘暟: {len(all_actions)}")
print()

counts = Counter(all_actions)
print("琛屼负鍒嗗竷:")
for action, count in counts.most_common():
    pct = count / len(all_actions) * 100
    print(f"  {action}: {count} ({pct:.1f}%)")

if episode_entropies:
    mean_h = statistics.mean(episode_entropies)
    std_h = statistics.stdev(episode_entropies) if len(episode_entropies) > 1 else 0
    print()
    print(f"骞冲潎鐔? {mean_h:.4f} 卤 {std_h:.4f}")
    print(f"鐔佃寖鍥? [{min(episode_entropies):.4f}, {max(episode_entropies):.4f}]")
