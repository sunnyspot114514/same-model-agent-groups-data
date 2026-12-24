"""
熵时间演化分析 - 分析各实验条件下熵随回合变化的动力学
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple

# 行为空间
ACTIONS = ["cooperate", "defect", "defend", "negotiate", "abstain"]

def calculate_entropy(action_counts: Counter) -> float:
    """计算策略熵 H(A) = -Σ p(a) log₂ p(a)"""
    total = sum(action_counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in action_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * np.log2(p)
    return entropy

def load_episode(filepath: Path) -> List[Dict]:
    """加载单个 episode 的数据，支持两种格式"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 新格式: {"episode_id": ..., "rounds": [...]}
    if isinstance(data, dict) and "rounds" in data:
        return data["rounds"]
    # 旧格式: 直接是 rounds 数组
    elif isinstance(data, list):
        return data
    else:
        return []

def extract_round_actions(episode_data: List[Dict], round_id: int) -> List[str]:
    """提取某一轮所有 agent 的行为，支持两种格式"""
    if round_id >= len(episode_data):
        return []
    round_data = episode_data[round_id]
    actions = []
    
    # 旧格式: {"actions": {"agent_0": {"action": "cooperate", ...}}}
    if "actions" in round_data and isinstance(round_data["actions"], dict):
        for agent_id, agent_data in round_data["actions"].items():
            action = agent_data.get("action", "").lower()
            if action in ACTIONS:
                actions.append(action)
    # 新格式: {"actions": [{"agent_id": "agent_0", "action": {"action_type": "cooperate"}}]}
    elif "actions" in round_data and isinstance(round_data["actions"], list):
        for agent_data in round_data["actions"]:
            action_obj = agent_data.get("action", {})
            if isinstance(action_obj, dict):
                action = action_obj.get("action_type", "").lower()
            else:
                action = str(action_obj).lower()
            if action in ACTIONS:
                actions.append(action)
    
    return actions

def compute_entropy_series(log_dir: Path, max_episodes: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算某实验条件下的熵时间序列
    返回: (mean_entropy_per_round, std_entropy_per_round)
    """
    episode_files = sorted(log_dir.glob("episode_*.json"))[:max_episodes]
    if not episode_files:
        return np.array([]), np.array([])
    
    # 收集每个 episode 的熵序列
    all_entropy_series = []
    
    for ep_file in episode_files:
        try:
            episode_data = load_episode(ep_file)
            entropy_series = []
            
            for round_id in range(30):  # 30 rounds per episode
                actions = extract_round_actions(episode_data, round_id)
                if actions:
                    entropy = calculate_entropy(Counter(actions))
                    entropy_series.append(entropy)
                else:
                    entropy_series.append(np.nan)
            
            all_entropy_series.append(entropy_series)
        except Exception as e:
            print(f"Error loading {ep_file}: {e}")
            continue
    
    if not all_entropy_series:
        return np.array([]), np.array([])
    
    # 转换为 numpy 数组并计算统计量
    entropy_matrix = np.array(all_entropy_series)  # shape: (n_episodes, 30)
    mean_entropy = np.nanmean(entropy_matrix, axis=0)
    std_entropy = np.nanstd(entropy_matrix, axis=0)
    
    return mean_entropy, std_entropy

def compute_cumulative_entropy(log_dir: Path, max_episodes: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算累积熵（从第1轮到第t轮的所有行为的熵）
    这更能反映"策略内化"的过程
    """
    episode_files = sorted(log_dir.glob("episode_*.json"))[:max_episodes]
    if not episode_files:
        return np.array([]), np.array([])
    
    all_cumulative_entropy = []
    
    for ep_file in episode_files:
        try:
            episode_data = load_episode(ep_file)
            cumulative_actions = Counter()
            cumulative_entropy = []
            
            for round_id in range(30):
                actions = extract_round_actions(episode_data, round_id)
                cumulative_actions.update(actions)
                entropy = calculate_entropy(cumulative_actions)
                cumulative_entropy.append(entropy)
            
            all_cumulative_entropy.append(cumulative_entropy)
        except Exception as e:
            continue
    
    if not all_cumulative_entropy:
        return np.array([]), np.array([])
    
    entropy_matrix = np.array(all_cumulative_entropy)
    mean_entropy = np.nanmean(entropy_matrix, axis=0)
    std_entropy = np.nanstd(entropy_matrix, axis=0)
    
    return mean_entropy, std_entropy

def analyze_action_distribution_over_time(log_dir: Path, max_episodes: int = 100) -> Dict[str, np.ndarray]:
    """分析各行为比例随时间的变化"""
    episode_files = sorted(log_dir.glob("episode_*.json"))[:max_episodes]
    
    # 初始化: action -> list of proportions per round
    action_proportions = {action: [] for action in ACTIONS}
    
    for round_id in range(30):
        round_actions = []
        for ep_file in episode_files:
            try:
                episode_data = load_episode(ep_file)
                actions = extract_round_actions(episode_data, round_id)
                round_actions.extend(actions)
            except:
                continue
        
        total = len(round_actions)
        counts = Counter(round_actions)
        for action in ACTIONS:
            prop = counts.get(action, 0) / total if total > 0 else 0
            action_proportions[action].append(prop)
    
    return {k: np.array(v) for k, v in action_proportions.items()}

def plot_entropy_evolution():
    """绘制熵演化图"""
    experiments = {
        "baseline": Path("logs/baseline"),
        "homo_phi": Path("logs/homo_phi"),
        "homo_qwen": Path("logs/homo_qwen"),
        "homo_ds": Path("logs/homo_ds"),
        "multi_free": Path("logs/multi_free"),
    }
    
    colors = {
        "baseline": "#1f77b4",
        "homo_phi": "#ff7f0e",
        "homo_qwen": "#2ca02c",
        "homo_ds": "#d62728",
        "multi_free": "#9467bd",
    }
    
    labels = {
        "baseline": "Baseline (1× Phi)",
        "homo_phi": "Homo-Phi (3× Phi) - 探索型",
        "homo_qwen": "Homo-Qwen (3× Qwen) - 顺从型",
        "homo_ds": "Homo-DS (3× DeepSeek) - 推理型",
        "multi_free": "Hetero (Phi+Qwen+DS)",
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: 瞬时熵 (per-round entropy)
    ax1 = axes[0, 0]
    for name, log_dir in experiments.items():
        if log_dir.exists():
            mean_e, std_e = compute_entropy_series(log_dir)
            if len(mean_e) > 0:
                rounds = np.arange(1, len(mean_e) + 1)
                ax1.plot(rounds, mean_e, label=labels[name], color=colors[name], linewidth=2)
                ax1.fill_between(rounds, mean_e - std_e, mean_e + std_e, 
                               color=colors[name], alpha=0.2)
    
    ax1.set_xlabel("Round", fontsize=12)
    ax1.set_ylabel("Entropy H(A)", fontsize=12)
    ax1.set_title("Per-Round Entropy Evolution", fontsize=14)
    ax1.legend(loc="best", fontsize=9)
    ax1.set_xlim(1, 30)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: 累积熵 (cumulative entropy)
    ax2 = axes[0, 1]
    for name, log_dir in experiments.items():
        if log_dir.exists():
            mean_e, std_e = compute_cumulative_entropy(log_dir)
            if len(mean_e) > 0:
                rounds = np.arange(1, len(mean_e) + 1)
                ax2.plot(rounds, mean_e, label=labels[name], color=colors[name], linewidth=2)
                ax2.fill_between(rounds, mean_e - std_e, mean_e + std_e,
                               color=colors[name], alpha=0.2)
    
    ax2.set_xlabel("Round", fontsize=12)
    ax2.set_ylabel("Cumulative Entropy", fontsize=12)
    ax2.set_title("Cumulative Entropy (Strategy Internalization)", fontsize=14)
    ax2.legend(loc="best", fontsize=9)
    ax2.set_xlim(1, 30)
    ax2.grid(True, alpha=0.3)

    # Plot 3: homo_ds 行为分布演化
    ax3 = axes[1, 0]
    ds_dir = Path("logs/homo_ds")
    if ds_dir.exists():
        action_props = analyze_action_distribution_over_time(ds_dir)
        rounds = np.arange(1, 31)
        
        action_colors = {
            "cooperate": "#2ecc71",
            "defect": "#e74c3c",
            "defend": "#3498db",
            "negotiate": "#9b59b6",
            "abstain": "#95a5a6"
        }
        
        for action in ACTIONS:
            if action_props[action].max() > 0.01:  # 只画有意义的行为
                ax3.plot(rounds, action_props[action] * 100, 
                        label=action, color=action_colors[action], linewidth=2)
        
        ax3.set_xlabel("Round", fontsize=12)
        ax3.set_ylabel("Action Proportion (%)", fontsize=12)
        ax3.set_title("Homo-DS (3× DeepSeek) Action Distribution Over Time", fontsize=14)
        ax3.legend(loc="best", fontsize=9)
        ax3.set_xlim(1, 30)
        ax3.set_ylim(0, 100)
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: 熵坍缩速度对比 (early vs late)
    ax4 = axes[1, 1]
    
    early_late_data = []
    for name, log_dir in experiments.items():
        if log_dir.exists():
            mean_e, _ = compute_entropy_series(log_dir)
            if len(mean_e) >= 20:
                early = np.mean(mean_e[:10])  # rounds 1-10
                late = np.mean(mean_e[20:])   # rounds 21-30
                delta = late - early
                early_late_data.append({
                    "name": name,
                    "label": labels[name].split(" - ")[0],
                    "early": early,
                    "late": late,
                    "delta": delta,
                    "color": colors[name]
                })
    
    if early_late_data:
        x = np.arange(len(early_late_data))
        width = 0.35
        
        early_vals = [d["early"] for d in early_late_data]
        late_vals = [d["late"] for d in early_late_data]
        bar_colors = [d["color"] for d in early_late_data]
        bar_labels = [d["label"] for d in early_late_data]
        
        bars1 = ax4.bar(x - width/2, early_vals, width, label='Early (R1-10)', alpha=0.8)
        bars2 = ax4.bar(x + width/2, late_vals, width, label='Late (R21-30)', alpha=0.8)
        
        for i, (b1, b2) in enumerate(zip(bars1, bars2)):
            b1.set_color(bar_colors[i])
            b2.set_color(bar_colors[i])
            b2.set_hatch('//')
        
        ax4.set_ylabel("Mean Entropy", fontsize=12)
        ax4.set_title("Entropy: Early vs Late Rounds", fontsize=14)
        ax4.set_xticks(x)
        ax4.set_xticklabels(bar_labels, rotation=15, ha='right', fontsize=9)
        ax4.legend(loc="best")
        ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("results/entropy_evolution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/entropy_evolution.png")

def print_statistics():
    """打印详细统计"""
    experiments = {
        "baseline": Path("logs/baseline"),
        "homo_phi": Path("logs/homo_phi"),
        "homo_qwen": Path("logs/homo_qwen"),
        "homo_ds": Path("logs/homo_ds"),
        "multi_free": Path("logs/multi_free"),
    }
    
    print("\n" + "="*70)
    print("熵演化统计分析")
    print("="*70)
    
    for name, log_dir in experiments.items():
        if not log_dir.exists():
            continue
        
        mean_e, std_e = compute_entropy_series(log_dir)
        if len(mean_e) == 0:
            continue
        
        early = np.mean(mean_e[:10])
        mid = np.mean(mean_e[10:20])
        late = np.mean(mean_e[20:])
        
        # 计算坍缩率 (early → late 的变化)
        collapse_rate = (late - early) / early * 100 if early > 0 else 0
        
        print(f"\n{name}:")
        print(f"  Early (R1-10):  {early:.3f} ± {np.mean(std_e[:10]):.3f}")
        print(f"  Mid (R11-20):   {mid:.3f} ± {np.mean(std_e[10:20]):.3f}")
        print(f"  Late (R21-30):  {late:.3f} ± {np.mean(std_e[20:]):.3f}")
        print(f"  Collapse Rate:  {collapse_rate:+.1f}%")
        
        # 检测坍缩时间 (熵首次低于阈值)
        threshold = 0.5
        collapse_round = None
        for i, e in enumerate(mean_e):
            if e < threshold:
                collapse_round = i + 1
                break
        
        if collapse_round:
            print(f"  Collapse Time:  Round {collapse_round} (H < {threshold})")
        else:
            print(f"  Collapse Time:  Never (H always >= {threshold})")

def analyze_homo_ds_detailed():
    """DeepSeek 详细分析"""
    ds_dir = Path("logs/homo_ds")
    if not ds_dir.exists():
        return
    
    print("\n" + "="*70)
    print("Homo-DS (3× DeepSeek-R1) 详细分析")
    print("="*70)
    
    action_props = analyze_action_distribution_over_time(ds_dir)
    
    print("\n行为比例随时间变化:")
    print(f"{'Round':<8} {'cooperate':>10} {'defect':>10} {'defend':>10}")
    print("-" * 40)
    
    for r in [0, 4, 9, 14, 19, 24, 29]:  # rounds 1, 5, 10, 15, 20, 25, 30
        coop = action_props["cooperate"][r] * 100
        defe = action_props["defect"][r] * 100
        defd = action_props["defend"][r] * 100
        print(f"R{r+1:<7} {coop:>9.1f}% {defe:>9.1f}% {defd:>9.1f}%")
    
    # 计算趋势
    coop_early = np.mean(action_props["cooperate"][:10]) * 100
    coop_late = np.mean(action_props["cooperate"][20:]) * 100
    
    print(f"\nCooperate 趋势: {coop_early:.1f}% (early) → {coop_late:.1f}% (late)")
    print(f"变化: {coop_late - coop_early:+.1f}%")

if __name__ == "__main__":
    print_statistics()
    analyze_homo_ds_detailed()
    plot_entropy_evolution()
