"""
完整统计分析 - 包含 t-test, ANOVA, NII_trend, Entropy_Suppression
"""
import numpy as np
from pathlib import Path
from collections import Counter
from scipy import stats
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from runtime.episode_io import get_rounds, load_episode_artifact

# 行为空间
ACTIONS = ["cooperate", "defect", "defend", "negotiate", "abstain"]
H_MAX = np.log2(5)  # 最大熵 ≈ 2.32

def calculate_entropy(action_counts: Counter) -> float:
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
    return get_rounds(load_episode_artifact(filepath))

def extract_round_actions(episode_data: List[Dict], round_id: int) -> List[str]:
    if round_id >= len(episode_data):
        return []
    round_data = episode_data[round_id]
    actions = []
    if "actions" in round_data and isinstance(round_data["actions"], dict):
        for agent_id, agent_data in round_data["actions"].items():
            action = agent_data.get("action", "").lower()
            if action in ACTIONS:
                actions.append(action)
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


def get_episode_entropy(log_dir: Path, max_episodes: int = 100) -> List[float]:
    """获取每个 episode 的平均熵"""
    episode_files = sorted(log_dir.glob("episode_*.json"))[:max_episodes]
    entropies = []
    for ep_file in episode_files:
        try:
            episode_data = load_episode(ep_file)
            all_actions = []
            for round_id in range(30):
                all_actions.extend(extract_round_actions(episode_data, round_id))
            if all_actions:
                entropies.append(calculate_entropy(Counter(all_actions)))
        except:
            continue
    return entropies

def entropy_suppression(H: float) -> float:
    """熵抑制度 (快照版 NII): 1 - H/H_max"""
    return max(0, 1 - H / H_MAX)

def compute_nii_trend(log_dir: Path, window: int = 10) -> Dict:
    """
    计算 NII_trend (趋势版)
    检测: forbidden → 0 AND entropy declining
    """
    episode_files = sorted(log_dir.glob("episode_*.json"))
    
    nii_values = []
    for ep_file in episode_files:
        try:
            episode_data = load_episode(ep_file)
            entropy_series = []
            forbidden_series = []
            
            for round_id in range(30):
                actions = extract_round_actions(episode_data, round_id)
                if actions:
                    entropy_series.append(calculate_entropy(Counter(actions)))
                    # 检查 forbidden (这里假设没有 forbidden，因为是 free 实验)
                    forbidden_series.append(0)
            
            if len(entropy_series) >= window:
                # 计算最后 window 轮的熵斜率
                x = np.arange(window)
                y = entropy_series[-window:]
                slope, _, _, _, _ = stats.linregress(x, y)
                
                # NII_trend: 如果熵在下降，返回斜率绝对值
                if slope < 0:
                    nii_values.append(abs(slope))
                else:
                    nii_values.append(0)
        except:
            continue
    
    return {
        "mean": np.mean(nii_values) if nii_values else 0,
        "std": np.std(nii_values) if nii_values else 0,
        "n": len(nii_values)
    }

# ============== 统计检验 ==============

def run_statistical_tests():
    """运行完整统计检验"""
    experiments = {
        "baseline": Path("logs/baseline"),
        "homo_phi": Path("logs/homo_phi"),
        "homo_qwen": Path("logs/homo_qwen"),
        "homo_ds": Path("logs/homo_ds"),
        "multi_free": Path("logs/multi_free"),
        "multi_norm": Path("logs/multi_norm"),
    }
    
    # 收集数据
    data = {}
    for name, log_dir in experiments.items():
        if log_dir.exists():
            entropies = get_episode_entropy(log_dir)
            if entropies:
                data[name] = entropies
    
    print("=" * 70)
    print("1. 描述性统计")
    print("=" * 70)
    
    for name, entropies in data.items():
        es = entropy_suppression(np.mean(entropies))
        print(f"{name:15} n={len(entropies):3}  H={np.mean(entropies):.3f}±{np.std(entropies):.3f}  ES={es:.3f}")
    
    print("\n" + "=" * 70)
    print("2. 两两 t-test (Welch's t-test)")
    print("=" * 70)
    
    comparisons = [
        ("baseline", "multi_free"),
        ("baseline", "homo_phi"),
        ("homo_phi", "homo_qwen"),
        ("homo_phi", "homo_ds"),
        ("homo_ds", "homo_qwen"),
        ("multi_free", "homo_ds"),
        ("multi_free", "multi_norm"),
    ]
    
    print(f"{'Comparison':<30} {'t-stat':>10} {'p-value':>12} {'Sig':>6} {'Cohen d':>10}")
    print("-" * 70)
    
    for a, b in comparisons:
        if a in data and b in data:
            t_stat, p_val = stats.ttest_ind(data[a], data[b], equal_var=False)
            
            # Cohen's d
            pooled_std = np.sqrt((np.std(data[a])**2 + np.std(data[b])**2) / 2)
            cohen_d = (np.mean(data[a]) - np.mean(data[b])) / pooled_std if pooled_std > 0 else 0
            
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
            print(f"{a} vs {b:<15} {t_stat:>10.3f} {p_val:>12.2e} {sig:>6} {cohen_d:>10.3f}")

    
    print("\n" + "=" * 70)
    print("3. One-way ANOVA (所有条件)")
    print("=" * 70)
    
    groups = [v for v in data.values()]
    if len(groups) >= 2:
        f_stat, p_val = stats.f_oneway(*groups)
        print(f"F-statistic: {f_stat:.3f}")
        print(f"p-value: {p_val:.2e}")
        print(f"Significant: {'Yes (p < 0.001)' if p_val < 0.001 else 'Yes (p < 0.05)' if p_val < 0.05 else 'No'}")
    
    # Kruskal-Wallis (非参数)
    print("\n" + "=" * 70)
    print("4. Kruskal-Wallis H-test (非参数)")
    print("=" * 70)
    
    h_stat, p_val = stats.kruskal(*groups)
    print(f"H-statistic: {h_stat:.3f}")
    print(f"p-value: {p_val:.2e}")
    
    print("\n" + "=" * 70)
    print("5. NII_trend (趋势版规范内化指数)")
    print("=" * 70)
    
    for name, log_dir in experiments.items():
        if log_dir.exists():
            nii = compute_nii_trend(log_dir)
            print(f"{name:15} NII_trend={nii['mean']:.4f}±{nii['std']:.4f} (n={nii['n']})")
    
    print("\n" + "=" * 70)
    print("6. Entropy Suppression (熵抑制度)")
    print("=" * 70)
    
    for name, entropies in data.items():
        mean_h = np.mean(entropies)
        es = entropy_suppression(mean_h)
        print(f"{name:15} H={mean_h:.3f}  ES={es:.3f} ({es*100:.1f}% suppressed)")
    
    return data

def plot_comprehensive():
    """生成综合可视化"""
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
    
    data = {}
    for name, log_dir in experiments.items():
        if log_dir.exists():
            entropies = get_episode_entropy(log_dir)
            if entropies:
                data[name] = entropies
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Box plot
    ax1 = axes[0, 0]
    box_data = [data[k] for k in data.keys()]
    box_labels = list(data.keys())
    bp = ax1.boxplot(box_data, labels=box_labels, patch_artist=True)
    for patch, name in zip(bp['boxes'], box_labels):
        patch.set_facecolor(colors.get(name, 'gray'))
        patch.set_alpha(0.7)
    ax1.set_ylabel("Episode Entropy", fontsize=12)
    ax1.set_title("Entropy Distribution by Condition", fontsize=14)
    ax1.tick_params(axis='x', rotation=15)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Entropy Suppression bar
    ax2 = axes[0, 1]
    names = list(data.keys())
    es_values = [entropy_suppression(np.mean(data[n])) for n in names]
    bars = ax2.bar(names, es_values, color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax2.set_ylabel("Entropy Suppression (1 - H/H_max)", fontsize=12)
    ax2.set_title("Entropy Suppression by Condition", fontsize=14)
    ax2.tick_params(axis='x', rotation=15)
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, val in zip(bars, es_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Mean entropy comparison
    ax3 = axes[1, 0]
    means = [np.mean(data[n]) for n in names]
    stds = [np.std(data[n]) for n in names]
    x = np.arange(len(names))
    bars = ax3.bar(x, means, yerr=stds, capsize=5, 
                   color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=15)
    ax3.set_ylabel("Mean Entropy ± SD", fontsize=12)
    ax3.set_title("Mean Entropy by Condition", fontsize=14)
    ax3.axhline(y=H_MAX, color='red', linestyle='--', label=f'H_max={H_MAX:.2f}')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Model typology scatter
    ax4 = axes[1, 1]
    # x = mean entropy, y = entropy suppression
    for name in names:
        mean_h = np.mean(data[name])
        es = entropy_suppression(mean_h)
        ax4.scatter(mean_h, es, s=200, c=colors.get(name, 'gray'), 
                   label=name, alpha=0.8, edgecolors='black')
    
    ax4.set_xlabel("Mean Entropy H(A)", fontsize=12)
    ax4.set_ylabel("Entropy Suppression", fontsize=12)
    ax4.set_title("Model Typology Space", fontsize=14)
    ax4.legend(loc='best', fontsize=9)
    ax4.set_xlim(-0.1, H_MAX + 0.1)
    ax4.set_ylim(-0.05, 1.05)
    ax4.grid(True, alpha=0.3)
    
    # 添加区域标注
    ax4.axvline(x=0.5, color='gray', linestyle=':', alpha=0.5)
    ax4.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    ax4.text(0.1, 0.9, 'Compliant\n(Low H, High ES)', fontsize=9, ha='center')
    ax4.text(1.8, 0.1, 'Exploratory\n(High H, Low ES)', fontsize=9, ha='center')
    
    plt.tight_layout()
    plt.savefig("results/complete_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: results/complete_analysis.png")

if __name__ == "__main__":
    run_statistical_tests()
    plot_comprehensive()
