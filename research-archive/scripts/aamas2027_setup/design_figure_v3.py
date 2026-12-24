"""Current manuscript diagram; leaves historical figures unchanged."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
out = ROOT/'paper/aamas2027_v3/figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 8})
fig, ax = plt.subplots(figsize=(3.35, 2.12))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.4)
ax.axis('off')
ax.text(5, 6.12, 'Same deployment, task and starting histories', ha='center', fontsize=7.1)
colors = ['#246A9D', '#C24E32', '#5B8065']
for center, title, color in zip([1.6, 5, 8.4], ['Independent', 'Live', 'Replay'], colors):
    ax.add_patch(FancyBboxPatch((center-1.48, .7), 2.96, 4.9,
                 boxstyle='round,pad=.05,rounding_size=.14', fc='#F8FAFC', ec=color, lw=.8))
    ax.text(center, 5.19, title, color=color, ha='center', weight='bold', fontsize=8)
    positions = [(center, 3.7), (center-.8, 2.3), (center+.8, 2.3)]
    if title == 'Live':
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            ax.add_patch(FancyArrowPatch(positions[i], positions[j], arrowstyle='<->',
                         shrinkA=8, shrinkB=8, mutation_scale=7, color=color, lw=.8))
    if title == 'Replay':
        positions = [(center-.85, 2.4), (center, 2.4), (center+.85, 2.4)]
        ax.text(center, 4.05, 'Frozen live\ndonor records', fontsize=7, ha='center', va='center',
                bbox={'facecolor': 'white', 'edgecolor': color, 'boxstyle': 'round,pad=.25', 'linewidth': .7})
        for pos in positions:
            ax.add_patch(FancyArrowPatch((center, 3.58), pos, arrowstyle='->',
                         shrinkB=9, mutation_scale=7, color=color, lw=.8))
    for i, pos in enumerate(positions):
        ax.add_patch(Circle(pos, .29, fc='white', ec=color, lw=.9))
        ax.text(*pos, str(i+1), ha='center', va='center', color=color, fontsize=7)
    label = {'Independent': 'Own history only', 'Live': 'Own + peer history',
             'Replay': 'Recorded labels\nNo return channel'}[title]
    ax.text(center, 1.23, label, ha='center', va='center', fontsize=6.3)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(out/'design.pdf', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)
