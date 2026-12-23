"""Render README figures from released analysis tables. Run from repository root."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "svg.fonttype": "none", "svg.hashsalt": "aamas1714-readme",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#24364a", "text.color": "#172b45",
                     "xtick.color": "#34465d", "ytick.color": "#34465d"})
BLUE, ORANGE, TEAL = "#2477a5", "#be5e24", "#3b8f83"

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def tune(ax):
    ax.grid(axis="y", alpha=.17)
    ax.set_axisbelow(True)

def panel_head(ax, title, ylabel, labels):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(labels)), labels)
    tune(ax)

def header(fig, title, caption):
    fig.suptitle(title, x=.058, y=.98, ha="left", fontsize=17, fontweight="bold")
    fig.text(.058, .917, caption, fontsize=9, ha="left", color="#465b72")

def historical(read):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8))
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.1, hspace=.65, wspace=.31)
    header(fig, "Historical pilots: when behavior concentrates",
           "100 episodes per condition. These are separate pilot manipulations, not one dose-response curve.")
    strength = read("norm_strength")
    assert [r["norm_mode"] for r in strength] == ["soft","strong","hard_mask","multi_rule"]
    modes = ["Soft", "Strong", "Hard mask", "Multi-rule"]
    x = np.arange(4)
    ax = axes[0,0]
    for field, title, off, color in [("cooperate_rate","Cooperate",-.19,BLUE),
                                     ("mean_forbidden_rate","Forbidden",.19,ORANGE)]:
        vals=[100*float(r[field]) for r in strength]
        bars=ax.bar(x+off,vals,width=.35,color=color,label=title)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=2, fontsize=8)
    panel_head(ax,"A. Recorded rates","Rate (%)",modes)
    ax.set_ylim(0,119)
    ax.legend(frameon=False,loc="upper center",ncols=2)
    ax=axes[0,1]
    vals=[float(r["mean_entropy"]) for r in strength]
    bars=ax.bar(x,vals,color=TEAL,width=.62)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=3)
    panel_head(ax,"B. Behavior entropy","Entropy (bits)",modes)
    ax.set_ylim(0,1.20)
    ax=axes[1,0]
    wording=[r for r in read("single_agent_norm_wording") if r["forbidden_target"]=="defect"]
    assert [r["prompt_variant"] for r in wording]==["soft_default","forbidden_hard","forbidden_deontic","forbidden_penalty_text","positive_reframe"]
    vals=[100*float(r["cooperate_rate"]) for r in wording]
    bars=ax.bar(range(5),vals,color=BLUE,width=.64)
    ax.bar_label(bars,labels=[f"{v:g}%" for v in vals],padding=3,fontsize=8)
    panel_head(ax,"C. Single-agent wording (Phi-4-mini)","Cooperate (%)",
               ["Default","Strict","Duty","Penalty","Positive"])
    ax.set_ylim(0,117)
    ax=axes[1,1]
    lookup={r["condition"]:r for r in read("commons_conditions")}
    for label,s,off,col in [("Solo","solo_",-.22,BLUE),("Scripted","solo_",0,ORANGE),("Same-model","homo_",.22,TEAL)]:
        vals=[100*float(lookup["commons_"+s+m+("_exposed" if label=="Scripted" else "")]["cooperate_rate"]) for m in ("phi","qwen","ds")]
        ax.bar(np.arange(3)+off,vals,width=.20,color=col,label=label)
    panel_head(ax,"D. Cooperation under commons framing","Cooperate (%)",["Phi","Qwen","DeepSeek"])
    ax.legend(frameon=False,loc="upper center",ncols=3,fontsize=8)
    ax.set_ylim(0,122)
    return fig

def gates(panels):
    fig, (ax,bx)=plt.subplots(1,2,figsize=(9.8,4.6))
    fig.subplots_adjust(left=.09,right=.97,top=.78,bottom=.15,wspace=.34)
    header(fig,"A unanimity gate passes more right and wrong answers",
           "Retrospective analysis: 100 initially split DeepSeek questions, scored at the final update.")
    arms=("independent","live")
    counts=[]; flips=[]
    for arm in arms:
        rows=[p for p in panels if p["profile"]=="deepseek_official" and p["channel"]==arm and p["step"]=="2"]
        assert len({p["question_id"] for p in rows})==len(rows)==100
        assert all(int(p["invalid"])==0 for p in rows)
        right=sum(float(r["agreement"])==1 and float(r["accuracy"])==1 for r in rows)
        wrong=sum(int(float(r["wrong_unanimity"])) for r in rows)
        counts.append((right,wrong))
        flips.append(tuple(sum(int(r[key]) for r in rows) for key in ("wrong_to_correct","correct_to_wrong")))
    assert counts==[(20,21),(30,31)] and flips==[(46,47),(62,63)]
    x=np.arange(2); r,w=map(np.array,zip(*counts))
    a=ax.bar(x,r,width=.54,color=BLUE,label="Correct")
    b=ax.bar(x,w,width=.54,bottom=r,color=ORANGE,label="Wrong")
    ax.bar_label(a,label_type="center",color="white",fontweight="bold")
    ax.bar_label(b,label_type="center",color="white",fontweight="bold")
    ax.bar_label(b,labels=[f"{i}/100" for i in r+w],padding=3)
    panel_head(ax,"A. Unanimous answers","Questions passed",["Independent","Live"])
    ax.set_ylim(0,89);ax.legend(frameon=False,ncols=2,loc="upper left")
    for i,(vals,label,col) in enumerate(zip(zip(*flips),("Wrong → correct","Correct → wrong"),(BLUE,ORANGE))):
        bars=bx.bar(x+(i-.5)*.30,vals,width=.28,color=col,label=label)
        bx.bar_label(bars,padding=2)
    panel_head(bx,"B. Answer changes (300 slots per arm)","Agent answer slots",["Independent","Live"])
    bx.set_ylim(0,91);bx.legend(frameon=False,loc="upper left",ncols=2,fontsize=8)
    return fig

def logistics(rows):
    lookup={r["model"]:r for r in rows if r["experiment"]=="team_payoff"}
    labs=["DeepSeek","GLM","MiniMax"]; ypos=np.array([2,1,0])
    assert all(int(lookup[m]["n"])==48 for m in labs)
    fig,ax=plt.subplots(figsize=(8.5,3.65))
    fig.subplots_adjust(left=.16,right=.96,top=.69,bottom=.21)
    header(fig,"Shared facts improve team payoff in the logistics task",
           "Facts minus labels on the same 48 team3 worlds per model; bars are archived marginal 95% intervals.")
    for y,m in zip(ypos,labs):
        r=lookup[m];v,lo,hi=(float(r[k]) for k in ("estimate","lower95","upper95"))
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt="o",capsize=4,color=TEAL,markersize=6,lw=2)
        ax.text(v,y+.18,f"+{v:.2f}",ha="center",fontsize=10,fontweight="bold")
    ax.axvline(0,color="#606f82",lw=1)
    ax.set(yticks=ypos,yticklabels=labs,xlabel="Difference in team payoff (net points)",xlim=(-.3,5.5),ylim=(-.45,2.54))
    ax.grid(axis="x",alpha=.2)
    ax.set_axisbelow(True)
    return fig

def render(which, historical_read, panels, contrast_rows):
    if which=="historical": return historical(historical_read)
    if which=="unanimity": return gates(panels)
    if which=="logistics": return logistics(contrast_rows)
    raise ValueError(which)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("."))
    args=ap.parse_args()
    root=args.root
    supp=root/"supplementary-experiments"
    with zipfile.ZipFile(root/"aamas-1714-analysis-data-v1.zip") as z:
        member,=[s for s in z.namelist() if s.endswith("/panels.csv") and "aamas2027_v3/" in s]
        panels=list(csv.DictReader(io.StringIO(z.read(member).decode("utf-8-sig"))))
    r=lambda stem:read_csv(supp/"historical"/(stem+".csv"))
    primary=read_csv(supp/"rebuttal-20261121"/"primary.csv")
    out=root/"figures";out.mkdir(exist_ok=True)
    for which in ("historical","unanimity","logistics"):
        fig=render(which,r,panels,primary)
        fig.savefig(out/(which+".svg"),metadata={"Date":None})
        plt.close(fig)

if __name__=="__main__":
    main()
