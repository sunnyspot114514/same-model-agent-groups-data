"""Human-readable display of finished, audited records, with consistent units."""
from collections import Counter
import csv
from pathlib import Path


def outputs(folder, data, technical, questions, worlds, prim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models=("DeepSeek","GLM","MiniMax")
    find={(r["model"],r["experiment"]):r for r in prim}
    names={"public_reason":"公开理由带来的正确率变化","return_path":"反馈传回后保留原判断的变化",
           "team_payoff":"共享本地收益信息带来的团队净收益变化"}
    order=list(names)
    def pct(x):
        return f"{100*x:.1f}%"
    def interval(r,scale=1):
        return f'{scale*r["mean"]:+.2f} [{scale*r["ci"][0]:+.2f}, {scale*r["ci"][1]:+.2f}]'
    def pval(p):
        return "<.001" if p<.001 else f"{p:.3f}"

    lines=["# AAMAS 1714 补实验结果","",
           "完整样本包括每个部署的 120 道共同题、100 个反馈路径、48 个三人协作场景，以及同 24 个场景上的五人组和混合三人组。",
           "每个部署有 5,380 个计划位置。主检验的单位是整题或整个场景，九项双侧检验统一作 Holm 校正。所有区间均为边际 95% 区间。","",
           "| 部署 | 主对比 | 效应 | 区间 | 校正后 p |","|---|---|---:|---|---:|"]
    for m in models:
        for k in order:
            r=find[m,k];unit="分" if k=="team_payoff" else "百分点"
            lines.append(f'| {m} | {names[k]} | {r["estimate"]:+.2f} {unit} | '
                         f'[{r["lower95"]:+.2f}, {r["upper95"]:+.2f}] | {pval(r["p_holm9"])} |')
    passes=[r for r in prim if r["p_holm9"]<.05]
    lines.extend(["",f"在 .05 阈值下通过本轮校正的主对比为 {len(passes)}/9。"+
        ("分别为"+"、".join(r["model"]+"的"+names[r["experiment"]] for r in passes)+"。" if passes else
         "各对比的估计方向与可能的实际效应范围详见表中区间。"),"",
        "## 理由、初始分歧与一致答案","","正确率与两两一致率分别按计划的个体及个体对计算。采纳规则要求三人全部给出相同的有效选项。","",
        "| 部署 | 条件 | 正确率 | 两两一致率 | 采纳 | 对 / 错 | 缺失最终标签 |","|---|---|---:|---:|---:|---:|---:|"])
    labels={"initial":"起始","independent":"独立更新","labels":"仅同伴标签","placebo":"标签及等长中性文字","reasons":"标签及公开理由"}
    for m in models:
        for k,label in labels.items():
            r=data["cells"][m][k]
            lines.append(f'| {m} | {label} | {pct(r["accuracy"])} | {pct(r["agreement"])} | {r["unanimous"]} | '
                         f'{r["right_accepted"]} / {r["wrong_accepted"]} | {r["missing"]} |')
    lines.extend(["","每条理由只生成一次，四个条件共享各自部署的同一起点。在实际理由与等长中性文字之间，最终个人正确率的次要配对差如下。",""])
    for m in models:
        r=data["secondary"][m]["reasons-placebo/accuracy"]
        q=[q for q in questions if q["model"]==m]
        split=sum(qi["start"] in ("correct_minority","correct_majority","all_distinct_one_correct","no_correct_answer") for qi in q)
        minority=data["initial_groups"][m].get("correct_minority")
        detail="该部署没有符合严格定义的正确少数面板。"
        if minority:
            x=minority["labels"];y=minority["reasons"]
            detail=(f'正确少数 {minority["n"]} 题，原先两位错误成员后来改对的数量为仅标签 '
                    f'{x["initially_wrong_to_correct"]}/{x["initially_wrong_n"]}、公开理由 '
                    f'{y["initially_wrong_to_correct"]}/{y["initially_wrong_n"]}。')
        lines.append(f"- {m}　理由相对等长文字 {interval(r,100)} 个百分点。有效初始分歧 {split}/120。{detail}")
    lines.extend(["","## 路径干预","","两条路径对同一题使用相同的焦点成员和自身历史。替代标签是从该成员同一提示重新抽取的回答。","",
        "| 部署 | 实际与替代标签均有效且不同 | 保留原判断，实际 / 替代 | 同伴选择原标签，实际 / 替代 | 不同标签子集的保留率差（百分点） |",
        "|---|---:|---:|---:|---:|"])
    for m in models:
        fs=[q["feedback"] for q in questions if q["model"]==m and "feedback" in q]
        inf=sum(f["informative"] for f in fs)
        lev=lambda route,k:sum(f[route][k] for f in fs)/len(fs)
        ss=data["secondary"][m]["feedback_different_initial_route/retained"]
        vals=interval(ss,100) if ss["n"] else "无可估计样本"
        lines.append(f'| {m} | {inf}/100 | {pct(lev("actual","retained"))} / {pct(lev("yoked","retained"))} | '
                     f'{pct(lev("actual","peer_adoption"))} / {pct(lev("yoked","peer_adoption"))} | {vals} |')
    lines.extend(["","## 团队收益、规模与组成","","每个世界先开仓，再在低、高两种需求情形下分别投票。净收益按两种情形平均。不同世界的分数尺度来自各自的地区卡与开仓费。","",
                  "| 部署 / 配置 | 场景 | 仅个人信息净收益 | 同伴选择净收益 | 共享数值表净收益 | 数值表组的平均最优差距 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for m in (*models,"Mixed"):
        for fam in (("mixed",) if m=="Mixed" else ("team3","team5")):
            kval=lambda arm,k: data["cells"][m][arm if m=="Mixed" else fam+"/"+arm][k]
            n=sum(w["roster"]==m and w["family"]==fam for w in worlds)
            lines.append(f'| {m} / {fam} | {n} | {kval("independent","payoff"):.2f} | '
                         f'{kval("labels","payoff"):.2f} | {kval("facts","payoff"):.2f} | {kval("facts","regret"):.2f} |')
    lines.extend(["","在完全相同的 24 个世界上，五人组相对三人组的「共享数值表减仅标签」收益增量差如下。不同人数同时改变信息分工和调用次数。",""])
    for m in models:lines.append(f'- {m}　{interval(data["secondary_extensions"]["size/"+m])} 分。')
    lines.append(f'- 混合三人组相对三个同模型三人组的平均增量差　{interval(data["secondary_extensions"]["mixed_minus_mean_matched_homogeneous_gain"])} 分。')
    lines.extend(["","## 输出质量与敏感性","","原始评分保留所有计划位置。补充解析只在正常结束的回答中读取明确字段。反馈路径的原目标与配送组实际执行的仓库按原记录评分。以下依次列出三个主要效应在额外字段诊断下的估计，前两项为百分点，第三项为收益分。",""])
    means=technical["additional_explicit_field_and_mode_alias_check"]["means"]
    for m in models:
        qual=data["audit"]["quality"][m]
        lines.append(f'- {m}　'+", ".join(f"{k} {v}" for k,v in sorted(qual.items()))+
            f'。额外字段诊断依次为 {means[m]["public_reason"]*100:+.2f}、{means[m]["return_path"]*100:+.2f}、{means[m]["team_payoff"]:+.2f}。')
    lines.extend(["","逐题、逐场景记录和所有次要区间见本目录的 JSON/CSV。本次是补充研究，问答母体为历史分歧富集题集，协作母体为这组受控配送场景。",""])
    (folder/"完整结果说明.md").write_text("\n".join(lines),encoding="utf-8")

    fig,axes=plt.subplots(1,3,figsize=(11,3.05),layout="constrained")
    titles=("Accuracy with peer reasons","Retention after returned feedback","Team payoff with shared records")
    palette=("#326897","#8356a5","#3a7e64")
    for ax,k,title,color in zip(axes,order,titles,palette):
        ax.axvline(0,color="#727272",lw=.8,ls="--")
        for n,m in enumerate(models):
            v=find[m,k];y=2-n
            ax.plot([v["lower95"],v["upper95"]],[y,y],c=color,lw=2,solid_capstyle="round")
            ax.plot(v["estimate"],y,"o",c=color,mfc=color if v["p_holm9"]<.05 else "white",mew=1.6)
        ax.set_yticks([2,1,0],models);ax.set_ylim(-.6,2.6)
        ax.set_title(title,fontsize=10);ax.set_xlabel("Net points" if k=="team_payoff" else "Percentage points")
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0);ax.grid(axis="x",alpha=.13)
    fig.suptitle("Paired effects with marginal 95% intervals   •   Filled markers pass Holm correction across nine tests",fontsize=10)
    fig.savefig(folder/"primary_effects.png",dpi=200,bbox_inches="tight");plt.close(fig)
