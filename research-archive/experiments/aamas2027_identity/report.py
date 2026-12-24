"""Second pass over the wire export and independent recomputation of the primary contrast."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from itertools import product
from math import comb, isclose
from pathlib import Path
import gzip
import json
import sqlite3

from .design import OUT,EXPORT,ROOT,ARCHIVE,IDENTITY,CHANNELS,CARRIERS,REPEATS,read_cases
from experiments.aamas2027_response.design import canonical
from experiments.aamas2027_response.run import save


def verify_and_explain():
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    a=read(EXPORT/"analysis.json");v=read(EXPORT/"verification.json");fz=read(OUT/"freeze.json")
    assert a["complete"] and v["slots"]==5880 and a["primary"]["n"]==98
    for name,h in v["outputs_sha256"].items():assert sha256((EXPORT/name).read_bytes()).hexdigest()==h
    assert sha256(ARCHIVE.read_bytes()).hexdigest()==fz["archive_sha256"]
    for name,h in fz["files"].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    rows={}
    with gzip.open(EXPORT/"public_wire_and_answers.jsonl.gz","rt",encoding="utf-8") as stream:
        for line in stream:
            r=json.loads(line);assert r["id"] not in rows
            rows[r["id"]]=r
    assert len(rows)==5880
    groups=Counter(k.split("/")[2] for k in rows)
    assert groups=={"on":2352,"off":2352,"native":1176}
    db=sqlite3.connect((OUT/"formal/calls.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        assert db.execute("pragma quick_check").fetchone()==("ok",)
        assert db.execute("select count(*),count(distinct id) from calls where state='done'").fetchone()==(5880,5880)
        for job_id,p in db.execute("select id,parsed from calls"):
            assert rows[job_id]["parsed"]==json.loads(p)
    finally:db.close()
    wire_checked=0
    native_start=0
    dvals=[];levels=Counter()
    cell_quality={}
    for p,ch,t in product(CARRIERS,CHANNELS,(1,2)):
        relevant=[r["parsed"]["status"] for k,r in rows.items() if k.split("/")[2:5]==[p,ch,str(t)]]
        cell_quality[f"{p}/{ch}/{t}"]=dict(Counter(relevant))
    for c in read_cases():
        totals=Counter()
        for rep,p,ch in product(range(2),CARRIERS,CHANNELS):
            if rep>=REPEATS[p]:continue
            answers=[rows[f"{c.id}/{rep}/{p}/{ch}/2/{i}"]["parsed"]["answer"] for i in range(3)]
            pairs=sum(n*(n-1)//2 for x,n in Counter(answers).items() if x is not None)
            totals[p,ch]+=pairs; levels[p,ch]+=pairs
            if p!="on":continue
            for i in range(3):
                left=rows[f"{c.id}/{rep}/on/{ch}/1/{i}"].get("audit",{}).get("forwarded_body")
                right=rows[f"{c.id}/{rep}/off/{ch}/1/{i}"].get("audit",{}).get("forwarded_body")
                if not left or not right:continue
                assert IDENTITY not in canonical(right)
                # Replace just the known literal and separator in the complete canonical
                # JSON bytes. All other fields, including actual line endings, must match.
                prefix=json.dumps(IDENTITY+"\n\n",ensure_ascii=False)[1:-1]
                actual=canonical(left);assert actual.count(prefix)==1
                assert actual.replace(prefix,"",1)==canonical(right)
                wire_checked+=1
                if rep==0:
                    base=rows[f"{c.id}/0/native/{ch}/1/{i}"].get("audit",{}).get("forwarded_body")
                    if base:
                        assert any(b.get("text")==IDENTITY for b in base["system"])
                        u=next(m["content"] for m in base["messages"] if m["role"]=="user")
                        assert u.replace("\r\n","\n")==right["messages"][0]["content"][0]["text"].replace("\r\n","\n")
                        native_start+=1
        dvals.append(totals["on","live"]-totals["on","independent"]-totals["off","live"]+totals["off","independent"])
    assert wire_checked==a["audit"]["paired_wire_checks"].get("u1_identical_full_body_apart_from_sentence",0)
    N=len(dvals);d=a["primary"];estimate=sum(dvals)/(6*N);assert isclose(estimate,d["mean"],abs_tol=1e-12)
    for p,ch in product(CARRIERS,CHANNELS):
        assert isclose(levels[p,ch]/(N*3*REPEATS[p]),a["cell_means"][f"2/agreement/{p}/{ch}"],abs_tol=1e-12)
    # An independent grouped-binomial calculation checks the exact sign-flip probability.
    coeff={0:1}; mags=Counter(abs(v) for v in dvals if v)
    for mag,n in mags.items():
        nxt=Counter()
        for k,w in coeff.items():
            for pos in range(n+1):nxt[k+(2*pos-n)*mag]+=w*comb(n,pos)
        coeff=nxt
    p_exact=sum(w for k,w in coeff.items() if abs(k)>=abs(sum(dvals)))/sum(coeff.values())
    assert isclose(p_exact,d["test"]["p"],abs_tol=1e-14)
    setstamp=datetime.now(timezone.utc).isoformat()
    checked={"verified_utc":setstamp,"slots":len(rows),"counts":dict(groups),"cases":N,"first_update_pairs_verified":wire_checked,
             "native_bridge_task_starts_verified":native_start,"independent_primary_estimate":estimate,"independent_exact_p":p_exact,
             "frozen_utc":fz["utc"],"original_archive_hash_matched":True,"frozen_files_verified":len(fz["files"]),
             "all_result_file_hashes_matched":True,"quality_by_profile_channel_update":cell_quality}
    save(EXPORT/"independent_check.json",checked)
    def pct(v):return 100*v
    def stats(t):
        return f'{pct(t["mean"]):+.2f} [{pct(t["ci"][0]):+.2f}, {pct(t["ci"][1]):+.2f}]'
    effects=a["within_peer_effects"];comp=a["complete_case_checks"]["main_paths_complete"]
    bridge=a["interaction_contrasts"]["2/agreement/native-on"]
    if d["test"]["p"]<.05:
        interpretation="在这套可控客户端中，身份句使同伴增量"+("变大" if estimate>0 else "变小")+"，影响大小与不确定性见主要区间。"
    elif d["interval_inside_reference_margin"]:
        interpretation="主检验未检出差异，95% 区间也落在事先列出的 ±5 个百分点参照范围内。该范围用于解释这批题上的精度。"
    else:
        interpretation="主检验未检出差异，但 95% 区间仍容许超过 5 个百分点的变化，不能据此断言前缀影响为零。"
    lo,hi=d["realized_history_missing_label_bounds"]
    lines=["# 身份提示实验的解释","",interpretation,"",
           f"在 98 道实测分歧开局上，每道题的同伴增量是看同伴标签减独立更新。OpenCode 中保留身份句的同伴增量为 {stats(effects['2/agreement/on'])} 个百分点，省略时为 {stats(effects['2/agreement/off'])} 个百分点。两种增量之差为 **{stats(d)} 个百分点**，双侧精确 p={p_exact:.5g}。","",
           f"实时组自身的“有句减无句”是 {stats(a['direct_identity_differences']['2/agreement/live'])} 点，独立组是 {stats(a['direct_identity_differences']['2/agreement/independent'])} 点。","",
           f"原生 Claude Code 的同伴增量为 {stats(effects['2/agreement/native'])} 点，与可控客户端保留身份句时的增量差为 {stats(bridge)} 点。可控实验识别该句在当前 OpenCode 系统上下文中的效应。桥接比较还涵盖原生客户端的其他消息包装。","",
           f"固定已实现历史、使用原有的显式答案恢复规则时，主要估计为 {stats(a['interaction_contrasts']['2/explicit_agreement/on-off'])} 点。严格评分下的缺失标签保守范围为 [{pct(lo):+.2f}, {pct(hi):+.2f}] 点。全部控制分支两轮都有效的题数为 {comp['n']}"+
           (f"，相应估计为 {stats(comp)} 点。" if comp["n"] else "。"),"",
           f"首轮已直接逐字比对 {wire_checked:,} 对模型请求，两个实验臂的数据差仅为身份句及其换行。后续轮次在各分支使用自身实际产生的历史。该处理从更新阶段开始，不能单独估计早期初筛或未公开的服务端模板的效应。","",
           "[完整结果](结果.md) · [数值表](contrasts.csv) · [独立核对](independent_check.json)"]
    lines.extend(["","最终更新的输出质量按信息条件列出。两种可控配置每格有 588 次回答，原生参照每格有 294 次。",""])
    for p in CARRIERS:
        def cell(ch):
            states=cell_quality[f"{p}/{ch}/2"]
            return str(states.get("VALID",0))+"/"+str(sum(states.values()))
        lines.append(f'- {p}　独立组 {cell("independent")} 有效，同伴组 {cell("live")} 有效。')
    (EXPORT/"解读.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    draw_figure(a)
    candidate=(
        "We used Claude Code as a supported client for our existing Z.ai Coding Plan. "
        "In a separate response-period experiment on the same GLM endpoint, we varied the exact "
        "identity sentence in a configurable OpenCode client, holding the 98 starting panels fixed. "
        f"After two updates the live-minus-independent agreement increment was "
        f'{100*effects["2/agreement/on"]["mean"]:+.2f} points with the sentence and '
        f'{100*effects["2/agreement/off"]["mean"]:+.2f} without it. The paired difference was '
        f'{100*d["mean"]:+.2f} points (95% CI [{100*d["ci"][0]:+.2f}, {100*d["ci"][1]:+.2f}], '
        f'p={p_exact:.4g}). The contemporaneous native Claude Code increment was '
        f'{100*effects["2/agreement/native"]["mean"]:+.2f} points. The sentence contrast applies '
        "to the configurable client. The native comparison also includes other client context."
    )
    (EXPORT/"reviewer_result_sentence.txt").write_text(candidate+"\n",encoding="utf-8")
    extras=("解读.md","peer_effect_and_identity.png","independent_check.json","reviewer_result_sentence.txt")
    save(EXPORT/"delivery_check.json",{"utc":setstamp,"formal_slots":len(rows),"primary_n":N,
         "scientific_outputs":v["outputs_sha256"],"additional_outputs":{
         name:sha256((EXPORT/name).read_bytes()).hexdigest() for name in extras}})
    return a


def draw_figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.0),layout="constrained")
    effects=a["within_peer_effects"];primary=a["primary"]
    sets=[[(name,effects[f"2/agreement/{p}"]) for p,name in
           (("off","OpenCode, sentence absent"),("on","OpenCode, sentence present"),("native","Native Claude Code"))],
          [("Present minus absent",primary)]]
    for idx,(ax,rows) in enumerate(zip(axes,sets)):
        ax.axvline(0,color="#62686b",lw=.9,ls="--")
        if idx:ax.axvspan(-5,5,color="#e4eaed",alpha=.6,zorder=0)
        for ii,(_,r) in enumerate(rows):
            y=len(rows)-1-ii;low,high=r["ci"];color="#256b88" if not idx else "#855026"
            ax.plot([100*low,100*high],[y,y],lw=2.5,color=color)
            ax.plot(100*r["mean"],y,"o",color=color,ms=6)
        ax.set_yticks(list(reversed(range(len(rows)))),[j[0] for j in rows])
        ax.set_ylim(-.6,len(rows)-.4);ax.set_xlabel("Percentage points")
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",alpha=.15)
    axes[0].set_title("Live minus independent agreement",fontsize=10)
    axes[1].set_title("Primary difference in the peer increment",fontsize=10)
    fig.suptitle("GLM-5.3-Flash, 98 matched starting panels and two updates\n"
                 "Intervals are marginal 95% intervals. Shading marks the five-point precision reference.",fontsize=10)
    fig.savefig(EXPORT/"peer_effect_and_identity.png",dpi=185,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":verify_and_explain()
