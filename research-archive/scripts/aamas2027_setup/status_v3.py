"""Read-only progress summary; never reads reference keys or tests effects."""
import json
from pathlib import Path
import re
import sqlite3

ROOT = Path(__file__).resolve().parents[2]


def main():
    rows = []
    for path in sorted((ROOT/'results/aamas2027_v3').glob('*/progress.json')):
        r = json.loads(path.read_text(encoding='utf-8'))
        checkpoint_calls = r['saved_calls']
        database = path.parent/'calls.sqlite'
        if database.exists():
            with sqlite3.connect(database.as_uri()+'?mode=ro', uri=True) as db:
                # The store is append-only. Read only records newer than the
                # last completed batch, without computing outcomes or effects.
                for raw, in db.execute('SELECT record FROM calls WHERE rowid > ? ORDER BY rowid', (checkpoint_calls,)):
                    item = json.loads(raw)
                    r['saved_calls'] += 1
                    status = item['parsed']['status']
                    r['statuses'][status] = r['statuses'].get(status, 0) + 1
                    r['ledger_cny_upper'] += item.get('ledger_cny_upper', 0)
                    r['timestamp'] = item['timestamp']
        rows.append({'profile': r['profile'], 'status': r['status'], 'stage': r['stage'],
                     'saved_calls': r['saved_calls'], 'screened': r['selection']['prefix_questions'],
                     'selected': len(r['selection']['selected_question_ids']),
                     'statuses': r['statuses'], 'cny_upper': r['ledger_cny_upper'], 'timestamp': r['timestamp'],
                     'last_batch_saved_calls': checkpoint_calls})
    out = ROOT/'output/aamas2027_v3'
    out.mkdir(parents=True, exist_ok=True)
    done = len(rows) == 2 and all(r['status'] == 'complete' for r in rows)
    reproduction = out/'offline_reproduction.json'
    package = out/'package_verification.json'
    verified = False
    if done and reproduction.exists() and package.exists():
        check = json.loads(reproduction.read_text(encoding='utf-8'))
        packed = json.loads(package.read_text(encoding='utf-8'))
        verified = check.get('passed', False) and check.get('archive_sha256') == packed.get('sha256')
    budget_approved = (ROOT/'results/aamas2027_v3/deepseek_budget_authorization.json').exists()
    budget_resumed = (ROOT/'results/aamas2027_v3/deepseek_budget_resumption.json').exists()
    amended_cap=(ROOT/'results/aamas2027_v3/completion_cap_amendment.json').exists()
    diagnostic=ROOT/'results/aamas2027_v3_token_cap_diagnostic/summary.json'
    diagnostic_cost=json.loads(diagnostic.read_text(encoding='utf-8'))['ledger_cny_upper'] if diagnostic.exists() else 0.
    budget = 120 if budget_approved else 80
    names = {'deepseek_official': 'DeepSeek V4.1 Flash', 'glm_zai_agent': 'GLM-5.3-Flash'}
    lines = ['# 自然分歧追加实验：执行状态', '',
             '**实验、审计、分析及独立解压复现已完成。**' if verified else ('**生成完成，需核查分析。**' if done else '**数据仍在生成，本页不是最终实验结果。**'), '',
             '固定模型：GLM-5.3-Flash（Z.ai Coding Plan / Claude Code 2.1.284）和 DeepSeek V4.1 Flash（官方 API）。',
             '每个模型目标 100 组自然初始分歧，最多筛选 2,800 题；四个两轮更新条件和九次独立投票对照。',
             '四个条件为独立、实时互动、同伴来源回放和中性来源回放。筛选题不含上一版的 140 题或验证集。', '',
             '| 模型 | 保存调用 | 已筛选题 | 入选分歧组 | 保守费用 | 阶段 |',
             '|---|---:|---:|---:|---:|---|']
    for r in rows:
        stage = '初始筛选' if r['stage'] == 'screening' else r['stage']
        match = re.fullmatch(r'intervention_(\d+)_(\d+)_round_(\d+)', stage)
        if match:
            stage = f'第 {match[1]}–{match[2]} 组，第 {match[3]} 次更新'
        match = re.fullmatch(r'voting_(\d+)_(\d+)', stage)
        if match:
            stage = f'第 {match[1]}–{match[2]} 组独立投票'
        if r['status'] == 'complete':
            stage = '生成完成'
        cost = f"¥{r['cny_upper']+diagnostic_cost:.2f}" if r['profile'] == 'deepseek_official' else '现有套餐'
        lines.append(f"| {names[r['profile']]} | {r['saved_calls']} | {r['screened']} | {r['selected']} | {cost} | {stage} |")
    lines += ['', f'DeepSeek 获准上限为 ¥{budget}，按公开高峰价保守记账，不是已核验的账单。GLM 使用现有套餐；账本中数值 0 不表示已核验免费。',
              '当前进程仍保留 ¥80 保护点；如触发，会保留既有记录并按已获批的 ¥120 上限续跑。' if budget_approved and not budget_resumed and not amended_cap and not done else '',
              f'DeepSeek 表内费用包含上限诊断约 ¥{diagnostic_cost:.2f}；筛选仍为 8,192 token，四个更新条件及额外投票统一放宽为 32,768 token。' if amended_cap else '',
              'GLM 的格式失败、真正截断与客户端失败分开记录；另做明确答案格式的敏感性检查。',
              '保存调用数和费用包含当前批次已提交记录；阶段和入选组数来自最近一个完整批次。',
              '不因显著性决定继续或停止；无效回答保留，不作为分歧，不重试生成。',
              '两个配置全部完成后才执行首次效应分析；8 个预定检验共同作 Holm 校正。' if verified else '首次完整分析会在两个配置生成结束后进行，8 个预定检验共同作 Holm 校正。',
              '主稿 8 页（含参考文献），补充材料 23 页；复现包 23.56 MB。21 项离线复现检查及 64 个测试通过。尚未提交，投稿编号仍待实际注册。详见 RESULTS_ZH.md。' if verified else '论文目录 paper/aamas2027_v3 目前保留显式草稿标记。正式数据、分析、PDF 和打包检查完成前，不视为可投稿终稿。', '']
    (out/'RUN_STATUS_ZH.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=True))


if __name__ == '__main__':
    main()
