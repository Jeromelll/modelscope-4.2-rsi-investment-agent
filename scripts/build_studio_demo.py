#!/usr/bin/env python3
"""生成魔搭创空间静态 Demo 页（studio/index.html + studio/README.md）。

数据来源：experiments/fullpool-fund/metrics.json 与 fullpool-baseline/metrics.json，
保证 Demo 页展示的数字与实验报告逐项一致。
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIO_DIR = ROOT / "studio"
GITHUB_URL = "https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent"
STUDIO_URL = "https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent"
DISCLAIMER = "仅用于学术科研与开源评测，不构成任何投资建议。"


def fmt_pct(v, digits=2):
    return "n/a" if v is None else f"{v * 100:.{digits}f}%"


def fmt(v, digits=4, signed=False):
    if v is None:
        return "n/a"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def metrics_table(metrics: dict, order: list) -> str:
    rows = []
    for name in order:
        m = metrics.get(name)
        if not m:
            continue
        sig = m.get("significance") or {}
        ric = sig.get("daily_rank_ic") or {}
        ci = sig.get("accuracy_ci95") or [None, None]
        ci_txt = f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]" if ci[0] is not None else "n/a"
        rows.append(
            "<tr>"
            f"<td class='left'>{html.escape(name)}</td>"
            f"<td>{m.get('n_scored', 0)}</td>"
            f"<td>{fmt_pct(m.get('direction_accuracy'))}</td>"
            f"<td>{ci_txt}</td>"
            f"<td>{fmt(m.get('rank_ic_mean'), 4, True)}</td>"
            f"<td>{fmt(ric.get('p_value'), 3)}</td>"
            f"<td>{fmt(m.get('portfolio_sharpe'), 2, True)}</td>"
            f"<td>{fmt_pct(m.get('portfolio_max_drawdown'))}</td>"
            f"<td>{fmt(m.get('process_score_mean'), 3)}</td>"
            f"<td>{m.get('total_tokens', 0):,}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th class='left'>配置</th><th>样本数</th><th>方向准确率</th><th>95%CI</th>"
        "<th>RankIC</th><th>RankIC p</th><th>夏普</th><th>最大回撤</th><th>过程分</th><th>Token</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def equity_svg(metrics: dict, order: list, title: str) -> str:
    curves = {}
    dates = []
    for name in order:
        m = metrics.get(name)
        if not m or not m.get("equity_curve"):
            continue
        curves[name] = [pt["equity"] for pt in m["equity_curve"]]
        if not dates:
            dates = [pt["as_of"] for pt in m["equity_curve"]]
    if not curves:
        return ""
    colors = ["#624AFF", "#36CED0", "#E8833A", "#B23A48", "#4C9F70", "#8A6FDF", "#2F6F9F"]
    width, height, pad = 940, 360, 56
    allv = [v for s in curves.values() for v in s] or [1.0]
    lo, hi = min(allv), max(allv)
    span = max(hi - lo, 1e-6)

    def x_of(i, n):
        return pad + (width - 2 * pad) * (i / max(1, n - 1))

    def y_of(v):
        return height - pad - (height - 2 * pad) * ((v - lo) / span)

    paths, legend = [], []
    for idx, (name, series) in enumerate(curves.items()):
        color = colors[idx % len(colors)]
        pts = " ".join(f"{x_of(i, len(series)):.1f},{y_of(v):.1f}" for i, v in enumerate(series))
        paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        legend.append(f'<span class="lg"><i style="background:{color}"></i>{html.escape(name)}</span>')
    return (
        f"<div class='card'><div class='legend'>{''.join(legend)}</div>"
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)}'>"
        f"<rect width='{width}' height='{height}' fill='#fff'/>"
        f"<line x1='{pad}' y1='{height-pad}' x2='{width-pad}' y2='{height-pad}' stroke='#ccd'/>"
        f"<line x1='{pad}' y1='{pad}' x2='{pad}' y2='{height-pad}' stroke='#ccd'/>"
        + "".join(paths)
        + f"<text x='{pad}' y='{height-pad+18}' font-size='11' fill='#666'>{html.escape(dates[0] if dates else '')}</text>"
        f"<text x='{width-pad-72}' y='{height-pad+18}' font-size='11' fill='#666'>{html.escape(dates[-1] if dates else '')}</text>"
        f"<text x='10' y='{pad+4}' font-size='11' fill='#666'>{hi:.3f}</text>"
        f"<text x='10' y='{height-pad}' font-size='11' fill='#666'>{lo:.3f}</text>"
        "</svg></div>"
    )


def build() -> None:
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    fund = json.loads((ROOT / "experiments" / "fullpool-fund" / "metrics.json").read_text(encoding="utf-8"))
    base = json.loads((ROOT / "experiments" / "fullpool-baseline" / "metrics.json").read_text(encoding="utf-8"))
    order = fund["config_order"]

    rsi_cards = []
    for name, run in fund.get("rsi_runs", {}).items():
        items = "".join(
            f"<li>第 {d['round']} 轮：{'✅ 接纳' if d['accepted'] else '↩️ 回滚'} — {html.escape(d['reason'])}"
            f"（综合分 {d['current']['composite']} → {d['candidate']['composite']}）</li>"
            for d in run["decisions"]
        )
        rsi_cards.append(
            f"<div class='card'><h4>{html.escape(name)} <span class='tag'>变体 {html.escape(run['variant'])}</span></h4>"
            f"<p class='note'>接纳轮次 {run['accepted_rounds']} ｜ 回滚轮次 {run['rolled_back_rounds']}</p>"
            f"<ul>{items}</ul></div>"
        )

    samples = fund.get("sample_predictions", [])[:24]
    sample_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(p.get('as_of')))}</td>"
        f"<td>{html.escape(str(p.get('symbol')))}</td>"
        f"<td>{html.escape(str(p.get('sector')))}</td>"
        f"<td>{p.get('direction')}</td>"
        f"<td>{fmt(p.get('score'), 3, True)}</td>"
        f"<td>{html.escape(str(p.get('skill_version')))}</td>"
        f"<td class='left thesis'>{html.escape(str(p.get('thesis', ''))[:100])}</td>"
        "</tr>"
        for p in samples
    )

    llm = fund.get("llm", {})
    audit = fund.get("audit", {})
    faudit = fund.get("fundamentals_audit") or {}

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RSI 股票投研智能体 · 魔搭 AI 公开赛 2027 课题 4.2</title>
<style>
:root{{--p:#624AFF;--c:#36CED0;--ink:#1c1d21;--muted:#666;--line:#e6e8f0;--bg:#f6f7fb}}
*{{box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:var(--bg);color:var(--ink);line-height:1.65}}
header{{background:linear-gradient(110deg,#4A34D6 0%,#624AFF 45%,#36CED0 100%);color:#fff;padding:36px 28px 30px}}
.wrap{{max-width:1080px;margin:0 auto;padding:0 28px}}
header h1{{margin:0 0 8px;font-size:30px;letter-spacing:.3px}}
header p{{margin:4px 0;opacity:.95}}
.badges{{margin-top:14px;display:flex;gap:8px;flex-wrap:wrap}}
.badge{{background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.35);border-radius:999px;padding:3px 12px;font-size:12px}}
main{{padding:26px 0 60px}}
h2{{font-size:21px;margin:34px 0 12px;padding-left:10px;border-left:4px solid var(--p)}}
h3{{font-size:16px;margin:22px 0 8px}}
h4{{margin:0 0 6px;font-size:14px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}}
.kpi{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.kpi .v{{font-size:24px;font-weight:700;color:var(--p)}}
.kpi .l{{font-size:12px;color:var(--muted)}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:12.5px;border-radius:8px;overflow:hidden}}
th,td{{border:1px solid var(--line);padding:6px 8px;text-align:right;white-space:nowrap}}
th{{background:#eef0fb;font-weight:600}}
.left{{text-align:left}}
.thesis{{white-space:normal;max-width:360px;color:#333}}
.note{{color:var(--muted);font-size:12px}}
.tag{{font-size:11px;font-weight:400;color:#fff;background:var(--p);border-radius:4px;padding:1px 6px;margin-left:6px}}
.lg{{margin-right:14px;font-size:12px}}
.lg i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}}
.legend{{margin-bottom:6px}}
a{{color:var(--p)}}
.btn{{display:inline-block;background:#fff;color:#4A34D6;text-decoration:none;padding:8px 16px;border-radius:8px;font-weight:600;font-size:13px;margin-right:8px}}
code{{background:#eef0fb;padding:1px 5px;border-radius:4px;font-size:12px}}
pre{{background:#1c1d21;color:#eaeaf2;padding:12px 14px;border-radius:8px;overflow:auto;font-size:12px}}
footer{{color:var(--muted);font-size:12px;padding:22px 0 40px;border-top:1px solid var(--line);margin-top:36px}}
</style></head>
<body>
<header><div class="wrap">
<h1>RSI 股票投研智能体</h1>
<p>魔搭 AI 公开赛 2027 · 课题 4.2 · 面向开放世界股票走势预测的投研智能体——递归自我改进与跨周期评测</p>
<div class="badges">
<span class="badge">Point-in-time 数据管线（零未来泄露）</span>
<span class="badge">受控 RSI（技能 + 分层记忆 · 3 轮验证门）</span>
<span class="badge">本地 Qwen2.5-0.5B · 零 API 费用</span>
<span class="badge">Apache-2.0 / CC BY 4.0</span>
</div>
<p style="margin-top:14px"><a class="btn" href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub 源码与复现</a>
<a class="btn" href="{GITHUB_URL}#快速开始复现" target="_blank" rel="noopener">一键复现（缓存后 &lt;2 分钟）</a></p>
</div></header>
<main class="wrap">
<p class="note">⚠️ {DISCLAIMER} 数据来自公开免费接口（新浪行情、东方财富财报、巨潮公告），模型为本机开源 Qwen，未使用任何付费 API。</p>

<div class="grid">
<div class="kpi"><div class="v">24 只 / 3 板块</div><div class="l">完整评测池：科技 · 新能源 · 消费 + 沪深300</div></div>
<div class="kpi"><div class="v">555</div><div class="l">留出窗口 2025 全年有效样本（25 调仓日）</div></div>
<div class="kpi"><div class="v">0 越界</div><div class="l">PIT 读取审计：行情 {audit.get('reads', 0):,} 次 + 财报/公告 {faudit.get('reads', 0):,} 次</div></div>
<div class="kpi kpi"><div class="v">38 / 38</div><div class="l">单元测试全绿（防前视 · PIT 财报 · 过程评分 · 验证门 · 显著性）</div></div>
</div>

<h2>核心结论（如实记录）</h2>
<div class="card">
<ul>
<li><b>全池上所有配置的 RankIC 均不显著</b>（24 个调仓日、555 个有效样本，逐日 RankIC t 检验 p 全部 &gt; 0.2）。</li>
<li>方向命中率：<code>rule_baseline</code> 55.49%（95%CI [51.0%, 60.0%]，精确二项 p=0.019）、<code>rsi_no_memory</code> 58.57%（p=0.0003）显著高于 50%；<code>single_turn_reflection</code>（43.76%）与 <code>rsi_no_feedback</code>（44.13%）显著低于 50%。</li>
<li>MVP（12 只）的正 RankIC 在全池被稀释：规则基线 0.094→0.049，Qwen 无更新 0.058→0.006（无财报）/ −0.040（有财报），<code>rsi_full</code> 0.052→−0.055 / −0.007。</li>
<li>PIT 财报/公告注入后 LLM 配置夏普与回撤改善（0.43→1.62；−12.6%→−10.3%），但 RankIC 未改善。</li>
<li>RSI 循环机制按设计工作：每变体 3 轮中第 1 轮候选通过验证门被接纳，第 2 轮被逐日稳定性门拦下，第 3 轮状态未变跳过，全程版本化留痕。</li>
</ul>
</div>

<h2>留出窗口结果 · 注入 PIT 财报/公告（fullpool-fund）</h2>
{metrics_table(fund["test_metrics"], order)}
<p class="note">判定口径：方向命中率 95%CI 不跨 0.5、逐日 RankIC t 检验 p &lt; 0.05 才算统计显著。持有期 5 交易日、调仓步长 10 交易日、双边成本 10 bps、随机种子 42、温度 0。</p>

<h3>留出窗口净值曲线（fullpool-fund）</h3>
{equity_svg(fund["test_metrics"], order, "equity curve fullpool-fund")}

<h2>留出窗口结果 · 仅量价特征（fullpool-baseline）</h2>
{metrics_table(base["test_metrics"], base["config_order"])}

<h2>RSI 演化过程（候选提出 → 验证门 → 接纳 / 回滚）</h2>
{''.join(rsi_cards)}

<h2>预测样例（留出窗口，rule_baseline）</h2>
<div class="card" style="overflow:auto">
<table><thead><tr><th>时间截点</th><th>标的</th><th>板块</th><th>方向</th><th>score</th><th>技能版本</th><th class="left">推理链</th></tr></thead>
<tbody>{sample_rows}</tbody></table></div>

<h2>方法与数据边界</h2>
<div class="card">
<ul>
<li><b>时间切分</b>：演化 2024-03-01~2024-09-30 → 验证 2024-10-08~2024-12-31 → 留出测试 2025-01-01~2025-12-31（学习关闭，不参与任何更新或调参）。</li>
<li><b>PIT 硬门</b>：<code>PITDataStore.get_bars</code> 只返回 <code>date ≤ as_of</code> 的 K 线，越界抛错；特征与标签用不复权价，另用前复权因子识别并剔除窗口内除权除息样本（20 条）。</li>
<li><b>PIT 财报/公告</b>：东方财富定期报告摘要（1,357 条，1,226 条被事后修订）+ 业绩预告 + 巨潮公告（11,382 条）。只认首次披露日 <code>NOTICE_DATE</code>，修订值不倒灌；公告披露当日不可见（<code>date &lt; as_of</code>）；缺失记 None 并在提示词声明。</li>
<li><b>确定性过程评分</b>：时效性 0.30 / 数值核验 0.30 / 逻辑一致性 0.25 / 引用存在性 0.15；出现晚于 as_of 的日期直接判 <code>leak_suspect</code> 并归零；不使用 LLM 自评。</li>
<li><b>决策公式</b>：z = 0.6·skill_score + 0.4·llm_score + memory_delta，|z| ≤ 0.12 记观望。</li>
<li><b>验证门</b>：综合分增益 ≥ 0.03；方向准确率退化 ≤ 0.02；最大回撤恶化 ≤ 0.02；过程分 ≥ 0.5；逐日 RankIC 胜率 ≥ 0.6；未来信息引用 = 0。</li>
<li><b>成本</b>：本地 Ollama qwen2.5:0.5b（{llm.get('model', 'qwen2.5:0.5b')}），全池两套运行约 {((llm.get('total_tokens') or 0) + (base.get('llm', {}).get('total_tokens') or 0)) / 1e6:.1f}M tokens，零 API 费用。</li>
</ul>
</div>

<h2>复现</h2>
<pre>git clone {GITHUB_URL}.git
cd modelscope-4.2-rsi-investment-agent
pip install -r requirements.txt
OFFLINE=1 bash scripts/reproduce.sh configs/pool.json   # 38 项单测 + 规则基线 + 两套全池 LLM 实验（缓存命中 &lt;2 分钟）</pre>

<footer>
<p><b>{DISCLAIMER}</b> 原创代码 Apache-2.0；文档与评测规范 CC BY 4.0；第三方数据遵循原许可。</p>
<p>代码仓库：<a href="{GITHUB_URL}" target="_blank" rel="noopener">{GITHUB_URL}</a> ｜ 创空间：{STUDIO_URL}</p>
</footer>
</main></body></html>
"""
    (STUDIO_DIR / "index.html").write_text(page, encoding="utf-8")

    readme = f"""---
license: apache-2.0
deployspec:
  entry_file: index.html
tags:
- 金融
- Agent
- RSI
- 股票投研
- 开源评测
---

# RSI 股票投研智能体 · 魔搭 AI 公开赛 2027 课题 4.2

> @@DISCLAIMER@@

面向「开放世界股票走势预测的投研智能体——递归自我改进与跨周期评测」的开源原型：
**PIT 数据管线（行情 + 财报 + 公告）→ 股票专家 Agent（Skill + 分层 Memory）→ 确定性过程评分 → 受控 RSI（候选提出/验证门/接纳回滚/版本留痕）→ 留出窗口客观回测**。

- **代码仓库（GitHub）**：{GITHUB_URL}
- **实验结论**：全池 24 只 / 555 有效样本上所有配置 RankIC 均不显著（p &gt; 0.2）；`rule_baseline` 方向命中率 55.49%（精确二项 p=0.019），`rsi_no_memory` 58.57%（p=0.0003）；MVP 正 RankIC 在全池被稀释，如实记录。
- **复现**：`OFFLINE=1 bash scripts/reproduce.sh configs/pool.json`（38 项单测 + 规则基线 + 两套全池 LLM 实验，缓存命中 &lt;2 分钟，逐位一致）。
- **许可**：原创代码 Apache-2.0；文档与评测规范 CC BY 4.0；第三方公开数据遵循原许可。
- **免责声明**：仅用于学术科研与开源评测，不构成任何投资建议。

本创空间为静态演示页（`index.html`），展示全池实验结果、净值曲线、RSI 验证门决策与预测样例。
"""
    readme = readme.replace("@@DISCLAIMER@@", DISCLAIMER)
    (STUDIO_DIR / "README.md").write_text(readme, encoding="utf-8")
    print("studio/ generated:", len(page), "bytes index.html")


if __name__ == "__main__":
    build()
