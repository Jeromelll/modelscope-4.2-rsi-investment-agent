"""实验报告与交互演示产物生成（纯标准库，无外部前端依赖）。"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Dict, List, Optional

DISCLAIMER = "仅用于学术科研与开源评测，不构成任何投资建议。"


def _fmt(val: Optional[float], pct: bool = False, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    if pct:
        return f"{val * 100:.2f}%"
    return f"{val:.{digits}f}"


def metrics_table(metrics: Dict[str, dict], order: List[str]) -> str:
    headers = [
        "配置",
        "样本数",
        "方向准确率",
        "IC",
        "RankIC",
        "年化收益",
        "夏普",
        "最大回撤",
        "过程分",
        "Token",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for name in order:
        m = metrics.get(name)
        if not m:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(m.get("n_scored", 0)),
                    _fmt(m.get("direction_accuracy"), pct=True, digits=2),
                    _fmt(m.get("ic_mean")),
                    _fmt(m.get("rank_ic_mean")),
                    _fmt(m.get("portfolio_annual_return"), pct=True, digits=2),
                    _fmt(m.get("portfolio_sharpe"), digits=2),
                    _fmt(m.get("portfolio_max_drawdown"), pct=True, digits=2),
                    _fmt(m.get("process_score_mean")),
                    str(m.get("total_tokens", 0)),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def regime_table(metrics: Dict[str, dict], order: List[str]) -> str:
    lines = ["| 配置 | 市场状态 | 样本数 | 方向准确率 | IC | RankIC |", "|---|---|---|---|---|---|"]
    for name in order:
        m = metrics.get(name)
        if not m:
            continue
        for regime, stats in sorted(m.get("by_regime", {}).items()):
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        regime,
                        str(stats.get("n", 0)),
                        _fmt(stats.get("direction_accuracy"), pct=True, digits=2),
                        _fmt(stats.get("ic_mean")),
                        _fmt(stats.get("rank_ic_mean")),
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def build_markdown_report(result: dict) -> str:
    cfg = result["config"]
    parts = [
        "# 实验报告 · 课题 4.2 RSI 股票投研智能体（留出窗口最终评估）",
        "",
        f"> {DISCLAIMER}",
        "",
        "## 1. 实验设置",
        "",
        f"- 运行 ID：`{result['run_id']}`；生成时间：{result['generated_at']}",
        f"- 股票池：{cfg['pool_summary']['n_sectors']} 个板块 / {cfg['pool_summary']['n_stocks']} 只标的；基准 {cfg['pool_summary']['benchmark']}",
        f"- 窗口：演化 {cfg['windows']['evolution_start']}~{cfg['windows']['evolution_end']}；验证 {cfg['windows']['validation_start']}~{cfg['windows']['validation_end']}；留出测试 {cfg['windows']['test_start']}~{cfg['windows']['test_end']}",
        f"- 持有期 {cfg['windows']['horizon_days']} 个交易日，调仓步长 {cfg['windows']['rebalance_step']} 个交易日；双边成本 {cfg['budget']['transaction_cost_bps']} bps；随机种子 {cfg['budget']['seed']}",
    ]
    llm_info = result.get("llm", {})
    llm_model = llm_info.get("model")
    parts.append(
        f"- 模型：{llm_model}（{llm_info.get('backend')}，免费开源模型，零 API 费用）；温度 {cfg['budget']['temperature']}；单次最大输出 {cfg['budget']['max_completion_tokens']} tokens；"
        f"缓存命中 {llm_info.get('cache_hits', 0)}/{llm_info.get('calls', 0)} 次（命中不计时延）"
        if llm_model
        else "- 模型：本次运行为 rule 模式，未调用任何 LLM（零 Token、秒级复算）"
    )
    parts += [
        f"- 决策公式：z = w_skill·skill_score + w_llm·llm_score + memory_delta（w_skill={result['agent']['w_skill']}, w_llm={result['agent']['w_llm']}），|z| ≤ flat_threshold 记观望",
        f"- 验证门：{json.dumps(cfg.get('gate', {}), ensure_ascii=False)}",
        "",
        "## 2. 留出测试窗口总体结果",
        "",
        metrics_table(result["test_metrics"], result["config_order"]),
        "",
        "### 过程分拆解（确定性核验，非 LLM 自评）",
        "",
    ]
    pb_lines = ["| 配置 | 时效性 | 数值核验 | 逻辑一致性 | 引用存在性 |", "|---|---|---|---|---|"]
    for name in result["config_order"]:
        m = result["test_metrics"].get(name)
        if not m:
            continue
        pb = m.get("process_breakdown", {}) or {}
        pb_lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _fmt(pb.get("timeliness")),
                    _fmt(pb.get("numeric_accuracy")),
                    _fmt(pb.get("logic_consistency")),
                    _fmt(pb.get("citation_exists")),
                ]
            )
            + " |"
        )
    parts.append("\n".join(pb_lines))
    parts += [
        "",
        "## 3. 统计显著性（样本量决定能不能说「显著」）",
        "",
    ]
    sig_lines = [
        "| 配置 | 方向命中率 | 命中率 95%CI | 命中率标准误 | 逐日 RankIC 均值 | RankIC t 值 | RankIC p 值 | 有效调仓日 | 方向样本数 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in result["config_order"]:
        m = result["test_metrics"].get(name)
        if not m:
            continue
        sig = m.get("significance", {}) or {}
        ric = sig.get("daily_rank_ic", {}) or {}
        ci = sig.get("accuracy_ci95") or [None, None]
        ci_txt = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci[0] is not None else "n/a"
        se = sig.get("accuracy_std_error")
        sig_lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _fmt(m.get("direction_accuracy"), pct=True, digits=2),
                    ci_txt,
                    _fmt(se),
                    _fmt(ric.get("mean")),
                    _fmt(ric.get("t"), digits=3),
                    _fmt(ric.get("p_value")),
                    str(sig.get("n_dates", 0)),
                    str(sig.get("n_directional_samples", 0)),
                ]
            )
            + " |"
        )
    parts.append("\n".join(sig_lines))
    parts += [
        "",
        "判定口径：方向命中率需其 95% 置信区间不跨 0.5、逐日 RankIC 的 t 检验 p < 0.05 才算统计显著；"
        "样本不足（调仓日或方向样本过少）时一律按「不显著」记录。",
        "",
        "## 4. 风格切换工况（按市场状态切片）",
        "",
        regime_table(result["test_metrics"], result["config_order"]),
        "",
        "## 5. RSI 演化过程（候选提出 → 验证门 → 接纳/回滚）",
        "",
    ]
    for name, run in result.get("rsi_runs", {}).items():
        parts.append(f"### {name}（变体 {run['variant']}）")
        parts.append("")
        parts.append(f"- 接纳轮次：{run['accepted_rounds']}；回滚轮次：{run['rolled_back_rounds']}")
        for decision in run["decisions"]:
            parts.append(
                f"- 第 {decision['round']} 轮：{'✅ 接纳' if decision['accepted'] else '↩️ 回滚'} —— {decision['reason']}；"
                f"综合分 {decision['current']['composite']} → {decision['candidate']['composite']}"
                f"（Δ{dicision_delta(decision)}）"
            )
        parts.append("")
    parts += [
        "## 6. 数据边界与防前视核验",
        "",
        f"- PIT 读取审计：{json.dumps(result['audit'], ensure_ascii=False)}",
        f"- PIT 财报/公告审计：{json.dumps(result.get('fundamentals_audit'), ensure_ascii=False)}",
        f"- 本次运行是否注入 PIT 财报与公告特征：{'是' if result.get('with_fundamentals') else '否'}",
        f"- 过程评分中未来信息引用（leak_suspect）条数：{result['leak_summary']}",
        f"- 除权除息剔除样本：{result['corp_action_summary']}",
        "",
        "## 7. 成本与时延",
        "",
        f"- LLM 调用统计：{json.dumps(result['llm'], ensure_ascii=False)}",
        "",
        "## 8. 已知局限",
        "",
        f"- 本次运行覆盖 A 股 {cfg['pool_summary']['n_sectors']} 个板块、{cfg['pool_summary']['n_stocks']} 只标的（完整 24 只池配置见 configs/pool.json），"
        + ("日频量价 + 技术/相对强弱 + PIT 财报/公告事件特征。" if result.get("with_fundamentals") else "日频量价 + 技术/相对强弱特征（未注入财报/公告）。")
        + " 未接入全文新闻舆情与付费研报；北向资金/龙虎榜等资金面留待下一阶段。",
        "- 特征与标签均用不复权价，除权除息窗口已剔除，但未做停牌/涨跌停可成交性建模。",
        "- 本地小参数 Qwen 模型的定性推理质量有限，过程分主要用于暴露数值幻觉与逻辑不一致，而非评价语言质量。",
        "",
        f"> {DISCLAIMER}",
        "",
    ]
    return "\n".join(parts)


def dicision_delta(decision: dict) -> str:
    d = decision.get("deltas", {})
    return f"{d.get('composite', 0):+.4f}"


def build_demo_html(result: dict) -> str:
    """生成单文件离线 demo（内联 SVG 净值曲线 + 指标表）。"""
    curves = {}
    for name in result["config_order"]:
        m = result["test_metrics"].get(name)
        if not m:
            continue
        curves[name] = [pt["equity"] for pt in m.get("equity_curve", [])]
    dates = []
    for name in result["config_order"]:
        m = result["test_metrics"].get(name)
        if m and m.get("equity_curve"):
            dates = [pt["as_of"] for pt in m["equity_curve"]]
            break

    colors = ["#624AFF", "#36CED0", "#E8833A", "#B23A48", "#4C9F70", "#8A6FDF", "#2F6F9F", "#C0563F"]
    width, height = 900, 380
    pad = 50
    all_vals = [v for series in curves.values() for v in series] or [1.0]
    lo, hi = min(all_vals), max(all_vals)
    span = max(hi - lo, 1e-6)

    def x_of(i: int, n: int) -> float:
        return pad + (width - 2 * pad) * (i / max(1, n - 1))

    def y_of(v: float) -> float:
        return height - pad - (height - 2 * pad) * ((v - lo) / span)

    paths = []
    legend = []
    for idx, (name, series) in enumerate(curves.items()):
        if not series:
            continue
        color = colors[idx % len(colors)]
        pts = " ".join(f"{x_of(i, len(series)):.1f},{y_of(v):.1f}" for i, v in enumerate(series))
        paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}" />')
        legend.append(
            f'<span class="legend-item"><i style="background:{color}"></i>{html.escape(name)}</span>'
        )

    rows = []
    for name in result["config_order"]:
        m = result["test_metrics"].get(name)
        if not m:
            continue
        rows.append(
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{m.get('n_scored', 0)}</td>"
            f"<td>{_fmt(m.get('direction_accuracy'), pct=True, digits=2)}</td>"
            f"<td>{_fmt(m.get('ic_mean'))}</td>"
            f"<td>{_fmt(m.get('rank_ic_mean'))}</td>"
            f"<td>{_fmt(m.get('portfolio_annual_return'), pct=True, digits=2)}</td>"
            f"<td>{_fmt(m.get('portfolio_sharpe'), digits=2)}</td>"
            f"<td>{_fmt(m.get('portfolio_max_drawdown'), pct=True, digits=2)}</td>"
            f"<td>{_fmt(m.get('process_score_mean'))}</td>"
            "</tr>"
        )

    sample = result.get("sample_predictions", [])[:12]
    sample_rows = []
    for p in sample:
        sample_rows.append(
            "<tr>"
            f"<td>{html.escape(str(p.get('as_of')))}</td>"
            f"<td>{html.escape(str(p.get('symbol')))}</td>"
            f"<td>{html.escape(str(p.get('sector')))}</td>"
            f"<td>{p.get('direction')}</td>"
            f"<td>{_fmt(p.get('score'))}</td>"
            f"<td>{html.escape(str(p.get('skill_version')))}</td>"
            f"<td class='thesis'>{html.escape(str(p.get('thesis'))[:120])}</td>"
            "</tr>"
        )

    rsi_cards = []
    for name, run in result.get("rsi_runs", {}).items():
        items = "".join(
            f"<li>第 {d['round']} 轮：{'接纳' if d['accepted'] else '回滚'} — {html.escape(d['reason'])}</li>"
            for d in run["decisions"]
        )
        rsi_cards.append(
            f"<div class='card'><h3>{html.escape(name)}</h3>"
            f"<p>变体 {html.escape(run['variant'])}｜接纳 {run['accepted_rounds']}｜回滚 {run['rolled_back_rounds']}</p>"
            f"<ul>{items}</ul></div>"
        )

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>RSI 股票投研智能体 · 课题 4.2 演示</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;margin:0;background:#f6f7fb;color:#1c1d21}}
header{{background:linear-gradient(90deg,#624AFF,#36CED0);color:#fff;padding:28px 32px}}
main{{max-width:1080px;margin:0 auto;padding:24px 32px 64px}}
h2{{margin-top:36px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
th,td{{border:1px solid #e6e8f0;padding:6px 8px;text-align:right}}
th:first-child,td:first-child,th.thesis,td.thesis{{text-align:left}}
th{{background:#eef0fb}}
.card{{background:#fff;border:1px solid #e6e8f0;border-radius:8px;padding:12px 16px;margin:12px 0}}
.legend-item{{margin-right:16px;font-size:13px}}
.legend-item i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}}
.note{{color:#666;font-size:12px}}
.thesis{{max-width:420px;white-space:normal}}
</style></head>
<body>
<header>
<h1>RSI 股票投研智能体 · 课题 4.2 演示</h1>
<p>运行 ID：{html.escape(result['run_id'])} ｜ 留出测试窗口 {html.escape(result['config']['windows']['test_start'])} ~ {html.escape(result['config']['windows']['test_end'])}</p>
</header>
<main>
<p class="note">{html.escape(DISCLAIMER)} 数据来自公开免费行情接口；模型为本地开源 Qwen（零 API 费用）。</p>
<h2>留出窗口净值曲线（各配置）</h2>
<div class="card">
<div>{''.join(legend)}</div>
<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="净值曲线">
<rect x="0" y="0" width="{width}" height="{height}" fill="#fff"/>
<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#ccd" />
<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#ccd" />
{''.join(paths)}
<text x="{pad}" y="{height - pad + 18}" font-size="11" fill="#666">{html.escape(dates[0] if dates else '')}</text>
<text x="{width - pad - 70}" y="{height - pad + 18}" font-size="11" fill="#666">{html.escape(dates[-1] if dates else '')}</text>
<text x="8" y="{pad}" font-size="11" fill="#666">{hi:.3f}</text>
<text x="8" y="{height - pad}" font-size="11" fill="#666">{lo:.3f}</text>
</svg>
</div>
<h2>留出窗口指标对比</h2>
<table><thead><tr><th>配置</th><th>样本数</th><th>方向准确率</th><th>IC</th><th>RankIC</th><th>年化收益</th><th>夏普</th><th>最大回撤</th><th>过程分</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>RSI 演化与验证门决策</h2>
{''.join(rsi_cards) or '<p class="note">本次运行未包含 RSI 变体。</p>'}
<h2>预测样例（留出窗口）</h2>
<table><thead><tr><th>时间截点</th><th>标的</th><th>板块</th><th>方向</th><th>score</th><th>技能版本</th><th class="thesis">推理链</th></tr></thead>
<tbody>{''.join(sample_rows)}</tbody></table>
<p class="note">{html.escape(DISCLAIMER)}</p>
</main></body></html>
"""


def write_artifacts(result: dict, out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = build_markdown_report(result)
    html_doc = build_demo_html(result)
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
    (out_dir / "demo.html").write_text(html_doc, encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "report": str(out_dir / "REPORT.md"),
        "demo": str(out_dir / "demo.html"),
        "metrics": str(out_dir / "metrics.json"),
    }
