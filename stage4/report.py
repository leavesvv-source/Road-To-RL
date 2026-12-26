"""Generate a standalone offline Chinese HTML report for the stage4 2x2 experiment."""

from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

ARMS: list[tuple[str, str, str]] = [
    ("base", "原版输入", "#4b5563"),
    ("econ", "经济特征", "#0f766e"),
    ("build", "构筑特征", "#b45309"),
    ("both", "经济＋构筑", "#1d4ed8"),
]
STEPS: list[int] = list(range(50_000, 1_000_001, 50_000))
DEFAULT_BC = Path("results/stage3/reference/baseline/eval_0100000/summary.json")


def _load_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _reach_ante(summary: dict[str, Any], target: int) -> tuple[int | None, float | None]:
    n = summary.get("n")
    count = summary.get(f"reach_ante{target}_count")
    rate = summary.get(f"reach_ante{target}_rate")
    hist = summary.get("ante_histogram")
    if count is None and isinstance(hist, dict):
        try:
            count = sum(int(v) for k, v in hist.items() if int(k) >= target)
        except (TypeError, ValueError):
            count = None
    if rate is None and count is not None and isinstance(n, (int, float)) and n > 0:
        rate = float(count) / float(n)
    return (
        int(count) if isinstance(count, (int, float)) else None,
        float(rate) if isinstance(rate, (int, float)) else None,
    )


def _wilson95(summary: dict[str, Any]) -> tuple[float, float] | None:
    raw = summary.get("wilson95")
    if isinstance(raw, list) and len(raw) == 2:
        try:
            return float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            pass
    n = summary.get("n")
    wins = summary.get("wins")
    if not isinstance(n, (int, float)) or not isinstance(wins, (int, float)) or n <= 0:
        return None
    z = 1.959963984540054
    p = float(wins) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _fmt_step(step: int) -> str:
    return "0" if step == 0 else f"{step // 1000}k"


def _format_missing_ranges(missing: list[int]) -> str:
    if not missing:
        return "完整（20/20）"
    ranges: list[str] = []
    start = prev = missing[0]
    for s in missing[1:]:
        if s == prev + 50_000:
            prev = s
        else:
            ranges.append(f"{_fmt_step(start)}–{_fmt_step(prev)}" if start != prev else _fmt_step(start))
            start = prev = s
    ranges.append(f"{_fmt_step(start)}–{_fmt_step(prev)}" if start != prev else _fmt_step(start))
    return "缺失：" + "、".join(ranges)


def _nice_max(val: float, integer: bool = False) -> tuple[float, list[float]]:
    if val <= 0:
        top = 4.0 if integer else 1.0
        return top, [0.0, top * 0.25, top * 0.5, top * 0.75, top]
    if integer:
        raw_step = max(1, math.ceil(val / 4.0))
        top = float(raw_step * 4)
        return top, [float(i * raw_step) for i in range(5)]
    exp = 10.0 ** math.floor(math.log10(val / 4.0))
    frac = (val / 4.0) / exp
    mult = 1.0 if frac <= 1 else 2.0 if frac <= 2 else 2.5 if frac <= 2.5 else 5.0 if frac <= 5 else 10.0
    step = mult * exp
    top = step * math.ceil(val / step)
    if math.isclose(top, val):
        top += step
    ticks: list[float] = []
    k = 0
    while k * step <= top + 1e-9:
        ticks.append(k * step)
        k += 1
    return top, ticks


def _fmt_tick(v: float, unit: str) -> str:
    if abs(v - round(v)) < 1e-9:
        s = f"{int(round(v))}"
    elif abs(v * 10 - round(v * 10)) < 1e-9:
        s = f"{v:.1f}"
    else:
        s = f"{v:.2f}"
    return f"{s}{unit}"


def _build_svg_chart(
    title: str,
    unit: str,
    integer: bool,
    series: list[tuple[str, str, str, list[tuple[int, float | None]]]],
) -> str:
    w, h = 520, 236
    pad_l, pad_r, pad_t, pad_b = 50, 18, 16, 36
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_x = 1_000_000.0

    vals = [y for _, _, _, pts in series for _, y in pts if y is not None]
    y_max_raw = max(vals) * 1.08 if vals else 0.0
    y_top, y_ticks = _nice_max(y_max_raw, integer=integer)
    if unit == "%" and y_top > 100.0 and (not vals or max(vals) <= 100.0):
        y_top = 100.0
        y_ticks = [0.0, 25.0, 50.0, 75.0, 100.0]

    def sx(step: int) -> float:
        return pad_l + (step / max_x) * pw

    def sy(val: float) -> float:
        return pad_t + ph - (val / y_top) * ph

    parts = [
        f'<figure class="chart-card"><figcaption>{html.escape(title)}</figcaption>',
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">',
    ]
    for tv in y_ticks:
        yy = sy(tv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" class="grid"/>'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{_fmt_tick(tv, unit)}</text>'
        )
    for tx in (0, 200_000, 400_000, 600_000, 800_000, 1_000_000):
        xx = sx(tx)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" class="vgrid"/>'
            f'<text x="{xx:.1f}" y="{h - 12}" text-anchor="middle" class="tick">{_fmt_step(tx)}</text>'
        )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" class="axis"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" class="axis"/>'
    )

    if not vals:
        parts.append(
            f'<text x="{pad_l + pw / 2:.1f}" y="{pad_t + ph / 2:.1f}" '
            f'text-anchor="middle" class="empty">暂无可用开发集数据</text>'
        )
    else:
        for key, label, color, pts in series:
            # Break polylines across missing steps (no interpolation)
            seg: list[str] = []
            for step, val in pts:
                if val is None:
                    if len(seg) >= 2:
                        parts.append(
                            f'<polyline fill="none" stroke="{color}" stroke-width="2.1" '
                            f'stroke-linejoin="round" stroke-linecap="round" points="{" ".join(seg)}"/>'
                        )
                    seg = []
                else:
                    seg.append(f"{sx(step):.1f},{sy(val):.1f}")
            if len(seg) >= 2:
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="2.1" '
                    f'stroke-linejoin="round" stroke-linecap="round" points="{" ".join(seg)}"/>'
                )
            for step, val in pts:
                if val is None:
                    continue
                val_txt = f"{int(round(val))}" if integer else f"{val:.2f}{unit}"
                r = 3.6 if step == 0 else 2.8
                stroke = "#ffffff"
                parts.append(
                    f'<circle cx="{sx(step):.1f}" cy="{sy(val):.1f}" r="{r}" fill="{color}" '
                    f'stroke="{stroke}" stroke-width="1">'
                    f'<title>{html.escape(f"{label} ({key}) @ {_fmt_step(step)}: {val_txt}")}</title></circle>'
                )

    parts.append("</svg></figure>")
    return "".join(parts)


def _metric_val(summary: dict[str, Any] | None, metric: str) -> float | None:
    if summary is None:
        return None
    if metric == "mean_blinds":
        v = summary.get("mean_blinds")
        return float(v) if isinstance(v, (int, float)) else None
    if metric == "ante5_pct":
        _, r = _reach_ante(summary, 5)
        return r * 100.0 if r is not None else None
    if metric == "ante8_pct":
        _, r = _reach_ante(summary, 8)
        return r * 100.0 if r is not None else None
    if metric == "wins":
        v = summary.get("wins")
        return float(v) if isinstance(v, (int, float)) else None
    return None


def _fmt_reach_cell(summary: dict[str, Any], target: int) -> str:
    cnt, rate = _reach_ante(summary, target)
    n = summary.get("n")
    if rate is None:
        return "—"
    pct = f"{rate * 100.0:.1f}%"
    if cnt is not None and isinstance(n, (int, float)) and n > 0:
        return f'{pct} <span class="muted">({cnt}/{int(n)})</span>'
    return pct


def _render_html(root: Path, bc_path: Path) -> str:
    bc = _load_summary(bc_path)
    bc_n = bc.get("n") if bc else None
    all_steps = [0] + STEPS

    arm_data: list[dict[str, Any]] = []
    for key, label, color in ARMS:
        arm_dir = root / key
        evals: dict[int, dict[str, Any] | None] = {
            s: _load_summary(arm_dir / f"eval_{s:07d}" / "summary.json") for s in STEPS
        }
        panel = _load_summary(arm_dir / "panel" / "summary.json")
        present = [s for s in STEPS if evals[s] is not None]
        missing = [s for s in STEPS if evals[s] is None]
        arm_data.append(
            {
                "key": key,
                "label": label,
                "color": color,
                "evals": evals,
                "present": present,
                "missing": missing,
                "panel": panel,
            }
        )

    # Overview cards
    cards_html: list[str] = []
    for d in arm_data:
        done = len(d["present"])
        pct = done / len(STEPS) * 100.0
        latest_step = d["present"][-1] if d["present"] else None
        latest_sum = d["evals"][latest_step] if latest_step is not None else None
        if latest_sum is not None:
            mb = _metric_val(latest_sum, "mean_blinds")
            a5 = _metric_val(latest_sum, "ante5_pct")
            w = _metric_val(latest_sum, "wins")
            mb_s = f"{mb:.2f}" if mb is not None else "—"
            a5_s = f"{a5:.1f}%" if a5 is not None else "—"
            w_s = f"{int(round(w))}" if w is not None else "—"
            latest_html = (
                f'<div class="kv"><span>最新开发集（{_fmt_step(latest_step)}）</span>'
                f'<strong>{mb_s} 盲注 · A5 {a5_s} · 胜 {w_s}</strong></div>'
            )
        else:
            latest_html = '<div class="kv"><span>最新开发集</span><span class="muted">暂无可用结果</span></div>'
        panel_badge = (
            '<span class="badge ok">试点已完成</span>'
            if d["panel"] is not None
            else '<span class="badge miss">试点缺失</span>'
        )
        miss_txt = _format_missing_ranges(d["missing"])
        cards_html.append(
            f'<div class="arm-card">'
            f'<div class="arm-head"><span class="dot" style="background:{d["color"]}"></span>'
            f'<span class="arm-name">{html.escape(d["label"])}</span>'
            f'<span class="arm-dir">{html.escape(d["key"])}</span>{panel_badge}</div>'
            f'<div class="bar"><div class="bar-fill" style="width:{pct:.1f}%;background:{d["color"]}"></div></div>'
            f'<div class="kv"><span>开发集评估</span><strong>{done} / {len(STEPS)}</strong></div>'
            f'{latest_html}'
            f'<div class="miss-line">{html.escape(miss_txt)}</div>'
            f'</div>'
        )

    # SVG charts
    def make_series(metric: str) -> list[tuple[str, str, str, list[tuple[int, float | None]]]]:
        out = []
        for d in arm_data:
            pts: list[tuple[int, float | None]] = [(0, _metric_val(bc, metric))]
            for s in STEPS:
                pts.append((s, _metric_val(d["evals"][s], metric)))
            out.append((d["key"], d["label"], d["color"], pts))
        return out

    charts_html = "".join(
        [
            _build_svg_chart("平均盲注数（开发集 200 种子）", "", False, make_series("mean_blinds")),
            _build_svg_chart("到达 Ante 5 比例（%）", "%", False, make_series("ante5_pct")),
            _build_svg_chart("到达 Ante 8 比例（%）", "%", False, make_series("ante8_pct")),
            _build_svg_chart("胜场数（/200 种子）", "", True, make_series("wins")),
        ]
    )

    legend_html = "".join(
        f'<span class="leg-item"><i style="background:{color}"></i>{html.escape(label)} '
        f'<span class="muted">({html.escape(key)})</span></span>'
        for key, label, color in ARMS
    )

    # Pilot table rows
    rows_html: list[str] = []
    for d in arm_data:
        p = d["panel"]
        head = (
            f'<td><span class="dot" style="background:{d["color"]}"></span>'
            f'<strong>{html.escape(d["label"])}</strong> '
            f'<span class="muted">({html.escape(d["key"])})</span></td>'
        )
        if p is None:
            rows_html.append(
                f'<tr class="missing-row">{head}'
                f'<td><span class="badge miss">缺失</span></td>'
                f'<td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>'
            )
            continue
        n = p.get("n")
        n_txt = f"{int(n)}" if isinstance(n, (int, float)) else "—"
        mb = p.get("mean_blinds")
        mb_txt = f"{float(mb):.3f}" if isinstance(mb, (int, float)) else "—"
        wins = p.get("wins")
        wins_txt = f"{int(wins)}/{n_txt}" if isinstance(wins, (int, float)) else "—"
        wr = p.get("win_rate")
        if not isinstance(wr, (int, float)) and isinstance(wins, (int, float)) and isinstance(n, (int, float)) and n > 0:
            wr = float(wins) / float(n)
        wr_txt = f"{float(wr) * 100.0:.2f}%" if isinstance(wr, (int, float)) else "—"
        ci = _wilson95(p)
        ci_txt = f"[{ci[0] * 100.0:.2f}%, {ci[1] * 100.0:.2f}%]" if ci is not None else "—"
        rows_html.append(
            f'<tr>{head}'
            f'<td><span class="badge ok">已完成（n={n_txt}）</span></td>'
            f'<td class="num">{mb_txt}</td>'
            f'<td class="num">{_fmt_reach_cell(p, 5)}</td>'
            f'<td class="num">{_fmt_reach_cell(p, 6)}</td>'
            f'<td class="num">{_fmt_reach_cell(p, 8)}</td>'
            f'<td class="num">{wins_txt}</td>'
            f'<td class="num">{wr_txt}</td>'
            f'<td class="num">{ci_txt}</td></tr>'
        )

    if bc is not None:
        bc_mb = _metric_val(bc, "mean_blinds")
        bc_a5 = _metric_val(bc, "ante5_pct")
        bc_a8 = _metric_val(bc, "ante8_pct")
        bc_w = _metric_val(bc, "wins")
        bc_note = (
            f'0 步 BC 基线已加载（n={int(bc_n) if isinstance(bc_n, (int, float)) else "—"}：'
            f'平均盲注 {f"{bc_mb:.2f}" if bc_mb is not None else "—"}，'
            f'A5 {f"{bc_a5:.1f}%" if bc_a5 is not None else "—"}，'
            f'A8 {f"{bc_a8:.1f}%" if bc_a8 is not None else "—"}，'
            f'胜场 {int(round(bc_w)) if bc_w is not None else "—"}）。'
        )
    else:
        bc_note = f"0 步 BC 基线缺失：{html.escape(str(bc_path))}。"

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _ = all_steps  # explicit 0..1M reference

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>蓝牌金注 · 四臂 2×2 实验进度</title>
<style>
:root{{--bg:#f5f6f8;--card:#fff;--line:#e1e5eb;--text:#18202c;--muted:#647082;--ok-bg:#e6f4ee;--ok-fg:#116443;--miss-bg:#f2f4f7;--miss-fg:#5c6675}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",system-ui,sans-serif;font-size:14px;line-height:1.5;font-variant-numeric:tabular-nums}}
.wrap{{max-width:1120px;margin:0 auto;padding:24px 20px 36px}}
header{{margin-bottom:18px;border-bottom:1px solid var(--line);padding-bottom:14px}}
h1{{margin:0 0 6px;font-size:21px;font-weight:700;letter-spacing:-.01em}}
.sub{{color:var(--muted);font-size:13px;display:flex;flex-wrap:wrap;gap:6px 14px}}
.chips{{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}}
.chip{{background:#eef1f6;border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:12px;color:#334155}}
section{{margin-top:20px}}
h2{{margin:0 0 10px;font-size:15px;font-weight:650;color:#1f2937}}
.cards{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}
.arm-card,.chart-card,.table-wrap{{background:var(--card);border:1px solid var(--line);border-radius:10px}}
.arm-card{{padding:12px 14px}}
.arm-head{{display:flex;align-items:center;gap:6px;margin-bottom:8px}}
.arm-name{{font-weight:650}}
.arm-dir{{color:var(--muted);font-size:12px}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;flex:none;margin-right:2px}}
.badge{{margin-left:auto;font-size:11px;padding:1px 7px;border-radius:999px;font-weight:500;white-space:nowrap}}
.badge.ok{{background:var(--ok-bg);color:var(--ok-fg)}}
.badge.miss{{background:var(--miss-bg);color:var(--miss-fg)}}
.bar{{height:5px;background:#edf0f4;border-radius:999px;overflow:hidden;margin-bottom:8px}}
.bar-fill{{height:100%;border-radius:999px}}
.kv{{display:flex;justify-content:space-between;gap:8px;font-size:12px;color:var(--muted);margin-top:3px}}
.kv strong{{color:var(--text);font-weight:600}}
.miss-line{{margin-top:6px;font-size:11.5px;color:var(--muted);border-top:1px dashed var(--line);padding-top:5px}}
.legend{{display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;font-size:12.5px;margin-bottom:10px;color:#334155}}
.leg-item{{display:inline-flex;align-items:center;gap:6px}}
.leg-item i{{display:inline-block;width:16px;height:3px;border-radius:2px}}
.charts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
.chart-card{{margin:0;padding:12px 12px 8px}}
.chart-card figcaption{{font-size:13px;font-weight:600;margin:0 0 6px 4px;color:#1f2937}}
svg{{width:100%;height:auto;display:block}}
.grid{{stroke:#edf0f4;stroke-width:1}}
.vgrid{{stroke:#f3f5f8;stroke-width:1}}
.axis{{stroke:#b9c2cf;stroke-width:1}}
.tick{{fill:#647082;font-size:10.5px}}
.empty{{fill:#8a94a6;font-size:12px}}
.table-wrap{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px;min-width:740px}}
th,td{{padding:9px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{background:#fafbfc;color:#475569;font-weight:600;font-size:12px}}
tr:last-child td{{border-bottom:none}}
td.num,th.num{{text-align:right}}
tr.missing-row td{{color:var(--muted)}}
.muted{{color:var(--muted);font-weight:400}}
footer{{margin-top:18px;font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:3px}}
@media (max-width:960px){{.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}.charts{{grid-template-columns:1fr}}}}
@media (max-width:520px){{.cards{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>蓝牌金注 · 四臂 2×2 实验进度</h1>
    <div class="sub">
      <span>目录：{html.escape(str(root))}</span>
      <span>生成时间：{html.escape(ts)}</span>
    </div>
    <div class="chips">
      <span class="chip">Plain PPO</span>
      <span class="chip">seed 17</span>
      <span class="chip">同一 BC 起点</span>
      <span class="chip">冻结出牌/弃牌</span>
      <span class="chip">无排序 · 无联合训练</span>
      <span class="chip">开发集 200 种子 / 每 50k 步</span>
      <span class="chip">试点集 1000 种子 / 终局</span>
    </div>
  </header>

  <section>
    <h2>进度与缺失状态</h2>
    <div class="cards">{"".join(cards_html)}</div>
  </section>

  <section>
    <h2>开发集曲线（固定 200 种子，含 0 步 BC 起点）</h2>
    <div class="legend">{legend_html}<span class="muted">缺失步数直接断线，不做插值</span></div>
    <div class="charts">{charts_html}</div>
  </section>

  <section>
    <h2>终局试点集对比（固定 1000 种子）</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>实验臂</th>
            <th>状态</th>
            <th class="num">平均盲注</th>
            <th class="num">Ante ≥5</th>
            <th class="num">Ante ≥6</th>
            <th class="num">Ante ≥8</th>
            <th class="num">胜场</th>
            <th class="num">胜率</th>
            <th class="num">95% Wilson 区间</th>
          </tr>
        </thead>
        <tbody>{"".join(rows_html)}</tbody>
      </table>
    </div>
  </section>

  <footer>
    <div>{html.escape(bc_note)}</div>
    <div>仅展示已落盘且可解析的结果；缺失项以“缺失”或“—”标示，不包含推测性结论。</div>
  </footer>
</div>
</body>
</html>
"""


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate offline Chinese HTML report for stage4.")
    parser.add_argument("--root", type=Path, default=Path("results/stage4"))
    parser.add_argument("--out", type=Path, default=Path("results/stage4/progress.html"))
    parser.add_argument("--bc", type=Path, default=DEFAULT_BC)
    args = parser.parse_args(argv)
    _write_atomic(args.out, _render_html(args.root, args.bc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
