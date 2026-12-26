"""Stage 3 Chinese HTML progress report generator (self-contained, stdlib only).

Usage:
    python3 -m stage3.report --root results/stage3 --out results/stage3/progress.html
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

EXPECTED_STEPS: tuple[int, ...] = tuple(range(50_000, 1_000_001, 50_000))
ARMS: tuple[str, ...] = ("plain", "explore")
Z_95: float = 1.959963984540054
REPO_ROOT: Path = Path(__file__).resolve().parent.parent


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(k, n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _resolve_default_path(explicit: str | None, default_rel: str) -> Path:
    if explicit is not None:
        return Path(explicit)
    cwd_path = Path(default_rel)
    if cwd_path.exists():
        return cwd_path
    repo_path = REPO_ROOT / default_rel
    if repo_path.exists():
        return repo_path
    return cwd_path


def parse_summary(
    path: Path,
    *,
    arm: str,
    step: int | None,
    scope: str,
    warnings: list[str],
) -> dict[str, Any] | None:
    """Parse one summary.json file using the shared Stage 2/3 schema."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"无法解析 {path}: {exc}")
        return None
    if not isinstance(raw, dict):
        warnings.append(f"格式异常（非 JSON 对象）: {path}")
        return None

    required = ("n", "wins", "mean_blinds", "ante_histogram")
    missing_keys = [k for k in required if k not in raw]
    if missing_keys:
        warnings.append(f"缺少必要字段 {missing_keys}: {path}")
        return None

    try:
        n = int(raw["n"])
        wins = int(raw["wins"])
        mean_blinds = float(raw["mean_blinds"])
        errors = int(raw.get("errors", 0))
        truncations = int(raw.get("truncations", 0))
        verified_count = int(raw.get("verified_count", 0))
        raw_hist = raw["ante_histogram"]
        if not isinstance(raw_hist, dict):
            raise TypeError("ante_histogram must be dict")
        hist_int: dict[int, int] = {}
        for k, v in raw_hist.items():
            hist_int[int(k)] = int(v)
    except (TypeError, ValueError) as exc:
        warnings.append(f"字段数值类型错误 {path}: {exc}")
        return None

    if n < 0 or wins < 0:
        warnings.append(f"局数或胜场为负 {path}: n={n}, wins={wins}")
        return None

    win_rate = (wins / n) if n > 0 else 0.0
    if "win_rate" in raw and raw["win_rate"] is not None and n > 0:
        reported_wr = float(raw["win_rate"])
        if abs(reported_wr - win_rate) > 1e-4:
            warnings.append(
                f"{path} 中 win_rate={reported_wr:.6f} 与 wins/n={win_rate:.6f} 不一致，已按 wins/n 计算"
            )

    ante_ge5 = sum(v for k, v in hist_int.items() if k >= 5)
    ante_ge8 = sum(v for k, v in hist_int.items() if k >= 8)
    ante_ge5_rate = (ante_ge5 / n) if n > 0 else 0.0
    ante_ge8_rate = (ante_ge8 / n) if n > 0 else 0.0

    ante_bins = {str(a): hist_int.get(a, 0) for a in range(1, 10)}
    extra_above_9 = sum(v for k, v in hist_int.items() if k > 9)
    if extra_above_9:
        ante_bins["9"] += extra_above_9

    win_lo, win_hi = wilson_ci(wins, n)
    ge5_lo, ge5_hi = wilson_ci(ante_ge5, n)
    ge8_lo, ge8_hi = wilson_ci(ante_ge8, n)

    try:
        mtime = dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    except OSError:
        mtime = ""

    return {
        "arm": arm,
        "step": step,
        "scope": scope,
        "path": str(path),
        "mtime": mtime,
        "n": n,
        "wins": wins,
        "win_rate": round(win_rate, 6),
        "win_ci": [round(win_lo, 6), round(win_hi, 6)],
        "mean_blinds": round(mean_blinds, 4),
        "ante_ge5_count": ante_ge5,
        "ante_ge5_rate": round(ante_ge5_rate, 6),
        "ante_ge5_ci": [round(ge5_lo, 6), round(ge5_hi, 6)],
        "ante_ge8_count": ante_ge8,
        "ante_ge8_rate": round(ante_ge8_rate, 6),
        "ante_ge8_ci": [round(ge8_lo, 6), round(ge8_hi, 6)],
        "ante_histogram": ante_bins,
        "hist_total": sum(hist_int.values()),
        "errors": errors,
        "truncations": truncations,
        "verified_count": verified_count,
    }


def _intervals_overlap(a: list[float], b: list[float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def build_notices(
    dev_bc: dict[str, Any] | None,
    dev_arms: dict[str, list[dict[str, Any]]],
    panel: dict[str, dict[str, Any] | None],
    warnings: list[str],
) -> list[dict[str, str]]:
    """Generate strictly factual, conservative Chinese interpretation notices."""
    notices: list[dict[str, str]] = []
    n_plain = len(dev_arms["plain"])
    n_explore = len(dev_arms["explore"])
    total_expected = len(EXPECTED_STEPS)

    if n_plain == 0 and n_explore == 0:
        notices.append({
            "level": "info",
            "title": "尚无已完成的强化学习检查点",
            "body": (
                f"当前在 5万–100万步范围内未检测到任何已完成的检查点（普通 PPO 0/{total_expected}，探索 PPO 0/{total_expected}）。"
                "目前仅展示第 0 步原始 BC 基线，不能推断训练趋势。"
            ),
        })
    elif n_plain < total_expected or n_explore < total_expected:
        notices.append({
            "level": "info",
            "title": "训练与评估仍在进行中",
            "body": (
                f"当前已观测检查点：普通 PPO {n_plain}/{total_expected}，探索 PPO {n_explore}/{total_expected}。"
                "在 100万步训练及最终 1000 局配对复测完成前，曲线仅反映阶段性进度，不可据此推断最终收敛水平或分支胜负。"
            ),
        })

    if n_plain != n_explore and (n_plain > 0 or n_explore > 0):
        latest_p = dev_arms["plain"][-1]["step"] if n_plain else 0
        latest_e = dev_arms["explore"][-1]["step"] if n_explore else 0
        notices.append({
            "level": "info",
            "title": "两分支评估进度尚未对齐",
            "body": (
                f"普通 PPO 最新步数为 {latest_p:,}（{n_plain} 个点），探索 PPO 最新步数为 {latest_e:,}（{n_explore} 个点）。"
                "对比两分支时请仅在相同训练步数下进行比较。"
            ),
        })

    all_dev = ([dev_bc] if dev_bc else []) + dev_arms["plain"] + dev_arms["explore"]
    if all_dev:
        max_dev_wins = max(r["wins"] for r in all_dev)
        max_dev_wr = max(r["win_rate"] for r in all_dev)
        if max_dev_wins <= 2 or max_dev_wr < 0.02:
            notices.append({
                "level": "warn",
                "title": "开发集胜场较少，尚难判断胜率差异",
                "body": (
                    f"当前开发集所有已观测节点中最高胜场仅为 {max_dev_wins} 局（最高胜率 {max_dev_wr * 100:.2f}%），"
                    "各节点 Wilson 95% 置信区间宽且重叠，无法区分胜率优劣。请优先以平均通过盲注数、终局底注 ≥5 与 ≥8 比例衡量进展。"
                ),
            })

    panel_present = [r for r in panel.values() if r is not None]
    if 0 < len(panel_present) < 3:
        missing_names = [
            {"bc": "原始 BC 基线", "plain": "普通 PPO 最终模型", "explore": "探索 PPO 最终模型"}[k]
            for k in ("bc", "plain", "explore")
            if panel[k] is None
        ]
        notices.append({
            "level": "info",
            "title": "最终 1000 局配对复测尚未齐全",
            "body": f"尚缺：{'、'.join(missing_names)}。未生成的评估保持空缺，不做任何补全或外推。",
        })
    elif len(panel_present) == 3:
        max_panel_wins = max(r["wins"] for r in panel_present)
        bc_p, pl_p, ex_p = panel["bc"], panel["plain"], panel["explore"]
        assert bc_p and pl_p and ex_p
        all_overlap = (
            _intervals_overlap(bc_p["win_ci"], pl_p["win_ci"])
            and _intervals_overlap(bc_p["win_ci"], ex_p["win_ci"])
            and _intervals_overlap(pl_p["win_ci"], ex_p["win_ci"])
        )
        if max_panel_wins <= 5 or all_overlap:
            notices.append({
                "level": "warn",
                "title": "最终 1000 局面板胜率区间重叠或胜场极少",
                "body": (
                    f"最终面板最高胜场为 {max_panel_wins} 局。"
                    "加之训练仅使用单训练种子，胜率差异尚不足以得出稳健结论，请结合平均通过盲注数与底注 ≥5/≥8 比例综合评估。"
                ),
            })

    all_records = all_dev + panel_present
    total_err = sum(r["errors"] for r in all_records)
    total_trunc = sum(r["truncations"] for r in all_records)
    total_games = sum(r["n"] for r in all_records)
    total_verified = sum(r["verified_count"] for r in all_records)
    if total_err > 0 or total_trunc > 0 or total_verified < total_games:
        notices.append({
            "level": "danger",
            "title": "检测到评估异常或未完全校验对局",
            "body": (
                f"累计观测 {total_games:,} 局中：已校验 {total_verified:,} 局，错误 {total_err:,} 局，截断 {total_trunc:,} 局。"
                "请先核查对应检查点的异常记录再采信指标。"
            ),
        })

    for w in warnings:
        notices.append({"level": "danger", "title": "文件读取告警", "body": w})

    return notices


def collect_report_data(
    root: Path,
    baseline_path: Path,
    panel_baseline_path: Path,
) -> dict[str, Any]:
    """Scan root and baseline paths for all actually present Stage 3 observations."""
    warnings: list[str] = []

    dev_bc = parse_summary(
        baseline_path, arm="bc", step=0, scope="dev", warnings=warnings
    )

    dev_arms: dict[str, list[dict[str, Any]]] = {"plain": [], "explore": []}
    for arm in ARMS:
        for step in EXPECTED_STEPS:
            summary_path = root / arm / f"eval_{step:07d}" / "summary.json"
            rec = parse_summary(
                summary_path, arm=arm, step=step, scope="dev", warnings=warnings
            )
            if rec is not None:
                dev_arms[arm].append(rec)

    panel: dict[str, dict[str, Any] | None] = {
        "bc": parse_summary(
            panel_baseline_path, arm="bc", step=0, scope="panel", warnings=warnings
        ),
        "plain": parse_summary(
            root / "plain" / "panel" / "summary.json",
            arm="plain",
            step=None,
            scope="panel",
            warnings=warnings,
        ),
        "explore": parse_summary(
            root / "explore" / "panel" / "summary.json",
            arm="explore",
            step=None,
            scope="panel",
            warnings=warnings,
        ),
    }

    all_dev = ([dev_bc] if dev_bc else []) + dev_arms["plain"] + dev_arms["explore"]
    all_panel = [r for r in panel.values() if r is not None]
    all_records = all_dev + all_panel

    counts = {
        "expected_steps_per_arm": len(EXPECTED_STEPS),
        "dev_bc": 1 if dev_bc else 0,
        "dev_plain": len(dev_arms["plain"]),
        "dev_explore": len(dev_arms["explore"]),
        "dev_total_files": len(all_dev),
        "dev_total_games": sum(r["n"] for r in all_dev),
        "panel_bc": 1 if panel["bc"] else 0,
        "panel_plain": 1 if panel["plain"] else 0,
        "panel_explore": 1 if panel["explore"] else 0,
        "panel_total_files": len(all_panel),
        "panel_total_games": sum(r["n"] for r in all_panel),
        "total_files": len(all_records),
        "total_games": sum(r["n"] for r in all_records),
        "total_verified": sum(r["verified_count"] for r in all_records),
        "total_errors": sum(r["errors"] for r in all_records),
        "total_truncations": sum(r["truncations"] for r in all_records),
    }

    notices = build_notices(dev_bc, dev_arms, panel, warnings)

    return {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(root),
        "baseline_path": str(baseline_path),
        "panel_baseline_path": str(panel_baseline_path),
        "expected_steps": list(EXPECTED_STEPS),
        "dev": {
            "bc": dev_bc,
            "plain": dev_arms["plain"],
            "explore": dev_arms["explore"],
        },
        "panel": panel,
        "counts": counts,
        "notices": notices,
        "warnings": warnings,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage 3 强化学习训练进度报告</title>
<style>
:root {
  --bg: #f5f7fa;
  --card: #ffffff;
  --border: #dfe5ee;
  --text: #16212e;
  --muted: #5a6878;
  --subtle: #8592a2;
  --bc: #64748b;
  --plain: #2563eb;
  --explore: #d97706;
  --ok: #15803d;
  --warn-bg: #fffbeb;
  --warn-bd: #f59e0b;
  --warn-tx: #92400e;
  --info-bg: #eff6ff;
  --info-bd: #60a5fa;
  --info-tx: #1e40af;
  --danger-bg: #fef2f2;
  --danger-bd: #ef4444;
  --danger-tx: #991b1b;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  --radius: 10px;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB",
               "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif;
  font-size: 14px;
  line-height: 1.55;
}
.wrap {
  max-width: 1260px;
  margin: 0 auto;
  padding: 20px 20px 44px;
}
header.hero {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 22px;
  box-shadow: var(--shadow);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
}
.hero h1 {
  margin: 0 0 6px;
  font-size: 21px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.hero .sub {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
}
.meta-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  background: #f1f5f9;
  color: #334155;
  border: 1px solid var(--border);
  font-variant-numeric: tabular-nums;
}
.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex: none;
}
.obs-bar {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 10px;
  margin-top: 14px;
}
.obs-item {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 11px 14px;
  box-shadow: var(--shadow);
}
.obs-item .lbl {
  font-size: 12px;
  color: var(--muted);
}
.obs-item .val {
  font-size: 18px;
  font-weight: 700;
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}
.obs-item .det {
  font-size: 11.5px;
  color: var(--subtle);
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}
.scope-card {
  margin-top: 14px;
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 4px solid #334155;
  border-radius: 8px;
  padding: 12px 16px;
  box-shadow: var(--shadow);
}
.scope-card h3 {
  margin: 0 0 6px;
  font-size: 13.5px;
  font-weight: 700;
}
.scope-list {
  margin: 0;
  padding-left: 18px;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 4px 20px;
  font-size: 12.5px;
  color: var(--muted);
}
.notices {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 12px;
}
.notice {
  border-radius: 8px;
  padding: 10px 14px;
  font-size: 12.8px;
  border: 1px solid;
}
.notice strong { margin-right: 6px; }
.notice.info { background: var(--info-bg); border-color: var(--info-bd); color: var(--info-tx); }
.notice.warn { background: var(--warn-bg); border-color: var(--warn-bd); color: var(--warn-tx); }
.notice.danger { background: var(--danger-bg); border-color: var(--danger-bd); color: var(--danger-tx); }

section.block {
  margin-top: 22px;
}
.sec-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 12px;
  padding-bottom: 6px;
  border-bottom: 2px solid var(--border);
}
.sec-head h2 {
  margin: 0;
  font-size: 17px;
  font-weight: 700;
}
.sec-head .hint {
  font-size: 12.5px;
  color: var(--muted);
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(265px, 1fr));
  gap: 12px;
  margin-bottom: 14px;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow);
}
.kpi-card .arm-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.arm-tag {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-weight: 700;
  font-size: 14px;
}
.step-tag {
  font-size: 12px;
  color: var(--muted);
  background: #f1f5f9;
  padding: 2px 8px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}
.kpi-metrics {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px 12px;
}
.km .k { font-size: 11.5px; color: var(--muted); }
.km .v { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }
.km .s { font-size: 11px; color: var(--subtle); font-variant-numeric: tabular-nums; }
.delta-pos { color: var(--ok); font-weight: 600; }
.delta-neg { color: #b91c1c; font-weight: 600; }
.delta-flat { color: var(--muted); }

.toolbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 12px;
}
.btn-group {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.btn {
  appearance: none;
  border: 1px solid var(--border);
  background: #fff;
  color: var(--text);
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 12px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: background 0.12s, border-color 0.12s;
}
.btn:hover { background: #f8fafc; }
.btn.active {
  background: #eef2ff;
  border-color: #6366f1;
  color: #1e3a8a;
  font-weight: 600;
}
.btn.off {
  opacity: 0.45;
  text-decoration: line-through;
}

.charts-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 880px) {
  .charts-grid { grid-template-columns: 1fr; }
}
.chart-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px 12px;
  box-shadow: var(--shadow);
  position: relative;
}
.chart-card.wide { grid-column: 1 / -1; }
.chart-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  margin-bottom: 6px;
}
.chart-head h3 {
  margin: 0;
  font-size: 14.5px;
  font-weight: 700;
}
.chart-head .unit {
  font-size: 11.5px;
  color: var(--muted);
}
.svg-wrap {
  width: 100%;
  overflow: hidden;
}
.svg-wrap svg {
  display: block;
  width: 100%;
  height: auto;
  user-select: none;
}

.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow);
  margin-top: 12px;
}
.card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
}
.card-head h3 {
  margin: 0;
  font-size: 14.5px;
  font-weight: 700;
}
.table-wrap {
  overflow-x: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.6px;
  font-variant-numeric: tabular-nums;
}
th, td {
  padding: 8px 10px;
  border-bottom: 1px solid #edf1f6;
  text-align: right;
  white-space: nowrap;
}
th {
  background: #f8fafc;
  color: var(--muted);
  font-weight: 600;
  position: sticky;
  top: 0;
}
th.left, td.left { text-align: left; }
th.sortable { cursor: pointer; }
th.sortable:hover { color: var(--text); background: #f1f5f9; }
tr:hover td { background: #f8fafc; }
tr.row-bc td { background: #f8fafc; font-weight: 500; }
.badge-ok {
  color: var(--ok);
  background: #f0fdf4;
  border: 1px solid #bbf7d0;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 11.5px;
}
.badge-bad {
  color: #b91c1c;
  background: #fef2f2;
  border: 1px solid #fecaca;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 11.5px;
}
.badge-miss {
  color: var(--muted);
  background: #f1f5f9;
  border: 1px dashed #cbd5e1;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 12px;
}
.empty-box {
  border: 1px dashed #cbd5e1;
  border-radius: 8px;
  padding: 16px;
  text-align: center;
  color: var(--muted);
  font-size: 13px;
  background: #fafbfd;
}
select.ctl {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
  background: #fff;
  color: var(--text);
}
#tooltip {
  position: fixed;
  pointer-events: none;
  z-index: 9999;
  display: none;
  background: rgba(15, 23, 42, 0.95);
  color: #f8fafc;
  border-radius: 8px;
  padding: 9px 12px;
  font-size: 12px;
  line-height: 1.5;
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.25);
  max-width: 310px;
  font-variant-numeric: tabular-nums;
}
#tooltip .tt-title {
  font-weight: 700;
  margin-bottom: 4px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.16);
  padding-bottom: 3px;
}
footer {
  margin-top: 26px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  color: var(--subtle);
  font-size: 11.8px;
}
footer details { margin-top: 6px; }
footer code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11px;
  color: #475569;
}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div>
      <h1>蓝牌金注 · 百万步训练与整局评估</h1>
      <p class="sub">金色赌注 · 蓝色牌组（Gold Stake · Blue Deck）｜仅训练商店与卡包决策（出牌/弃牌冻结）｜单训练种子</p>
    </div>
    <div class="meta-pills" id="meta-pills"></div>
  </header>

  <div class="obs-bar" id="obs-bar"></div>

  <div class="scope-card">
    <h3>怎样读这组实验</h3>
    <ul class="scope-list">
      <li>两组都从同一个模仿学习模型（BC）开始。探索组额外奖励少见的小丑牌组合，最后 30 万步逐渐撤去奖励。</li>
      <li>每组训练 100 万次商店与开包决策。出牌和弃牌策略固定。每隔 5 万步，用同一组 200 局评估模型。</li>
      <li>最后用此前试跑的 1,000 个种子配对复测。所有模型都在同一台服务器上重测。正式测试集继续封存。</li>
      <li>每组仅训练一次。胜率的 Wilson 95% 区间反映评测局数带来的不确定性。胜场少时，可结合平均通过盲注数和到达底注 5、8 的比例观察进步。</li>
    </ul>
  </div>

  <div class="notices" id="notices"></div>

  <section class="block" id="sec-dev">
    <div class="sec-head">
      <h2>一、开发集训练曲线（第 0 步 BC + 每 5 万步检查点，至 100 万步）</h2>
      <span class="hint">每个点代表一次完整的 200 局评估</span>
    </div>

    <div class="kpi-grid" id="dev-kpis"></div>

    <div class="toolbar">
      <div class="btn-group">
        <span style="font-size:12px;color:var(--muted);">横轴量程：</span>
        <button class="btn active" id="btn-x-full" type="button">完整 0–100万步</button>
        <button class="btn" id="btn-x-zoom" type="button">聚焦已观测区间</button>
      </div>
      <div class="btn-group">
        <span style="font-size:12px;color:var(--muted);">曲线显示：</span>
        <button class="btn" id="btn-ser-bc" type="button"><span class="dot" style="background:var(--bc)"></span>BC 基线</button>
        <button class="btn" id="btn-ser-plain" type="button"><span class="dot" style="background:var(--plain)"></span>普通 PPO</button>
        <button class="btn" id="btn-ser-explore" type="button"><span class="dot" style="background:var(--explore)"></span>探索 PPO</button>
        <button class="btn active" id="btn-ci" type="button">Wilson 95% 误差棒</button>
      </div>
    </div>

    <div class="charts-grid">
      <div class="chart-card wide">
        <div class="chart-head">
          <h3>1. 平均通过盲注数（Mean Blinds，主进展指标）</h3>
          <span class="unit">横轴：商店与卡包训练步数｜纵轴：平均通过盲注数</span>
        </div>
        <div class="svg-wrap" id="chart-blinds"></div>
      </div>

      <div class="chart-card">
        <div class="chart-head">
          <h3>2. 终局底注 ≥ 5 比例</h3>
          <span class="unit">含底注 5–9（%）｜附 Wilson 95% 区间</span>
        </div>
        <div class="svg-wrap" id="chart-ge5"></div>
      </div>

      <div class="chart-card">
        <div class="chart-head">
          <h3>3. 终局底注 ≥ 8 比例</h3>
          <span class="unit">含底注 8 与 9 通关（%）｜附 Wilson 95% 区间</span>
        </div>
        <div class="svg-wrap" id="chart-ge8"></div>
      </div>

      <div class="chart-card wide">
        <div class="chart-head">
          <h3>4. 胜率（Win Rate，附 胜场/总局数 与 Wilson 95% 置信区间）</h3>
          <span class="unit">底注 9 即通关获胜｜近零胜阶段区间宽且重叠，谨慎解读</span>
        </div>
        <div class="svg-wrap" id="chart-win"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3>开发集终局底注分布对比（底注 1–9，其中 9 = 通关获胜）</h3>
        <div class="btn-group">
          <label for="dev-hist-select" style="font-size:12px;color:var(--muted);">对比步数：</label>
          <select id="dev-hist-select" class="ctl"></select>
        </div>
      </div>
      <div class="svg-wrap" id="chart-dev-hist"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3>开发集检查点指标明细表</h3>
        <div class="btn-group">
          <button class="btn active" data-filter="all" type="button">全部记录</button>
          <button class="btn" data-filter="latest" type="button">基线与最新</button>
          <button class="btn" data-filter="plain" type="button">仅普通 PPO</button>
          <button class="btn" data-filter="explore" type="button">仅探索 PPO</button>
        </div>
      </div>
      <div class="table-wrap">
        <table id="dev-table">
          <thead>
            <tr>
              <th class="left sortable" data-col="arm">分支</th>
              <th class="sortable" data-col="step">训练步数</th>
              <th class="sortable" data-col="n">局数</th>
              <th class="sortable" data-col="mean_blinds">平均通过盲注 (ΔBC)</th>
              <th class="sortable" data-col="ante_ge5_rate">底注 ≥5 (计数 / Wilson 95%)</th>
              <th class="sortable" data-col="ante_ge8_rate">底注 ≥8 (计数 / Wilson 95%)</th>
              <th class="sortable" data-col="win_rate">胜率 (胜场/总数 / Wilson 95%)</th>
              <th class="sortable" data-col="verified_count">校验 / 错误 / 截断</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  __PAIRED_MILESTONE_SECTION__

  <section class="block" id="sec-panel">
    <div class="sec-head">
      <h2>二、最终 1000 局配对复测评估（Final Matched 1000-Seed Panel）</h2>
      <span class="hint">三个模型使用相同的 1,000 个种子，从正常开局打到终局。</span>
    </div>

    <div class="kpi-grid" id="panel-kpis"></div>

    <div class="charts-grid">
      <div class="chart-card">
        <div class="chart-head">
          <h3>最终面板核心指标对比</h3>
          <span class="unit">左：平均通过盲注数｜右：底注 ≥5 / ≥8 / 胜率（含 Wilson 95% 区间）</span>
        </div>
        <div class="svg-wrap" id="chart-panel-bars"></div>
      </div>

      <div class="chart-card">
        <div class="chart-head">
          <h3>最终面板终局底注分布（底注 1–9，9 = 通关）</h3>
          <span class="unit">横轴：终局底注｜纵轴：占 1000 局比例（%）</span>
        </div>
        <div class="svg-wrap" id="chart-panel-hist"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3>最终 1000 局配对复测指标明细</h3>
        <span style="font-size:12px;color:var(--muted);" id="panel-status-note"></span>
      </div>
      <div class="table-wrap">
        <table id="panel-table">
          <thead>
            <tr>
              <th class="left">模型分支</th>
              <th>状态</th>
              <th>局数</th>
              <th>平均通过盲注 (ΔBC)</th>
              <th>底注 ≥5 (计数 / Wilson 95%)</th>
              <th>底注 ≥8 (计数 / Wilson 95%)</th>
              <th>胜率 (胜场/总数 / Wilson 95%)</th>
              <th>校验 / 错误 / 截断</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <footer id="footer"></footer>
</div>
<div id="tooltip"></div>

<script>
const DATA = __REPORT_DATA_JSON__;

const COLORS = { bc: "#64748b", plain: "#2563eb", explore: "#d97706" };
const ARM_NAME = { bc: "原始 BC 基线", plain: "普通 PPO", explore: "探索 PPO" };
const PANEL_NAME = { bc: "原始 BC 面板基线", plain: "普通 PPO 最终模型", explore: "探索 PPO 最终模型" };
const ARM_ORDER = { bc: 0, plain: 1, explore: 2 };
const estTextW = (s) => Array.from(String(s)).reduce((acc, ch) => acc + (ch.charCodeAt(0) > 127 ? 11.5 : 6.6), 0);

const STATE = {
  xFull: true,
  showCI: true,
  visible: { bc: true, plain: true, explore: true },
  filter: "all",
  sortCol: "step",
  sortAsc: true,
  histMode: "latest",
};

const el = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtPct = (v, d = 2) => (v * 100).toFixed(d) + "%";
const fmtStep = (s) => (s === 0 ? "0（BC）" : s >= 10000 ? (s / 10000).toFixed(s % 10000 === 0 ? 0 : 1) + "万" : String(s));
const fmtStepFull = (s) => (s === null || s === undefined ? "—" : Number(s).toLocaleString("en-US"));
const fmtDelta = (val, base, digits = 2, suffix = "") => {
  if (base === null || base === undefined) return "";
  const d = val - base;
  const cls = Math.abs(d) < 1e-9 ? "delta-flat" : d > 0 ? "delta-pos" : "delta-neg";
  const sign = d > 0 ? "+" : "";
  return `<span class="${cls}">${sign}${d.toFixed(digits)}${suffix}</span>`;
};
const fmtCI = (ci, d = 2) => `[${(ci[0] * 100).toFixed(d)}%, ${(ci[1] * 100).toFixed(d)}%]`;

function showTip(evt, htmlText) {
  const tip = el("tooltip");
  tip.innerHTML = htmlText;
  tip.style.display = "block";
  const pad = 14;
  const w = tip.offsetWidth || 260;
  const h = tip.offsetHeight || 120;
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + w > window.innerWidth - 10) x = evt.clientX - w - pad;
  if (y + h > window.innerHeight - 10) y = evt.clientY - h - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
function hideTip() { el("tooltip").style.display = "none"; }

function renderHeaderAndObs() {
  const c = DATA.counts;
  el("meta-pills").innerHTML = [
    `<span class="pill">生成时间：${esc(DATA.generated_at)}</span>`,
    `<span class="pill">数据目录：${esc(DATA.root)}</span>`,
    `<span class="pill"><span class="dot" style="background:var(--plain)"></span>普通 PPO</span>`,
    `<span class="pill"><span class="dot" style="background:var(--explore)"></span>探索 PPO</span>`,
  ].join("");

  const maxP = DATA.dev.plain.length ? fmtStep(DATA.dev.plain[DATA.dev.plain.length - 1].step) : "暂无";
  const maxE = DATA.dev.explore.length ? fmtStep(DATA.dev.explore[DATA.dev.explore.length - 1].step) : "暂无";
  const okIntegrity = c.total_errors === 0 && c.total_truncations === 0 && c.total_verified === c.total_games;

  el("obs-bar").innerHTML = `
    <div class="obs-item">
      <div class="lbl">开发集 BC 基线（第 0 步）</div>
      <div class="val">${c.dev_bc} / 1</div>
      <div class="det">${DATA.dev.bc ? `已加载 ${DATA.dev.bc.n} 局` : "未找到基线文件"}</div>
    </div>
    <div class="obs-item">
      <div class="lbl">普通 PPO 开发集检查点</div>
      <div class="val" style="color:var(--plain)">${c.dev_plain} / ${c.expected_steps_per_arm}</div>
      <div class="det">最新步数：${esc(maxP)}</div>
    </div>
    <div class="obs-item">
      <div class="lbl">探索 PPO 开发集检查点</div>
      <div class="val" style="color:var(--explore)">${c.dev_explore} / ${c.expected_steps_per_arm}</div>
      <div class="det">最新步数：${esc(maxE)}</div>
    </div>
    <div class="obs-item">
      <div class="lbl">最终 1000 局配对复测</div>
      <div class="val">${c.panel_total_files} / 3</div>
      <div class="det">BC ${c.panel_bc}/1 · 普通 ${c.panel_plain}/1 · 探索 ${c.panel_explore}/1</div>
    </div>
    <div class="obs-item">
      <div class="lbl">开发集及最终复测（含 BC）</div>
      <div class="val">${c.total_games.toLocaleString("en-US")} 局</div>
      <div class="det" style="color:${okIntegrity ? "var(--ok)" : "#b91c1c"}">
        ${c.total_files} 个文件 · 已校验 ${c.total_verified.toLocaleString("en-US")} · 错 ${c.total_errors} / 截 ${c.total_truncations}
      </div>
    </div>
  `;

  el("notices").innerHTML = DATA.notices.map((n) => `
    <div class="notice ${esc(n.level)}"><strong>${esc(n.title)}：</strong>${esc(n.body)}</div>
  `).join("");
}

function renderKpiCard(title, color, rec, bcRec, missingText) {
  if (!rec) {
    return `
      <div class="kpi-card">
        <div class="arm-row">
          <span class="arm-tag"><span class="dot" style="background:${color}"></span>${esc(title)}</span>
          <span class="badge-miss">暂无观测</span>
        </div>
        <div class="empty-box">${esc(missingText)}</div>
      </div>
    `;
  }
  const isBc = rec === bcRec;
  const stepLabel = rec.scope === "panel" ? `${rec.n} 局面板` : (rec.step === 0 ? `第 0 步 · ${rec.n} 局` : `最新 ${fmtStep(rec.step)} · ${rec.n} 局`);
  const dBlinds = !isBc && bcRec ? " " + fmtDelta(rec.mean_blinds, bcRec.mean_blinds, 2) : "";
  const dGe5 = !isBc && bcRec ? " " + fmtDelta((rec.ante_ge5_rate - bcRec.ante_ge5_rate) * 100, 0, 2, "pp") : "";
  const dGe8 = !isBc && bcRec ? " " + fmtDelta((rec.ante_ge8_rate - bcRec.ante_ge8_rate) * 100, 0, 2, "pp") : "";
  return `
    <div class="kpi-card">
      <div class="arm-row">
        <span class="arm-tag"><span class="dot" style="background:${color}"></span>${esc(title)}</span>
        <span class="step-tag">${esc(stepLabel)}</span>
      </div>
      <div class="kpi-metrics">
        <div class="km">
          <div class="k">平均通过盲注数</div>
          <div class="v">${rec.mean_blinds.toFixed(2)}</div>
          <div class="s">${isBc ? "基线锚点" : `相对 BC：${dBlinds || "—"}`}</div>
        </div>
        <div class="km">
          <div class="k">终局底注 ≥ 5</div>
          <div class="v">${fmtPct(rec.ante_ge5_rate, 1)}</div>
          <div class="s">${rec.ante_ge5_count}/${rec.n} · 95% ${fmtCI(rec.ante_ge5_ci, 1)}${dGe5}</div>
        </div>
        <div class="km">
          <div class="k">终局底注 ≥ 8</div>
          <div class="v">${fmtPct(rec.ante_ge8_rate, 2)}</div>
          <div class="s">${rec.ante_ge8_count}/${rec.n} · 95% ${fmtCI(rec.ante_ge8_ci, 2)}${dGe8}</div>
        </div>
        <div class="km">
          <div class="k">胜率（胜场/总局数）</div>
          <div class="v">${rec.wins}/${rec.n} (${fmtPct(rec.win_rate, 2)})</div>
          <div class="s">Wilson 95% ${fmtCI(rec.win_ci, 2)}</div>
        </div>
      </div>
    </div>
  `;
}

function renderDevKpis() {
  const bc = DATA.dev.bc;
  const lastP = DATA.dev.plain.length ? DATA.dev.plain[DATA.dev.plain.length - 1] : null;
  const lastE = DATA.dev.explore.length ? DATA.dev.explore[DATA.dev.explore.length - 1] : null;
  el("dev-kpis").innerHTML = [
    renderKpiCard("原始 BC 基线（第 0 步）", COLORS.bc, bc, bc, "未找到 results/stage3/reference/baseline/eval_0100000/summary.json"),
    renderKpiCard("普通 PPO（最新检查点）", COLORS.plain, lastP, bc, "等待 plain/eval_0050000/summary.json 等检查点"),
    renderKpiCard("探索 PPO（最新检查点）", COLORS.explore, lastE, bc, "等待 explore/eval_0050000/summary.json 等检查点"),
  ].join("");
}

function niceTicks(minV, maxV, count = 5) {
  if (maxV <= minV) maxV = minV + 1;
  const span = maxV - minV;
  const rawStep = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
  const start = Math.floor(minV / step) * step;
  const end = Math.ceil(maxV / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6; v += step) {
    ticks.push(Number(v.toFixed(8)));
  }
  return { min: start, max: end, ticks };
}

function drawLineChart(containerId, cfg) {
  const wrap = el(containerId);
  const W = cfg.wide ? 960 : 540;
  const H = cfg.wide ? 275 : 265;
  const pad = { l: 58, r: 22, t: 18, b: 40 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const bc = DATA.dev.bc;
  const plainPts = STATE.visible.plain ? DATA.dev.plain : [];
  const explorePts = STATE.visible.explore ? DATA.dev.explore : [];
  const allObs = [...plainPts, ...explorePts];

  let xMax = 1_000_000;
  if (!STATE.xFull && allObs.length > 0) {
    const maxStep = Math.max(...allObs.map((d) => d.step));
    xMax = Math.max(100_000, Math.ceil((maxStep * 1.08) / 50_000) * 50_000);
  }

  const yVals = [];
  if (bc && STATE.visible.bc) {
    yVals.push(bc[cfg.key]);
    if (cfg.ciKey && STATE.showCI) yVals.push(bc[cfg.ciKey][0], bc[cfg.ciKey][1]);
  }
  for (const r of allObs) {
    yVals.push(r[cfg.key]);
    if (cfg.ciKey && STATE.showCI) yVals.push(r[cfg.ciKey][0], r[cfg.ciKey][1]);
  }

  let yMinRaw = cfg.zeroFloor ? 0 : (yVals.length ? Math.min(...yVals) : 0);
  let yMaxRaw = yVals.length ? Math.max(...yVals) : cfg.defaultMax;
  if (!cfg.zeroFloor && yVals.length) {
    const spread = Math.max(0.8, yMaxRaw - yMinRaw);
    yMinRaw = Math.max(0, yMinRaw - spread * 0.18);
    yMaxRaw = yMaxRaw + spread * 0.18;
  } else {
    yMaxRaw = Math.max(cfg.minCeiling, yMaxRaw * 1.15);
    if (cfg.isPct) yMaxRaw = Math.min(1.0, yMaxRaw);
  }
  const yScale = niceTicks(yMinRaw, yMaxRaw, 5);
  const yMin = cfg.zeroFloor ? 0 : yScale.min;
  const yMax = Math.max(yScale.max, yMin + 1e-6);

  const sx = (step) => pad.l + (step / xMax) * pw;
  const sy = (val) => pad.t + ph - ((val - yMin) / (yMax - yMin)) * ph;

  const xStepTick = xMax <= 200_000 ? 50_000 : xMax <= 500_000 ? 100_000 : 200_000;
  const xTicks = [];
  for (let s = 0; s <= xMax; s += xStepTick) xTicks.push(s);
  if (xTicks[xTicks.length - 1] !== xMax) xTicks.push(xMax);

  const parts = [];
  parts.push(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(cfg.label)}">`);

  // Grid lines & Y axis labels
  for (const tv of yScale.ticks) {
    if (tv < yMin - 1e-9 || tv > yMax + 1e-9) continue;
    const y = sy(tv);
    const lbl = cfg.isPct ? (tv * 100).toFixed(yMax < 0.05 ? 1 : 0) + "%" : tv.toFixed(tv % 1 === 0 ? 0 : 1);
    parts.push(`<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="#e6ebf2" stroke-width="1"/>`);
    parts.push(`<text x="${pad.l - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${esc(lbl)}</text>`);
  }

  // X grid & ticks
  for (const s of xTicks) {
    const x = sx(s);
    parts.push(`<line x1="${x.toFixed(1)}" y1="${pad.t}" x2="${x.toFixed(1)}" y2="${pad.t + ph}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${x.toFixed(1)}" y="${H - 16}" text-anchor="middle" font-size="11" fill="#64748b">${s === 0 ? "0" : (s / 10000).toFixed(0) + "万"}</text>`);
  }
  parts.push(`<line x1="${pad.l}" y1="${pad.t + ph}" x2="${W - pad.r}" y2="${pad.t + ph}" stroke="#cbd5e1" stroke-width="1.2"/>`);
  parts.push(`<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#cbd5e1" stroke-width="1.2"/>`);
  parts.push(`<text x="${(pad.l + W - pad.r) / 2}" y="${H - 2}" text-anchor="middle" font-size="11" fill="#8592a2">训练步数（仅计商店与卡包选择）</text>`);

  // BC horizontal dashed reference line
  if (bc && STATE.visible.bc) {
    const ybc = sy(bc[cfg.key]);
    parts.push(`<line x1="${pad.l}" y1="${ybc.toFixed(1)}" x2="${W - pad.r}" y2="${ybc.toFixed(1)}" stroke="${COLORS.bc}" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.8"/>`);
    const tagTxt = cfg.isPct ? `BC ${fmtPct(bc[cfg.key], cfg.digits)}` : `BC ${bc[cfg.key].toFixed(2)}`;
    parts.push(`<text x="${W - pad.r - 4}" y="${Math.max(pad.t + 11, ybc - 5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="${COLORS.bc}" font-weight="600">${esc(tagTxt)}</text>`);
  }

  // Arm series lines & connectors from step 0 BC
  const armConfigs = [
    { arm: "plain", pts: plainPts, color: COLORS.plain, offset: -3 },
    { arm: "explore", pts: explorePts, color: COLORS.explore, offset: 3 },
  ];

  for (const ac of armConfigs) {
    if (!ac.pts.length) continue;
    if (bc) {
      parts.push(
        `<line x1="${sx(0).toFixed(1)}" y1="${sy(bc[cfg.key]).toFixed(1)}" x2="${sx(ac.pts[0].step).toFixed(1)}" y2="${sy(ac.pts[0][cfg.key]).toFixed(1)}" stroke="${ac.color}" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.55"/>`
      );
    }
    if (ac.pts.length > 1) {
      const d = ac.pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.step).toFixed(1)},${sy(p[cfg.key]).toFixed(1)}`).join(" ");
      parts.push(`<path d="${d}" fill="none" stroke="${ac.color}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>`);
    }
  }

  // Wilson 95% CI error bars
  if (cfg.ciKey && STATE.showCI) {
    const drawErr = (x, ci, color) => {
      const y1 = sy(ci[0]);
      const y2 = sy(ci[1]);
      parts.push(`<line x1="${x.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color}" stroke-width="1.4" opacity="0.72"/>`);
      parts.push(`<line x1="${(x - 3.5).toFixed(1)}" y1="${y1.toFixed(1)}" x2="${(x + 3.5).toFixed(1)}" y2="${y1.toFixed(1)}" stroke="${color}" stroke-width="1.4" opacity="0.72"/>`);
      parts.push(`<line x1="${(x - 3.5).toFixed(1)}" y1="${y2.toFixed(1)}" x2="${(x + 3.5).toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color}" stroke-width="1.4" opacity="0.72"/>`);
    };
    if (bc && STATE.visible.bc) drawErr(sx(0), bc[cfg.ciKey], COLORS.bc);
    for (const ac of armConfigs) {
      for (const p of ac.pts) drawErr(sx(p.step) + ac.offset, p[cfg.ciKey], ac.color);
    }
  }

  // Data points (interactive hover targets)
  const hitPoints = [];
  if (bc && STATE.visible.bc) {
    const x = sx(0), y = sy(bc[cfg.key]);
    parts.push(`<rect x="${(x - 4.5).toFixed(1)}" y="${(y - 4.5).toFixed(1)}" width="9" height="9" rx="1.5" fill="#fff" stroke="${COLORS.bc}" stroke-width="2.2"/>`);
    hitPoints.push({ x, y, rec: bc, color: COLORS.bc });
  }
  for (const ac of armConfigs) {
    for (const p of ac.pts) {
      const x = sx(p.step), y = sy(p[cfg.key]);
      parts.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.2" fill="#fff" stroke="${ac.color}" stroke-width="2.2"/>`);
      hitPoints.push({ x, y, rec: p, color: ac.color });
    }
  }

  const totalActualObs = DATA.dev.plain.length + DATA.dev.explore.length;
  if (allObs.length === 0) {
    const emptyMsg = totalActualObs === 0
      ? "尚无已完成的 RL 检查点，当前仅显示第 0 步 BC 基线"
      : "已隐藏全部 RL 曲线，可点击上方按钮重新显示";
    parts.push(`<rect x="${pad.l + pw * 0.22}" y="${pad.t + ph * 0.36}" width="${pw * 0.56}" height="34" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="4 3"/>`);
    parts.push(`<text x="${pad.l + pw * 0.5}" y="${pad.t + ph * 0.36 + 21}" text-anchor="middle" font-size="12" fill="#64748b">${emptyMsg}</text>`);
  }

  hitPoints.forEach((hp, idx) => {
    parts.push(`<circle cx="${hp.x.toFixed(1)}" cy="${hp.y.toFixed(1)}" r="12" fill="transparent" class="pt-hit" data-idx="${idx}" style="cursor:pointer"/>`);
  });

  parts.push("</svg>");
  wrap.innerHTML = parts.join("");

  wrap.querySelectorAll(".pt-hit").forEach((node) => {
    const hp = hitPoints[Number(node.dataset.idx)];
    const r = hp.rec;
    const dBlinds = bc && r !== bc ? `（相对 BC ${fmtDelta(r.mean_blinds, bc.mean_blinds, 2)}）` : "";
    const tipHtml = `
      <div class="tt-title"><span class="dot" style="background:${hp.color};margin-right:6px"></span>${esc(ARM_NAME[r.arm])} · 步数 ${esc(fmtStepFull(r.step))}</div>
      <div>评估局数：<b>${r.n}</b>（已校验 ${r.verified_count}/${r.n}，错 ${r.errors} / 截 ${r.truncations}）</div>
      <div>平均通过盲注：<b>${r.mean_blinds.toFixed(2)}</b> ${dBlinds}</div>
      <div>终局底注 ≥5：<b>${fmtPct(r.ante_ge5_rate, 2)}</b>（${r.ante_ge5_count}/${r.n}，95% ${fmtCI(r.ante_ge5_ci, 1)}）</div>
      <div>终局底注 ≥8：<b>${fmtPct(r.ante_ge8_rate, 2)}</b>（${r.ante_ge8_count}/${r.n}，95% ${fmtCI(r.ante_ge8_ci, 2)}）</div>
      <div>胜率：<b>${r.wins}/${r.n} (${fmtPct(r.win_rate, 2)})</b>（Wilson 95% ${fmtCI(r.win_ci, 2)}）</div>
    `;
    node.addEventListener("mousemove", (e) => showTip(e, tipHtml));
    node.addEventListener("mouseleave", hideTip);
  });
}

function renderAllDevCharts() {
  drawLineChart("chart-blinds", {
    key: "mean_blinds",
    ciKey: null,
    isPct: false,
    zeroFloor: false,
    defaultMax: 12,
    minCeiling: 10,
    digits: 2,
    wide: true,
    label: "平均通过盲注数",
  });
  drawLineChart("chart-ge5", {
    key: "ante_ge5_rate",
    ciKey: "ante_ge5_ci",
    isPct: true,
    zeroFloor: true,
    defaultMax: 0.25,
    minCeiling: 0.15,
    digits: 1,
    wide: false,
    label: "终局底注 ≥ 5 比例",
  });
  drawLineChart("chart-ge8", {
    key: "ante_ge8_rate",
    ciKey: "ante_ge8_ci",
    isPct: true,
    zeroFloor: true,
    defaultMax: 0.08,
    minCeiling: 0.05,
    digits: 2,
    wide: false,
    label: "终局底注 ≥ 8 比例",
  });
  drawLineChart("chart-win", {
    key: "win_rate",
    ciKey: "win_ci",
    isPct: true,
    zeroFloor: true,
    defaultMax: 0.05,
    minCeiling: 0.03,
    digits: 2,
    wide: true,
    label: "胜率",
  });
}

function drawAnteHistogram(containerId, items) {
  const wrap = el(containerId);
  const valid = items.filter((x) => x.rec);
  if (!valid.length) {
    wrap.innerHTML = `<div class="empty-box">暂无可用的终局底注分布数据</div>`;
    return;
  }
  const W = 540, H = 240;
  const pad = { l: 46, r: 16, t: 28, b: 36 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  let maxRate = 0.1;
  for (const it of valid) {
    for (let a = 1; a <= 9; a++) {
      const rate = it.rec.n > 0 ? (it.rec.ante_histogram[String(a)] || 0) / it.rec.n : 0;
      if (rate > maxRate) maxRate = rate;
    }
  }
  const yScale = niceTicks(0, Math.min(1, maxRate * 1.15), 4);
  const yMax = Math.max(yScale.max, 0.1);
  const sy = (v) => pad.t + ph - (v / yMax) * ph;

  const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="终局底注分布">`];
  // Legend
  let lx = pad.l;
  for (const it of valid) {
    parts.push(`<rect x="${lx.toFixed(1)}" y="7" width="10" height="10" rx="2" fill="${it.color}"/>`);
    parts.push(`<text x="${(lx + 14).toFixed(1)}" y="16" font-size="11" fill="#334155">${esc(it.label)}</text>`);
    lx += estTextW(it.label) + 28;
  }
  for (const tv of yScale.ticks) {
    if (tv > yMax + 1e-9) continue;
    const y = sy(tv);
    parts.push(`<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="#e6ebf2" stroke-width="1"/>`);
    parts.push(`<text x="${pad.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#64748b">${(tv * 100).toFixed(0)}%</text>`);
  }
  parts.push(`<line x1="${pad.l}" y1="${pad.t + ph}" x2="${W - pad.r}" y2="${pad.t + ph}" stroke="#cbd5e1" stroke-width="1.2"/>`);

  const groupW = pw / 9;
  const barW = Math.min(16, (groupW - 10) / valid.length);
  const tips = [];

  for (let a = 1; a <= 9; a++) {
    const gx = pad.l + (a - 1) * groupW;
    const totalW = barW * valid.length + (valid.length - 1) * 2;
    const startX = gx + (groupW - totalW) / 2;
    const lbl = a === 9 ? "9(胜)" : String(a);
    parts.push(`<text x="${(gx + groupW / 2).toFixed(1)}" y="${H - 14}" text-anchor="middle" font-size="11" fill="${a >= 5 ? "#1e293b" : "#64748b"}" font-weight="${a === 9 ? "700" : "400"}">${lbl}</text>`);

    valid.forEach((it, idx) => {
      const cnt = it.rec.ante_histogram[String(a)] || 0;
      const rate = it.rec.n > 0 ? cnt / it.rec.n : 0;
      const bx = startX + idx * (barW + 2);
      const by = sy(rate);
      const bh = Math.max(0, pad.t + ph - by);
      const tidx = tips.length;
      tips.push({ label: it.label, color: it.color, ante: a, cnt, n: it.rec.n, rate });
      parts.push(`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${it.color}" opacity="0.88" class="hist-bar" data-idx="${tidx}" style="cursor:pointer"/>`);
    });
  }
  parts.push("</svg>");
  wrap.innerHTML = parts.join("");

  wrap.querySelectorAll(".hist-bar").forEach((node) => {
    const t = tips[Number(node.dataset.idx)];
    const anteTxt = t.ante === 9 ? "底注 9（通关获胜）" : `终局底注 ${t.ante}`;
    const tipHtml = `
      <div class="tt-title"><span class="dot" style="background:${t.color};margin-right:6px"></span>${esc(t.label)}</div>
      <div>${anteTxt}：<b>${t.cnt}/${t.n} (${fmtPct(t.rate, 2)})</b></div>
    `;
    node.addEventListener("mousemove", (e) => showTip(e, tipHtml));
    node.addEventListener("mouseleave", hideTip);
  });
}

function setupDevHistSelector() {
  const sel = el("dev-hist-select");
  const steps = Array.from(new Set([
    ...DATA.dev.plain.map((r) => r.step),
    ...DATA.dev.explore.map((r) => r.step),
  ])).sort((a, b) => a - b);

  const opts = [`<option value="latest">各分支最新检查点 vs BC</option>`];
  for (const s of steps) {
    opts.push(`<option value="${s}">第 ${fmtStepFull(s)} 步（${fmtStep(s)}）vs BC</option>`);
  }
  sel.innerHTML = opts.join("");
  sel.value = STATE.histMode;
  sel.onchange = () => {
    STATE.histMode = sel.value;
    renderDevHistogram();
  };
}

function renderDevHistogram() {
  const bc = DATA.dev.bc;
  let recP = null, recE = null;
  if (STATE.histMode === "latest") {
    recP = DATA.dev.plain.length ? DATA.dev.plain[DATA.dev.plain.length - 1] : null;
    recE = DATA.dev.explore.length ? DATA.dev.explore[DATA.dev.explore.length - 1] : null;
  } else {
    const s = Number(STATE.histMode);
    recP = DATA.dev.plain.find((r) => r.step === s) || null;
    recE = DATA.dev.explore.find((r) => r.step === s) || null;
  }
  drawAnteHistogram("chart-dev-hist", [
    { label: "BC 基线(0)", color: COLORS.bc, rec: bc },
    { label: recP ? `普通 PPO(${fmtStep(recP.step)})` : "普通 PPO", color: COLORS.plain, rec: recP },
    { label: recE ? `探索 PPO(${fmtStep(recE.step)})` : "探索 PPO", color: COLORS.explore, rec: recE },
  ]);
}

function integrityCell(r) {
  const ok = r.verified_count === r.n && r.errors === 0 && r.truncations === 0;
  const cls = ok ? "badge-ok" : "badge-bad";
  return `<span class="${cls}">${r.verified_count}/${r.n} · 错${r.errors} · 截${r.truncations}</span>`;
}

function renderDevTable() {
  const bc = DATA.dev.bc;
  let rows = [];
  if (bc) rows.push(bc);
  if (STATE.filter === "all") {
    rows = rows.concat(DATA.dev.plain, DATA.dev.explore);
  } else if (STATE.filter === "plain") {
    rows = rows.concat(DATA.dev.plain);
  } else if (STATE.filter === "explore") {
    rows = rows.concat(DATA.dev.explore);
  } else if (STATE.filter === "latest") {
    if (DATA.dev.plain.length) rows.push(DATA.dev.plain[DATA.dev.plain.length - 1]);
    if (DATA.dev.explore.length) rows.push(DATA.dev.explore[DATA.dev.explore.length - 1]);
  }

  const col = STATE.sortCol;
  const dir = STATE.sortAsc ? 1 : -1;
  rows.sort((a, b) => {
    if (col === "arm") return (ARM_ORDER[a.arm] - ARM_ORDER[b.arm]) * dir || (a.step - b.step);
    const va = a[col] ?? -1, vb = b[col] ?? -1;
    return (va - vb) * dir || (ARM_ORDER[a.arm] - ARM_ORDER[b.arm]);
  });

  const tbody = el("dev-table").querySelector("tbody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:18px">暂无已观测的开发集评估记录</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((r) => {
    const isBc = r.arm === "bc";
    const dBlinds = !isBc && bc ? ` (${fmtDelta(r.mean_blinds, bc.mean_blinds, 2)})` : "";
    return `
      <tr class="${isBc ? "row-bc" : ""}">
        <td class="left"><span class="dot" style="background:${COLORS[r.arm]};margin-right:6px"></span>${esc(ARM_NAME[r.arm])}</td>
        <td>${esc(fmtStepFull(r.step))}</td>
        <td>${r.n}</td>
        <td><b>${r.mean_blinds.toFixed(2)}</b>${dBlinds}</td>
        <td><b>${fmtPct(r.ante_ge5_rate, 2)}</b> (${r.ante_ge5_count}/${r.n}) · ${fmtCI(r.ante_ge5_ci, 1)}</td>
        <td><b>${fmtPct(r.ante_ge8_rate, 2)}</b> (${r.ante_ge8_count}/${r.n}) · ${fmtCI(r.ante_ge8_ci, 2)}</td>
        <td><b>${r.wins}/${r.n} (${fmtPct(r.win_rate, 2)})</b> · ${fmtCI(r.win_ci, 2)}</td>
        <td>${integrityCell(r)}</td>
      </tr>
    `;
  }).join("");
}

function renderPanelSection() {
  const p = DATA.panel;
  el("panel-kpis").innerHTML = [
    renderKpiCard("原始 BC 面板基线（1000 局）", COLORS.bc, p.bc, p.bc, "未找到 results/stage3/reference/baseline/panel/summary.json"),
    renderKpiCard("普通 PPO 最终模型（1000 局复测）", COLORS.plain, p.plain, p.bc, "尚未生成 plain/panel/summary.json"),
    renderKpiCard("探索 PPO 最终模型（1000 局复测）", COLORS.explore, p.explore, p.bc, "尚未生成 explore/panel/summary.json"),
  ].join("");

  const doneCount = [p.bc, p.plain, p.explore].filter(Boolean).length;
  el("panel-status-note").textContent = `已加载 ${doneCount} / 3 份最终 1000 局面板结果`;

  // Grouped comparison SVG (mean_blinds on left sub-panel, 3 rates with Wilson CI on right sub-panel)
  const wrap = el("chart-panel-bars");
  const arms = [
    { key: "bc", label: "BC", full: PANEL_NAME.bc, color: COLORS.bc, rec: p.bc },
    { key: "plain", label: "普通", full: PANEL_NAME.plain, color: COLORS.plain, rec: p.plain },
    { key: "explore", label: "探索", full: PANEL_NAME.explore, color: COLORS.explore, rec: p.explore },
  ];
  const present = arms.filter((a) => a.rec);
  if (!present.length) {
    wrap.innerHTML = `<div class="empty-box">暂无最终 1000 局面板数据</div>`;
  } else {
    const W = 540, H = 240;
    const top = 30, bot = 36, ph = H - top - bot;
    const leftX = 44, leftW = 135;
    const rightX = 228, rightW = 296;
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="最终面板核心指标对比">`];

    // Legend
    let lx = leftX;
    for (const a of arms) {
      const op = a.rec ? 1 : 0.35;
      const lbl = a.label + (a.rec ? "" : "(待测)");
      parts.push(`<rect x="${lx.toFixed(1)}" y="7" width="10" height="10" rx="2" fill="${a.color}" opacity="${op}"/>`);
      parts.push(`<text x="${(lx + 14).toFixed(1)}" y="16" font-size="11" fill="#334155" opacity="${op}">${esc(lbl)}</text>`);
      lx += estTextW(lbl) + 28;
    }

    // Left sub-chart: Mean Blinds
    const maxB = Math.max(10, ...present.map((a) => a.rec.mean_blinds * 1.2));
    const bScale = niceTicks(0, maxB, 4);
    const syB = (v) => top + ph - (v / bScale.max) * ph;
    for (const tv of bScale.ticks) {
      const y = syB(tv);
      parts.push(`<line x1="${leftX}" y1="${y.toFixed(1)}" x2="${leftX + leftW}" y2="${y.toFixed(1)}" stroke="#e6ebf2"/>`);
      parts.push(`<text x="${leftX - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#64748b">${tv.toFixed(0)}</text>`);
    }
    parts.push(`<line x1="${leftX}" y1="${top + ph}" x2="${leftX + leftW}" y2="${top + ph}" stroke="#cbd5e1"/>`);
    parts.push(`<text x="${leftX + leftW / 2}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#334155" font-weight="600">平均通过盲注数</text>`);

    const tips = [];
    const bw1 = 28;
    arms.forEach((a, i) => {
      const bx = leftX + 14 + i * 38;
      if (!a.rec) {
        parts.push(`<rect x="${bx}" y="${top + ph - 24}" width="${bw1}" height="24" rx="2" fill="none" stroke="#cbd5e1" stroke-dasharray="3 2"/>`);
        return;
      }
      const by = syB(a.rec.mean_blinds);
      const bh = top + ph - by;
      const tidx = tips.length;
      tips.push(`<div class="tt-title">${esc(a.full)}</div><div>平均通过盲注：<b>${a.rec.mean_blinds.toFixed(2)}</b>（n=${a.rec.n}）</div>`);
      parts.push(`<rect x="${bx}" y="${by.toFixed(1)}" width="${bw1}" height="${bh.toFixed(1)}" rx="3" fill="${a.color}" opacity="0.9" class="pbar" data-idx="${tidx}" style="cursor:pointer"/>`);
      parts.push(`<text x="${bx + bw1 / 2}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="10" fill="#334155" font-weight="600">${a.rec.mean_blinds.toFixed(2)}</text>`);
    });

    // Right sub-chart: Rates with Wilson 95% CI
    const rateMetrics = [
      { label: "底注 ≥5", key: "ante_ge5_rate", ciKey: "ante_ge5_ci", cntKey: "ante_ge5_count" },
      { label: "底注 ≥8", key: "ante_ge8_rate", ciKey: "ante_ge8_ci", cntKey: "ante_ge8_count" },
      { label: "胜率", key: "win_rate", ciKey: "win_ci", cntKey: "wins" },
    ];
    let maxR = 0.1;
    for (const a of present) {
      for (const m of rateMetrics) maxR = Math.max(maxR, a.rec[m.ciKey][1] * 1.15);
    }
    const rScale = niceTicks(0, Math.min(1, maxR), 4);
    const syR = (v) => top + ph - (v / rScale.max) * ph;
    for (const tv of rScale.ticks) {
      const y = syR(tv);
      parts.push(`<line x1="${rightX}" y1="${y.toFixed(1)}" x2="${rightX + rightW}" y2="${y.toFixed(1)}" stroke="#e6ebf2"/>`);
      parts.push(`<text x="${rightX - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#64748b">${(tv * 100).toFixed(rScale.max < 0.08 ? 1 : 0)}%</text>`);
    }
    parts.push(`<line x1="${rightX}" y1="${top + ph}" x2="${rightX + rightW}" y2="${top + ph}" stroke="#cbd5e1"/>`);

    const gw = rightW / 3;
    const bw2 = 20;
    rateMetrics.forEach((m, mi) => {
      const gx = rightX + mi * gw;
      parts.push(`<text x="${(gx + gw / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#334155" font-weight="600">${esc(m.label)}</text>`);
      const startX = gx + (gw - (bw2 * 3 + 8)) / 2;
      arms.forEach((a, ai) => {
        const bx = startX + ai * (bw2 + 4);
        if (!a.rec) {
          parts.push(`<rect x="${bx.toFixed(1)}" y="${top + ph - 18}" width="${bw2}" height="18" rx="2" fill="none" stroke="#cbd5e1" stroke-dasharray="3 2"/>`);
          return;
        }
        const val = a.rec[m.key];
        const ci = a.rec[m.ciKey];
        const cnt = a.rec[m.cntKey];
        const by = syR(val);
        const bh = Math.max(1.5, top + ph - by);
        const tidx = tips.length;
        tips.push(`
          <div class="tt-title">${esc(a.full)} · ${esc(m.label)}</div>
          <div>实测：<b>${cnt}/${a.rec.n} (${fmtPct(val, 2)})</b></div>
          <div>Wilson 95% 区间：<b>${fmtCI(ci, 2)}</b></div>
        `);
        parts.push(`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw2}" height="${bh.toFixed(1)}" rx="2" fill="${a.color}" opacity="0.88" class="pbar" data-idx="${tidx}" style="cursor:pointer"/>`);
        const cx = bx + bw2 / 2;
        const yLo = syR(ci[0]), yHi = syR(ci[1]);
        parts.push(`<line x1="${cx.toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="#0f172a" stroke-width="1.3" opacity="0.75"/>`);
        parts.push(`<line x1="${(cx - 3).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + 3).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="#0f172a" stroke-width="1.3" opacity="0.75"/>`);
      });
    });

    parts.push("</svg>");
    wrap.innerHTML = parts.join("");
    wrap.querySelectorAll(".pbar").forEach((node) => {
      const tipHtml = tips[Number(node.dataset.idx)];
      node.addEventListener("mousemove", (e) => showTip(e, tipHtml));
      node.addEventListener("mouseleave", hideTip);
    });
  }

  // Final panel Ante 1..9 histogram
  drawAnteHistogram("chart-panel-hist", [
    { label: "BC 面板", color: COLORS.bc, rec: p.bc },
    { label: "普通 PPO", color: COLORS.plain, rec: p.plain },
    { label: "探索 PPO", color: COLORS.explore, rec: p.explore },
  ]);

  // Final panel table
  const tbody = el("panel-table").querySelector("tbody");
  tbody.innerHTML = arms.map((a) => {
    const r = a.rec;
    if (!r) {
      return `
        <tr>
          <td class="left"><span class="dot" style="background:${a.color};margin-right:6px"></span>${esc(a.full)}</td>
          <td><span class="badge-miss">尚未生成</span></td>
          <td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>
        </tr>
      `;
    }
    const isBc = a.key === "bc";
    const dBlinds = !isBc && p.bc ? ` (${fmtDelta(r.mean_blinds, p.bc.mean_blinds, 2)})` : "";
    return `
      <tr class="${isBc ? "row-bc" : ""}">
        <td class="left"><span class="dot" style="background:${a.color};margin-right:6px"></span>${esc(a.full)}</td>
        <td><span class="badge-ok">已观测</span></td>
        <td>${r.n}</td>
        <td><b>${r.mean_blinds.toFixed(2)}</b>${dBlinds}</td>
        <td><b>${fmtPct(r.ante_ge5_rate, 2)}</b> (${r.ante_ge5_count}/${r.n}) · ${fmtCI(r.ante_ge5_ci, 1)}</td>
        <td><b>${fmtPct(r.ante_ge8_rate, 2)}</b> (${r.ante_ge8_count}/${r.n}) · ${fmtCI(r.ante_ge8_ci, 2)}</td>
        <td><b>${r.wins}/${r.n} (${fmtPct(r.win_rate, 2)})</b> · ${fmtCI(r.win_ci, 2)}</td>
        <td>${integrityCell(r)}</td>
      </tr>
    `;
  }).join("");
}

function renderFooter() {
  const loaded = [];
  if (DATA.dev.bc) loaded.push(DATA.dev.bc.path);
  DATA.dev.plain.forEach((r) => loaded.push(r.path));
  DATA.dev.explore.forEach((r) => loaded.push(r.path));
  ["bc", "plain", "explore"].forEach((k) => {
    if (DATA.panel[k]) loaded.push(DATA.panel[k].path);
  });

  el("footer").innerHTML = `
    <div>统计口径：胜率与终局底注门槛均采用双侧 95% Wilson 得分区间（z = 1.96）；本报告为完全离线单文件 HTML，无任何外部资源依赖。</div>
    <details>
      <summary>已实际读取的数据文件清单（共 ${loaded.length} 个）</summary>
      <div style="margin-top:6px;line-height:1.7">${loaded.length ? loaded.map((p) => `<div><code>${esc(p)}</code></div>`).join("") : "（无）"}</div>
    </details>
  `;
}

function bindEvents() {
  el("btn-x-full").onclick = () => {
    STATE.xFull = true;
    el("btn-x-full").classList.add("active");
    el("btn-x-zoom").classList.remove("active");
    renderAllDevCharts();
  };
  el("btn-x-zoom").onclick = () => {
    STATE.xFull = false;
    el("btn-x-zoom").classList.add("active");
    el("btn-x-full").classList.remove("active");
    renderAllDevCharts();
  };
  el("btn-ci").onclick = () => {
    STATE.showCI = !STATE.showCI;
    el("btn-ci").classList.toggle("active", STATE.showCI);
    renderAllDevCharts();
  };
  [["bc", "btn-ser-bc"], ["plain", "btn-ser-plain"], ["explore", "btn-ser-explore"]].forEach(([k, id]) => {
    el(id).onclick = () => {
      STATE.visible[k] = !STATE.visible[k];
      el(id).classList.toggle("off", !STATE.visible[k]);
      renderAllDevCharts();
    };
  });

  document.querySelectorAll("[data-filter]").forEach((btn) => {
    btn.onclick = () => {
      STATE.filter = btn.dataset.filter;
      document.querySelectorAll("[data-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      renderDevTable();
    };
  });

  el("dev-table").querySelectorAll("th.sortable").forEach((th) => {
    th.onclick = () => {
      const col = th.dataset.col;
      if (STATE.sortCol === col) STATE.sortAsc = !STATE.sortAsc;
      else { STATE.sortCol = col; STATE.sortAsc = col === "step" || col === "arm"; }
      renderDevTable();
    };
  });
}

renderHeaderAndObs();
renderDevKpis();
renderAllDevCharts();
setupDevHistSelector();
renderDevHistogram();
renderDevTable();
renderPanelSection();
renderFooter();
bindEvents();
</script>
</body>
</html>
"""


def render_paired_milestone_section(root: Path) -> str:
    """Render static paired 1,000-seed milestone bottleneck table between dev and final panel."""
    specs = (
        ("bc", "原始 BC 基线", "var(--bc)", 0, root / "reference" / "baseline" / "panel" / "summary.json"),
        ("plain", "普通 PPO", "var(--plain)", 100_000, root / "plain" / "panel_0100000" / "summary.json"),
        ("explore", "探索 PPO", "var(--explore)", 100_000, root / "explore" / "panel_0100000" / "summary.json"),
        ("plain", "普通 PPO", "var(--plain)", 500_000, root / "plain" / "panel_0500000" / "summary.json"),
        ("explore", "探索 PPO", "var(--explore)", 500_000, root / "explore" / "panel_0500000" / "summary.json"),
        ("plain", "普通 PPO", "var(--plain)", 1_000_000, root / "plain" / "panel" / "summary.json"),
        ("explore", "探索 PPO", "var(--explore)", 1_000_000, root / "explore" / "panel" / "summary.json"),
    )
    rows: list[str] = []
    for arm, label, color, step, path in specs:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            hist = {int(k): int(v) for k, v in raw["ante_histogram"].items()}
            mean_blinds = float(raw["mean_blinds"])
            wins = int(raw["wins"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        reach = [sum(v for k, v in hist.items() if k >= a) for a in (5, 6, 7, 8)]
        cls = ' class="row-bc"' if arm == "bc" else ""
        rows.append(
            f"<tr{cls}>"
            f'<td class="left"><span class="dot" style="background:{color};margin-right:6px"></span>{label}</td>'
            f"<td>{step:,}</td><td><b>{mean_blinds:.2f}</b></td>"
            + "".join(f"<td>{c}</td>" for c in reach)
            + f"<td><b>{wins}</b></td></tr>"
        )
    if not rows:
        return ""
    return (
        '<section class="block">\n'
        '    <div class="sec-head">\n'
        '      <h2>同一批 1,000 局的进步与瓶颈</h2>\n'
        '      <span class="hint">各行使用同一批 1,000 个种子。10 万和 50 万步的额外复测单列在此表，未计入页首局数。</span>\n'
        "    </div>\n"
        '    <div class="card"><div class="table-wrap"><table>\n'
        '      <thead><tr><th class="left">方法</th><th>训练步数</th><th>平均通过盲注</th>'
        "<th>到达底注 5</th><th>底注 6</th><th>底注 7</th><th>底注 8</th><th>通关</th></tr></thead>\n"
        f"      <tbody>{''.join(rows)}</tbody>\n"
        "    </table></div></div>\n"
        "  </section>"
    )


def render_html(data: dict[str, Any]) -> str:
    """Serialize report data safely into the self-contained Chinese HTML template."""
    safe_json = (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    milestone_html = render_paired_milestone_section(Path(data["root"]))
    return (
        HTML_TEMPLATE.replace("__PAIRED_MILESTONE_SECTION__", milestone_html)
        .replace("__REPORT_DATA_JSON__", safe_json)
    )


def write_atomic(out_path: Path, content: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def format_observation_summary(data: dict[str, Any], out_path: Path) -> str:
    c = data["counts"]
    p_steps = [r["step"] for r in data["dev"]["plain"]]
    e_steps = [r["step"] for r in data["dev"]["explore"]]
    p_range = f" ({p_steps[0]:,}..{p_steps[-1]:,})" if p_steps else ""
    e_range = f" ({e_steps[0]:,}..{e_steps[-1]:,})" if e_steps else ""
    lines = [
        f"[stage3.report] 已生成报告: {out_path}",
        f"  开发集观测: BC基线={c['dev_bc']}/1, plain={c['dev_plain']}/{c['expected_steps_per_arm']}{p_range}, "
        f"explore={c['dev_explore']}/{c['expected_steps_per_arm']}{e_range} (共 {c['dev_total_files']} 文件, {c['dev_total_games']} 局)",
        f"  最终面板观测(1000局): BC={c['panel_bc']}/1, plain={c['panel_plain']}/1, explore={c['panel_explore']}/1 "
        f"(共 {c['panel_total_files']}/3 文件, {c['panel_total_games']} 局)",
        f"  开发集及最终复测合计（含 BC）: {c['total_files']} 文件, {c['total_games']} 局 "
        f"(已校验={c['total_verified']}, errors={c['total_errors']}, truncations={c['total_truncations']})",
    ]
    for w in data["warnings"]:
        lines.append(f"  [告警] {w}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m stage3.report",
        description="生成 Stage 3 强化学习中文离线 HTML 进度报告",
    )
    parser.add_argument(
        "--root",
        default="results/stage3",
        help="Stage 3 结果根目录（包含 plain/ 与 explore/，默认: results/stage3）",
    )
    parser.add_argument(
        "--out",
        default="results/stage3/progress.html",
        help="输出 HTML 文件路径（默认: results/stage3/progress.html）",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="原始第 0 步 BC 开发集基线 summary.json（默认: results/stage3/reference/baseline/eval_0100000/summary.json）",
    )
    parser.add_argument(
        "--panel-baseline",
        default=None,
        help="原始 BC 1000 局面板基线 summary.json（默认: results/stage3/reference/baseline/panel/summary.json）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = Path(args.root)
    out_path = Path(args.out)
    baseline_path = _resolve_default_path(args.baseline, "results/stage3/reference/baseline/eval_0100000/summary.json")
    panel_baseline_path = _resolve_default_path(
        args.panel_baseline, "results/stage3/reference/baseline/panel/summary.json"
    )

    data = collect_report_data(root, baseline_path, panel_baseline_path)
    html_text = render_html(data)
    write_atomic(out_path, html_text)
    print(format_observation_summary(data, out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
