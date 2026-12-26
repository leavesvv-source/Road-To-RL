#!/usr/bin/env python3
"""Generate 4 self-contained dark-slate Stage 7 HTML reports (stdlib only).

Usage:
    python -m stage7.report --root results/stage7 --out results/stage7/reports
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import html
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any

ARMS = ("s7a_base", "s7b_curr", "s7c_full", "s7d_combat")
ARM_LABELS = {"s7a_base": "A · Base", "s7b_curr": "B · Curr", "s7c_full": "C · Full", "s7d_combat": "D · Combat"}
CONTRASTS = (
    ("B-A", "Curriculum (B − A)", {"s7b_curr": 1, "s7a_base": -1}),
    ("D-A", "Combat (D − A)", {"s7d_combat": 1, "s7a_base": -1}),
    ("C-B", "Combat | Curr (C − B)", {"s7c_full": 1, "s7b_curr": -1}),
    ("C-D", "Curr | Combat (C − D)", {"s7c_full": 1, "s7d_combat": -1}),
    ("C-B-D+A", "Interaction (C − B − D + A)", {"s7c_full": 1, "s7b_curr": -1, "s7d_combat": -1, "s7a_base": 1}),
)
METRICS = (("blinds", "Mean Blinds", False), ("a6", "A6+", True), ("a8", "A8+", True), ("win", "Win Rate", True))
SHOP_ACTS = {"BuyCard", "SellCard", "RedeemVoucher", "OpenBooster", "PickPackCard", "Reroll", "UseConsumable", "NextRound", "SkipPack"}
RUN_RE = re.compile(r"^r(\d+)_(.+)$")
CSS = (
    ":root{color-scheme:dark;--bg:#0f172a;--card:#1e293b;--bd:#334155;--tx:#e2e8f0;--mu:#94a3b8;--cy:#38bdf8;--ok:#34d399;--wa:#fbbf24;--no:#f87171}"
    "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}"
    ".wrap{max-width:1360px;margin:0 auto;padding:20px 24px 56px}nav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:18px;padding-bottom:12px;border-bottom:1px solid var(--bd)}"
    "nav a{color:var(--mu);text-decoration:none;padding:6px 12px;border-radius:6px;border:1px solid var(--bd);background:var(--card)}nav a.on,nav a:hover{color:var(--tx);border-color:var(--cy)}"
    "h1{font-size:22px;margin:0 0 6px}h2{font-size:16px;margin:18px 0 10px;color:#f1f5f9}h3{font-size:14px;margin:12px 0 6px;color:var(--cy)}.meta{color:var(--mu);font-size:12px;margin-bottom:12px}"
    ".card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 16px;margin:14px 0;overflow-x:auto}"
    ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}.kpi{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px}"
    ".kpi b{display:block;font-size:20px;margin-top:2px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mu);font-size:12px}"
    "table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:6px 9px;border-bottom:1px solid var(--bd);text-align:left;white-space:nowrap}"
    "th{color:var(--mu);font-weight:600;background:rgba(15,23,42,.55)}tr:hover td{background:rgba(56,189,248,.05)}.num{text-align:right}"
    ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}.b{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid transparent}"
    ".ok{color:#a7f3d0;background:rgba(52,211,153,.14);border-color:rgba(52,211,153,.35)}.no{color:#fecaca;background:rgba(248,113,113,.13);border-color:rgba(248,113,113,.3)}"
    ".wa{color:#fde68a;background:rgba(251,191,36,.13);border-color:rgba(251,191,36,.32)}.in{color:#bae6fd;background:rgba(56,189,248,.13);border-color:rgba(56,189,248,.3)}"
    ".bar{display:inline-block;width:68px;height:7px;background:#0f172a;border-radius:4px;overflow:hidden;vertical-align:middle;margin-right:6px}.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--cy),var(--ok))}"
    ".sig-pos{color:var(--ok);font-weight:600}.sig-neg{color:var(--no);font-weight:600}.mu{color:var(--mu)}details{margin-top:8px}summary{cursor:pointer;color:var(--cy);font-size:12px}"
    "pre{background:#0b1120;border:1px solid var(--bd);border-radius:6px;padding:10px;overflow-x:auto;font-size:11px;max-height:320px;color:#cbd5e1}"
)

_esc = lambda x: html.escape("" if x is None else str(x), quote=True)
_pct = lambda v, d=2: "—" if v is None else f"{v * 100:.{d}f}%"
_fnum = lambda v, d=2: "—" if v is None else f"{v:.{d}f}"
_badge = lambda ok, lbl: f'<span class="b wa">{_esc(lbl)} ?</span>' if ok is None else f'<span class="b {"ok" if ok else "no"}">{_esc(lbl)} {"PASS" if ok else "FAIL"}</span>'
_is_win = lambda r: r.get("end_reason") == "won" or (bool(r.get("won")) and r.get("end_reason") != "lost")
_is_boss8 = lambda r: bool(r["boss8"]) if "boss8" in r else (_is_win(r) or (int(r.get("ante") or 0) >= 8 and (bool(r.get("g_won")) or int(r.get("blinds") or 0) >= 23)))


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    opener, rows = gzip.open if path.suffix == ".gz" else open, []
    try:
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if (s := line.strip()):
                    try:
                        if isinstance(obj := json.loads(s), dict):
                            rows.append(obj)
                    except ValueError:
                        pass
    except (OSError, EOFError):
        pass
    return rows


def _wilson95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z2 = 1.959963984540054 ** 2
    p, d = k / n, 1.0 + z2 / n
    c, m = (p + z2 / (2.0 * n)) / d, math.sqrt(z2 * (p * (1.0 - p) + z2 / (4.0 * n)) / n) / d
    return (max(0.0, c - m), min(1.0, c + m))


def _table(headers: list[str], rows: list[str], empty_msg: str) -> str:
    th = "".join(f'<th class="num">{_esc(h[1:])}</th>' if h.startswith(">") else f"<th>{_esc(h)}</th>" for h in headers)
    return f'<table><thead><tr>{th}</tr></thead><tbody>{"".join(rows) if rows else f"<tr><td colspan={len(headers)} class=mu>{_esc(empty_msg)}</td></tr>"}</tbody></table>'


def _page(title: str, active: str, body: str, subtitle: str) -> str:
    tabs = [("morning_summary.html", "Morning Summary"), ("ablation.html", "2×2 Ablation"), ("endgame.html", "Endgame Funnel"), ("replay.html", "Key Replays")]
    nav = "".join(f'<a href="{h}" class="{"on" if h == active else ""}">{lbl}</a>' for h, lbl in tabs)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{_esc(title)} · Stage 7</title><style>{CSS}</style></head><body><div class="wrap"><nav>{nav}</nav><h1>{_esc(title)}</h1><div class="meta">{_esc(subtitle)} · Generated {ts}</div>{body}</div></body></html>\n'


def _summarize_split(games: list[dict[str, Any]], summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if not games and not isinstance(summary, dict):
        return None
    s = summary or {}
    if games:
        n = len(games)
        wins = sum(1 for g in games if _is_win(g))
        a5, a6 = sum(1 for g in games if int(g.get("ante") or 0) >= 5), sum(1 for g in games if int(g.get("ante") or 0) >= 6)
        a7, a8 = sum(1 for g in games if int(g.get("ante") or 0) >= 7), sum(1 for g in games if int(g.get("ante") or 0) >= 8)
        b8 = sum(1 for g in games if _is_boss8(g))
        mb = sum(float(g.get("blinds") or 0) for g in games) / n
        bp = sum(1 for g in games if g.get("boss_passed") or _is_win(g)) if any("boss_passed" in g for g in games) else None
    else:
        n, wins = int(s.get("n") or 0), int(s.get("wins") or 0)
        hist = s.get("ante_histogram") if isinstance(s.get("ante_histogram"), dict) else {}
        reach = lambda t: int(s[f"reach_ante{t}_count"]) if f"reach_ante{t}_count" in s else (sum(int(v) for k, v in hist.items() if str(k).isdigit() and int(k) >= t) if hist else None)
        a5, a6, a7, a8 = reach(5), reach(6), reach(7), reach(8)
        b8 = int(s["boss8_count"]) if "boss8_count" in s else (int(s["reach_boss8_count"]) if "reach_boss8_count" in s else None)
        mb = float(s["mean_blinds"]) if s.get("mean_blinds") is not None else None
        bp = int(s["boss_pass_count"]) if "boss_pass_count" in s else None
    if n <= 0:
        return None
    w95 = s.get("wilson95")
    ci = (float(w95[0]), float(w95[1])) if isinstance(w95, list) and len(w95) == 2 else _wilson95(wins, n)
    cfg = s.get("config") if isinstance(s.get("config"), dict) else {}
    return {
        "n": n, "wins": wins, "win_rate": wins / n, "wilson95": ci, "mean_blinds": mb, "a5": a5, "a6": a6, "a7": a7, "a8": a8, "b8": b8, "boss_pass": bp,
        "a5_rate": a5 / n if a5 is not None else None, "a6_rate": a6 / n if a6 is not None else None,
        "a7_rate": a7 / n if a7 is not None else None, "a8_rate": a8 / n if a8 is not None else None,
        "step": cfg.get("step") or s.get("step"), "final_boss_pass_rate": s.get("final_boss_pass_rate"),
    }


def _discover_runs(root: Path) -> list[dict[str, Any]]:
    if not root.is_dir():
        return []
    runs = []
    for d in sorted(root.iterdir()):
        m = RUN_RE.match(d.name) if d.is_dir() and d.name not in {"phase0", "reports", "logs"} else None
        if not m or not any((d / f).exists() for f in ("train.jsonl", "panel", "panel_best", "late_eval")):
            continue
        p_g, pb_g = _load_jsonl(d / "panel" / "games.jsonl.gz"), _load_jsonl(d / "panel_best" / "games.jsonl.gz")
        p_s, pb_s, late = _load_json(d / "panel" / "summary.json"), _load_json(d / "panel_best" / "summary.json"), _load_json(d / "late_eval" / "summary.json")
        runs.append({
            "name": d.name, "seed": int(m.group(1)), "arm": m.group(2), "train": _load_jsonl(d / "train.jsonl"), "wins_log": _load_jsonl(d / "wins.jsonl"),
            "late_eval": late if isinstance(late, dict) else None, "panel_games": p_g, "panel_best_games": pb_g,
            "panel": _summarize_split(p_g, p_s if isinstance(p_s, dict) else None), "panel_best": _summarize_split(pb_g, pb_s if isinstance(pb_s, dict) else None),
        })
    rank = {a: i for i, a in enumerate(ARMS)}
    return sorted(runs, key=lambda r: (r["seed"], rank.get(r["arm"], 99), r["arm"]))


def _game_vec(g: dict[str, Any]) -> tuple[float, float, float, float]:
    ante = int(g.get("ante") or 0)
    return (float(g.get("blinds") or 0.0), float(ante >= 6), float(ante >= 8), float(_is_win(g)))


def _paired_bootstrap(aligned: list[tuple[tuple[float, ...], ...]], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Exact paired seed-level bootstrap across all 5 contrasts x 4 metrics (resamples indices once per draw)."""
    n = len(aligned)
    if n == 0:
        return {}
    cols = [[row[ai][mi] for row in aligned] for ai in range(4) for mi in range(4)]
    rng, idx_pool, inv_n = random.Random(seed), range(n), 1.0 / n
    boot = {c: {m: [] for m, _, _ in METRICS} for c, _, _ in CONTRASTS}
    obs_means = [sum(c) * inv_n for c in cols]
    for _ in range(n_boot):
        idxs = rng.choices(idx_pool, k=n)
        means = [sum(map(col.__getitem__, idxs)) * inv_n for col in cols]
        for cid, _, w in CONTRASTS:
            for mi, (mkey, _, _) in enumerate(METRICS):
                boot[cid][mkey].append(sum(wt * means[ARMS.index(a) * 4 + mi] for a, wt in w.items()))
    lo_i, hi_i = max(0, int(math.floor(0.025 * (n_boot - 1)))), min(n_boot - 1, int(math.ceil(0.975 * (n_boot - 1))))
    return {
        cid: {
            mkey: {"n": n, "mean": round(sum(wt * obs_means[ARMS.index(a) * 4 + mi] for a, wt in w.items()), 6), "lo95": round((vs := sorted(boot[cid][mkey]))[lo_i], 6), "hi95": round(vs[hi_i], 6)}
            for mi, (mkey, _, _) in enumerate(METRICS)
        }
        for cid, _, w in CONTRASTS
    }


def _render_morning(runs: list[dict[str, Any]], ref: dict[str, Any] | None, sweep: Any, subtitle: str) -> str:
    n_f, n_b = sum(1 for r in runs if r["panel"]), sum(1 for r in runs if r["panel_best"])
    best_of = lambda k: max((r["panel"][k] for r in runs if r["panel"] and r["panel"][k] is not None), default=None)
    kpis = f'<div class="kpis"><div class="kpi"><span>Discovered Runs</span><b>{len(runs)}</b></div><div class="kpi"><span>Final@2M / Dev-Best</span><b>{n_f} / {n_b}</b></div><div class="kpi"><span>Best A6+ (≥18%)</span><b>{_pct(best_of("a6_rate"), 1)}</b></div><div class="kpi"><span>Best A8+ (≥4%)</span><b>{_pct(best_of("a8_rate"), 2)}</b></div><div class="kpi"><span>Best Win (≥1%)</span><b>{_pct(best_of("win_rate"), 2)}</b></div></div>'
    rows: list[str] = []

    def add_row(label: str, sd: str, arm: str, ev: str, st: dict[str, Any], muted: bool = False) -> None:
        a6_ok, a8_ok = (None if st["a6_rate"] is None else st["a6_rate"] >= 0.18), (None if st["a8_rate"] is None else st["a8_rate"] >= 0.04)
        ci = f'[{_pct(st["wilson95"][0], 2)}, {_pct(st["wilson95"][1], 2)}]'
        rows.append(
            f'<tr{" style=\"opacity:.8\"" if muted else ""}><td class="mono">{_esc(label)}</td><td>{_esc(sd)}</td><td>{_esc(arm)}</td><td>{_esc(ev)}</td>'
            f'<td class="num">{st["n"]}</td><td class="num">{_fnum(st["mean_blinds"], 2)}</td><td class="num">{_pct(st["a5_rate"], 1)}</td><td class="num">{_pct(st["a6_rate"], 1)}</td>'
            f'<td class="num">{_pct(st["a8_rate"], 2)}</td><td class="num">{st["b8"] if st["b8"] is not None else "—"}</td><td class="num">{st["wins"]}</td>'
            f'<td class="num">{_pct(st["win_rate"], 2)} <span class="mu mono">{ci}</span></td><td>{_badge(a6_ok, "A6")} {_badge(a8_ok, "A8")} {_badge(st["win_rate"] >= 0.01, "Win")}</td></tr>'
        )

    if ref:
        add_row("s6c_prog (ref)", "—", "Stage 6", "final@2M", ref, muted=True)
    for r in runs:
        for key, dflt in (("panel", "final@2M"), ("panel_best", "dev-best")):
            if st := r[key]:
                tag = f'{"final" if key == "panel" else "best"}@{st["step"] // 1000}k' if isinstance(st["step"], int) else dflt
                add_row(r["name"], f'r{r["seed"]}', ARM_LABELS.get(r["arm"], r["arm"]), tag, st)
    body = '<div class="card"><h2>Executive Summary (All Runs)</h2>' + _table(["Run", "Seed", "Arm", "Eval", ">N", ">Mean Blinds", ">A5+", ">A6+", ">A8+", ">Boss8", ">Wins", ">Win Rate (Wilson 95%)", "Thresholds"], rows, "No completed panel evaluations found yet.") + "</div>"
    if isinstance(sweep, dict):
        items = sweep.get("groups") if isinstance(sweep.get("groups"), dict) else sweep
        srows = []
        for k, v in items.items():
            if not isinstance(v, dict) or "n" not in v:
                continue
            n, w = int(v.get("n") or 0), int(v.get("wins") or 0)
            ci = v.get("wilson95") or list(_wilson95(w, n))
            norm = lambda x: x / n if isinstance(x, int) and not isinstance(x, bool) and n else (x if isinstance(x, float) else None)
            srows.append(
                f'<tr><td class="mono">{_esc(k)}</td><td class="num">{n}</td><td class="num">{_fnum(v.get("mean_blinds"), 2)}</td><td class="num">{_pct(norm(v.get("a5")), 1)}</td>'
                f'<td class="num">{_pct(norm(v.get("a6")), 1)}</td><td class="num">{_pct(norm(v.get("a8")), 2)}</td><td class="num">{w} ({_pct(v.get("win_rate", w / n if n else 0.0), 2)} <span class="mu mono">[{_pct(ci[0], 2)}, {_pct(ci[1], 2)}]</span>)</td>'
                f'<td class="num">{_fnum(v.get("rerolls_per_100"), 2)}</td><td class="num">{_fnum(v.get("mean_entropy"), 3)}</td></tr>'
            )
        if srows:
            body += '<div class="card"><h2>Phase 0 · G0–G4 Temperature Sweep</h2>' + _table(["Group", ">N", ">Mean Blinds", ">A5+", ">A6+", ">A8+", ">Wins / Rate (95% CI)", ">Rerolls/100", ">Entropy"], srows, "") + "</div>"
    trows = [
        f'<tr><td class="mono">{_esc(r["name"])}</td><td class="num">{l.get("training_steps", "—")}</td><td class="num">{l.get("episodes", "—")}</td><td class="num">{l.get("wins", "—")} ({len(r["wins_log"])} logged)</td>'
        f'<td class="num">{_fnum(l.get("mean_blinds"), 2)}</td><td class="num">{_fnum(l.get("a6_per_10k"), 1)}</td><td class="num">{_fnum(l.get("a8_per_10k"), 1)}</td><td class="num">{_fnum(l.get("boss8_per_10k"), 1)}</td>'
        f'<td class="num">{l.get("combat_steps", "—")}</td><td class="num">{l.get("combat_cons", "—")}</td><td class="num">{l.get("combat_reorders", "—")}</td><td class="num">{_fnum(l.get("shared_kl"), 4)}</td><td class="num">{_fnum(l.get("elapsed"), 0)}s</td></tr>'
        for r in runs if r["train"] and (l := r["train"][-1])
    ]
    if trows:
        body += '<div class="card"><h2>Training Snapshot (Latest Line)</h2>' + _table(["Run", ">Steps", ">Episodes", ">Wins", ">Mean Blinds", ">A6/10k", ">A8/10k", ">Boss8/10k", ">Combat", ">Cons", ">Reorders", ">Shared KL", ">Elapsed"], trows, "") + "</div>"
    return _page("Stage 7 · Morning Summary", "morning_summary.html", kpis + body, subtitle)


def _fmt_eff(e: dict[str, float], is_rate: bool) -> str:
    m, lo, hi = e["mean"], e["lo95"], e["hi95"]
    cls = "sig-pos" if lo > 0 else ("sig-neg" if hi < 0 else "")
    return f'<span class="{cls} mono">{f"{m * 100:+.2f}pp [{lo * 100:+.2f}, {hi * 100:+.2f}]" if is_rate else f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"}</span>'


def _render_ablation(runs: list[dict[str, Any]], n_boot: int, boot_seed: int, subtitle: str) -> tuple[str, dict[str, Any]]:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for r in runs:
        by_seed.setdefault(r["seed"], {})[r["arm"]] = r
    complete = sorted(s for s, m in by_seed.items() if all(a in m for a in ARMS))
    out: dict[str, Any] = {"resamples": n_boot, "boot_seed": boot_seed, "complete_seeds": complete, "panel": {}, "panel_best": {}}
    secs: list[str] = []
    for skey, gkey, label in (("panel", "panel_games", "Final@2M (panel)"), ("panel_best", "panel_best_games", "Dev-Selected Best (panel_best)")):
        pooled, s_cards, arm_means = [], [], [[[] for _ in range(4)] for _ in range(4)]
        for s in complete:
            maps = {a: {str(g["seed"]): _game_vec(g) for g in by_seed[s][a][gkey] if g.get("seed")} for a in ARMS}
            if not (common := sorted(set.intersection(*(set(maps[a]) for a in ARMS)))):
                continue
            aligned = [tuple(maps[a][gs] for a in ARMS) for gs in common]
            pooled.extend(aligned)
            out[skey][f"r{s}"] = res = _paired_bootstrap(aligned, n_boot, boot_seed)
            for ai in range(4):
                for mi in range(4):
                    arm_means[ai][mi].append(sum(row[ai][mi] for row in aligned) / len(aligned))
            crows = [f'<tr><td><b>{_esc(cl)}</b></td>' + "".join(f'<td class="num">{_fmt_eff(res[cid][mk], ir)}</td>' for mk, _, ir in METRICS) + "</tr>" for cid, cl, _ in CONTRASTS]
            s_cards.append(f'<div class="card"><h3>{label} · r{s} (n={len(common)} paired)</h3>' + _table(["Contrast", ">Mean Blinds", ">A6+", ">A8+", ">Win Rate"], crows, "") + "</div>")
        if pooled:
            out[skey]["pooled"] = pres = _paired_bootstrap(pooled, n_boot, boot_seed)
            prows = [f'<tr><td><b>{_esc(cl)}</b></td>' + "".join(f'<td class="num">{_fmt_eff(pres[cid][mk], ir)}</td>' for mk, _, ir in METRICS) + "</tr>" for cid, cl, _ in CONTRASTS]
            vrows = [
                f'<tr><td>{_esc(ARM_LABELS[a])}</td>' + "".join(f'<td class="num mono">{statistics.mean(vs) * (100 if ir else 1):.2f}{"%" if ir else ""} ± {(statistics.stdev(vs) if len(vs) > 1 else 0.0) * (100 if ir else 1):.2f}{"pp" if ir else ""}</td>' for (_, _, ir), vs in zip(METRICS, arm_means[ai])) + "</tr>"
                for ai, a in enumerate(ARMS)
            ]
            secs.extend([
                f'<div class="card"><h2>{label} · Pooled ({len(complete)} seeds, N={len(pooled)} paired)</h2>' + _table(["Contrast", ">Mean Blinds", ">A6+", ">A8+", ">Win Rate"], prows, "") + "</div>",
                f'<div class="card"><h3>{label} · Seed-to-Seed Variance (Mean ± SD)</h3>' + _table(["Arm", ">Mean Blinds", ">A6+", ">A8+", ">Win Rate"], vrows, "") + "</div>",
                *s_cards,
            ])
        else:
            secs.append(f'<div class="card"><h2>{label}</h2><p class="mu">No seed replicate has all 4 arms with games.jsonl.gz yet.</p></div>')
    note = f'<div class="card mu">Paired seed-level bootstrap: {n_boot:,} resamples, seed={boot_seed}. Colored entries have 95% CI strictly excluding 0. Also written to <span class="mono">ablation.json</span>.</div>'
    return _page("Stage 7 · 2×2 Ablation", "ablation.html", note + "".join(secs), subtitle), out


def _rate_cell(k: int | None, n: int | None) -> str:
    return '<td class="num mu">—</td>' if k is None or not n else f'<td class="num"><span class="bar"><i style="width:{min(100.0, k / n * 100):.1f}%"></i></span>{_pct(k / n, 1)} <span class="mu mono">({k}/{n})</span></td>'


def _svg_trend(rows: list[dict[str, Any]], keys: list[tuple[str, str, str]]) -> str:
    pts = [r for r in rows if any(isinstance(r.get(k), (int, float)) for k, _, _ in keys)]
    if len(pts) < 2:
        return ""
    w, h, pad = 540, 120, 16
    xs = [float(r.get("training_steps") or i) for i, r in enumerate(pts)]
    xmin, xspan = min(xs), (max(xs) - min(xs)) or 1.0
    ymax = max((float(r[k]) for r in pts for k, _, _ in keys if isinstance(r.get(k), (int, float))), default=1.0) or 1.0
    lines = [f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(cs)}"/>' for k, c, _ in keys if len(cs := [f"{pad + (x - xmin) / xspan * (w - 2 * pad):.1f},{h - pad - float(r[k]) / ymax * (h - 2 * pad):.1f}" for x, r in zip(xs, pts) if isinstance(r.get(k), (int, float))]) >= 2]
    leg = " ".join(f'<span style="color:{c}">● {_esc(lbl)}</span>' for _, c, lbl in keys)
    return f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:{w}px;height:{h}px;background:#0b1120;border:1px solid #334155;border-radius:6px">{"".join(lines)}</svg><div class="meta">{leg} (max={ymax:.1f})</div>'


def _render_endgame(runs: list[dict[str, Any]], cf: Any, subtitle: str) -> str:
    frows, crows, late_rows = [], [], []
    for r in runs:
        if st := (r["panel"] or r["panel_best"]):
            bp = _pct(st["final_boss_pass_rate"], 1) if st["final_boss_pass_rate"] is not None else (_pct(st["boss_pass"] / st["b8"], 1) if st["boss_pass"] is not None and st["b8"] else "—")
            frows.append(f'<tr><td class="mono">{_esc(r["name"])}</td>' + _rate_cell(st["a5"], st["n"]) + _rate_cell(st["a6"], st["a5"]) + _rate_cell(st["a7"], st["a6"]) + _rate_cell(st["a8"], st["a7"]) + _rate_cell(st["b8"], st["a8"]) + _rate_cell(st["wins"], st["a8"]) + f'<td class="num">{bp}</td></tr>')
        games, last = r["panel_games"] or r["panel_best_games"], r["train"][-1] if r["train"] else {}
        if games or last:
            crows.append(
                f'<tr><td class="mono">{_esc(r["name"])}</td><td class="num">{sum(int(g.get("consumable_count") or g.get("combat_cons") or 0) for g in games) if games else "—"}</td>'
                f'<td class="num">{sum(int(g.get("tarot_target_count") or 0) for g in games) if games else "—"}</td><td class="num">{sum(int(g.get("reorder_count") or 0) for g in games) if games else "—"}</td>'
                f'<td class="num">{_fnum(last.get("a6_per_10k"), 1)}</td><td class="num">{_fnum(last.get("a8_per_10k"), 1)}</td><td class="num">{_fnum(last.get("boss8_per_10k"), 1)}</td>'
                f'<td class="num">{last.get("combat_steps", "—")}</td><td class="num">{last.get("combat_cons", "—")}</td><td class="num">{last.get("combat_reorders", "—")}</td><td class="num">{last.get("normal_a1_wins", "—")} / {last.get("curr_wins", "—")}</td></tr>'
            )
        for bk, bv in ((r["late_eval"] or {}).get("by_bucket") or {}).items():
            if isinstance(bv, dict):
                late_rows.append(f'<tr><td class="mono">{_esc(r["name"])}</td><td class="mono">{_esc(bk)}</td><td class="num">{bv.get("n", "—")}</td><td class="num">{_pct(bv.get("advance_rate"), 1)}</td><td class="num">{_pct(bv.get("win_rate"), 2)}</td><td class="num">{_fnum(bv.get("mean_blinds"), 2)}</td></tr>')
    body = (
        '<div class="card"><h2>Conditional Survival Funnel</h2>' + _table(["Run", ">P(A5)", ">P(A6|A5)", ">P(A7|A6)", ">P(A8|A7)", ">P(Boss8|A8)", ">P(Win|A8)", ">Boss8 Pass"], frows, "No panel data available yet.") + "</div>"
        '<div class="card"><h2>Combat Actions &amp; Late-Game Density (per 10k shop steps)</h2>' + _table(["Run", ">Eval Cons", ">Eval Tarot", ">Eval Reord", ">A6/10k", ">A8/10k", ">Boss8/10k", ">Combat", ">Train Cons", ">Train Reord", ">Norm / Curr Wins"], crows, "No game or train.jsonl data available yet.") + "</div>"
    )
    if late_rows:
        body += '<div class="card"><h2>Frozen Late-Game Eval (late_eval)</h2>' + _table(["Run", "Bucket", ">N", ">Advance", ">Win Rate", ">Mean Blinds"], late_rows, "") + "</div>"
    if isinstance(cf, dict):
        items = cf.get("cells") if isinstance(cf.get("cells"), dict) else (cf.get("results") if isinstance(cf.get("results"), dict) else cf)
        cfrows = [f'<tr><td class="mono"><b>{_esc(k)}</b></td><td>{_esc(v.get("label") or v.get("info") or v.get("mode") or "—")}</td><td class="num">{v.get("n", "—")}</td><td class="num">{v.get("wins", "—")}</td><td class="num">{_pct(v.get("win_rate"), 1)}</td><td class="num">{_fnum(v.get("mean_blinds"), 2)}</td><td class="num">{_fnum(v.get("score_ratio"), 2)}</td></tr>' for k, v in items.items() if isinstance(v, dict) and str(k).startswith("CF-")]
        if cfrows:
            body += '<div class="card"><h2>Phase 0 · 15-Game A8 Counterfactual 2×2</h2>' + _table(["Cell", "Mode / Label", ">N", ">Wins", ">Win Rate", ">Mean Blinds", ">Score/Target"], cfrows, "") + "</div>"
    for r in runs:
        if len(r["train"]) >= 2 and any(x.get("a6_per_10k") is not None for x in r["train"]):
            body += f'<div class="card"><h3>{_esc(r["name"])} · Late-Game Training Density</h3>' + _svg_trend(r["train"], [("a6_per_10k", "#38bdf8", "A6/10k"), ("a8_per_10k", "#fbbf24", "A8/10k"), ("boss8_per_10k", "#34d399", "Boss8/10k")]) + "</div>"
    return _page("Stage 7 · Endgame Funnel", "endgame.html", body, subtitle)


def _compact_timeline(tape: Any) -> list[dict[str, Any]]:
    if not isinstance(tape, list):
        return []
    rounds, cur = [], {"round": 0, "blind": [], "shop": []}
    for ev in tape:
        act = ev[0] if isinstance(ev, list) and ev else str(ev)
        if act == "SelectBlind":
            if cur["blind"] or cur["shop"]:
                rounds.append(cur)
            cur = {"round": len(rounds) + 1, "blind": ["SelectBlind"], "shop": []}
        elif act in SHOP_ACTS:
            cur["shop"].append(ev if isinstance(ev, list) else act)
        else:
            cur["blind"].append(act if act in {"PlayHand", "Discard"} else ev)
    if cur["blind"] or cur["shop"]:
        rounds.append(cur)
    return rounds[-40:]


def _select_key_games(games: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    picks, wins, losses = [], [g for g in games if _is_win(g)], [g for g in games if not _is_win(g)]
    if wins:
        picks.append(("First Win", wins[0]))
        med = statistics.median(int(g.get("steps") or 0) for g in wins)
        if (rep := min(wins, key=lambda g: abs(int(g.get("steps") or 0) - med))) is not wins[0]:
            picks.append(("Representative Win", rep))
    if a8l := [g for g in losses if int(g.get("ante") or 0) >= 8]:
        picks.append(("Closest A8 Loss", max(a8l, key=lambda g: (int(g.get("blinds") or 0), float(g.get("final_score") or 0), -int(g.get("steps") or 0)))))
    if a6l := ([g for g in losses if int(g.get("ante") or 0) == 6] or [g for g in losses if int(g.get("ante") or 0) >= 6]):
        med_b = statistics.median(int(g.get("blinds") or 0) for g in a6l)
        picks.append(("Typical A6 Loss", min(a6l, key=lambda g: abs(int(g.get("blinds") or 0) - med_b))))
    return picks


def _render_replay(runs: list[dict[str, Any]], root: Path, subtitle: str) -> str:
    blocks, by_seed, prows = [], {}, []
    for r in runs:
        by_seed.setdefault(r["seed"], {})[r["arm"]] = r
    for s in sorted(by_seed):
        if "s7a_base" not in by_seed[s] or "s7c_full" not in by_seed[s]:
            continue
        ga = {str(g["seed"]): g for g in by_seed[s]["s7a_base"]["panel_games"] if g.get("seed")}
        gc = {str(g["seed"]): g for g in by_seed[s]["s7c_full"]["panel_games"] if g.get("seed")}
        for d, k, a, c in sorted(((int(gc[k].get("blinds") or 0) - int(ga[k].get("blinds") or 0), k, ga[k], gc[k]) for k in set(ga) & set(gc)), key=lambda x: (-x[0], x[1]))[:5]:
            if d > 0:
                prows.append(f'<tr><td>r{s}</td><td class="mono">{_esc(k)}</td><td class="num sig-pos">+{d}</td><td class="num">A{a.get("ante")} / B{a.get("blinds")}</td><td class="num">A{c.get("ante")} / B{c.get("blinds")} ({_esc(c.get("end_reason"))})</td><td class="mono">{_esc(str(c.get("final_state_hash") or "")[:12])}</td></tr>')
    if prows:
        blocks.append('<div class="card"><h2>Top Paired Seeds: C (Full) Beats A (Base)</h2>' + _table(["Rep", "Seed", ">Δ Blinds", ">A (Base)", ">C (Full)", "C Hash"], prows, "") + "</div>")
    for r in runs:
        for tag, g in _select_key_games(r["panel_games"] or r["panel_best_games"]):
            seed, h = str(g.get("seed") or "—"), str(g.get("final_state_hash") or "—")
            ver, st = g.get("verified") is True, (f'{g.get("final_score")} / {g.get("target_score")}' if g.get("final_score") is not None else "—")
            cmd = f".venv/bin/python -m stage4.replays --root {root}  # run={r['name']} seed={seed}"
            blocks.append(
                f'<div class="card"><h3>{_esc(tag)} · <span class="mono">{_esc(r["name"])}</span> · seed <span class="mono">{_esc(seed)}</span> '
                f'<span class="b {"ok" if ver else "wa"}">{"VERIFIED" if ver else "UNVERIFIED"}</span> <span class="b {"ok" if _is_win(g) else "in"}">{_esc(g.get("end_reason") or "—").upper()}</span></h3>'
                f'<div class="meta">Ante {g.get("ante", "—")} · Blinds {g.get("blinds", "—")} · Score/Target {st} · Steps {g.get("steps", "—")} '
                f'(shop {g.get("shop_decisions", "—")}, pack {g.get("pack_decisions", "—")}, play {g.get("play_count", "—")}, disc {g.get("discard_count", "—")}, reord {g.get("reorder_count", 0)}, tarot {g.get("tarot_target_count", 0)}) '
                f'· Hash <span class="mono" title="{_esc(h)}">{_esc(h[:12] + "…" if len(h) > 12 else h)}</span></div>'
                f'<div class="mono mu" style="font-size:11px">$ {_esc(cmd)}</div>'
                f'<details><summary>Turn-by-turn compact timeline JSON ({len(g.get("tape") or [])} raw actions)</summary><pre>{_esc(json.dumps(_compact_timeline(g.get("tape")), ensure_ascii=False))}</pre></details></div>'
            )
    if not blocks:
        blocks.append('<div class="card mu">No games.jsonl.gz files available yet for replay extraction.</div>')
    return _page("Stage 7 · Key Replays", "replay.html", "".join(blocks), subtitle)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate 4 self-contained Stage 7 HTML reports.")
    ap.add_argument("--root", type=Path, default=Path("results/stage7"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--stage6-ref", type=Path, default=Path("results/stage6/s6c_prog/panel/summary.json"))
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=42)
    args = ap.parse_args(argv)
    out_dir: Path = args.out or (args.root / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = f"root={args.root}"
    runs = _discover_runs(args.root)
    ref_raw = _load_json(args.stage6_ref)
    ref = _summarize_split([], ref_raw if isinstance(ref_raw, dict) else None)
    (out_dir / "morning_summary.html").write_text(_render_morning(runs, ref, _load_json(args.root / "phase0" / "temp_sweep.json"), sub), encoding="utf-8")
    ab_html, ab_json = _render_ablation(runs, args.resamples, args.boot_seed, sub)
    (out_dir / "ablation.html").write_text(ab_html, encoding="utf-8")
    (out_dir / "ablation.json").write_text(json.dumps(ab_json, indent=2) + "\n", encoding="utf-8")
    (out_dir / "endgame.html").write_text(_render_endgame(runs, _load_json(args.root / "phase0" / "counterfactual_a8.json"), sub), encoding="utf-8")
    (out_dir / "replay.html").write_text(_render_replay(runs, args.root, sub), encoding="utf-8")
    print(f"Wrote 4 HTML reports + ablation.json to {out_dir} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
