#!/usr/bin/env python3
"""Paired statistical analysis & verification for Stage 5 (S5-A/B/C/D vs Stage 4 build@1M)."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path("results/stage5")
MODES = ("s5a_cont", "s5b_blocks", "s5c_actions", "s5d_joint")
COLUMNS = ("blinds", "ante5", "ante6", "ante8", "win")
WILSON_Z = 1.959963984540054


def wilson95(wins: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    z2 = WILSON_Z * WILSON_Z
    d = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / d
    h = (WILSON_Z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / d
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def load_sample(p: Path, split: str) -> np.ndarray:
    seeds = json.loads((Path("results/stage2") / f"{split}_seeds.json").read_text())
    with gzip.open(p / "games.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert [r["seed"] for r in rows] == seeds, f"seed mismatch in {p}"
    assert all(r["verified"] and r["end_reason"] in ("won", "lost") and r["stake"] == 8 and r["back"] == "b_blue" for r in rows)
    a = np.array([[r["blinds"], r["ante"] >= 5, r["ante"] >= 6, r["ante"] >= 8, r["end_reason"] == "won"] for r in rows], float)
    sm = json.loads((p / "summary.json").read_text())
    assert abs(a[:, 0].mean() - sm["mean_blinds"]) < 1e-5 and sm["wins"] == int(a[:, -1].sum())
    return a


def avg(x: np.ndarray) -> dict[str, float]:
    return {k: round(float(v), 6) for k, v in zip(COLUMNS, x.mean(axis=0))}


def effect(d: np.ndarray) -> dict[str, dict]:
    rng = np.random.default_rng(517)
    bs = np.concatenate([d[rng.integers(len(d), size=(200, len(d)))].mean(1) for _ in range(50)])
    cis = np.quantile(bs, [0.025, 0.975], axis=0)
    return {
        k: {
            "mean": round(float(v), 6),
            "interval95": cis[:, i].round(6).tolist() if np.count_nonzero(d[:, i]) >= 10 else None,
            "up": int((d[:, i] > 0).sum()),
            "down": int((d[:, i] < 0).sum()),
        }
        for i, (k, v) in enumerate(zip(COLUMNS, d.mean(0)))
    }


def main() -> None:
    out: dict = {"dev": {}, "panel": {}, "trends": {}, "paired": {}, "training": {}}
    s4_build_panel = Path("results/stage4/build/panel")
    ref_build = load_sample(s4_build_panel, "pilot") if (s4_build_panel / "summary.json").is_file() else None
    if ref_build is not None:
        out["panel"]["s4_build_1m"] = {**avg(ref_build), "wins": int(ref_build[:, -1].sum()), "wilson95": wilson95(int(ref_build[:, -1].sum()), len(ref_build))}

    panels: dict[str, np.ndarray] = {}
    for m in MODES:
        p = ROOT / m
        pts = {s: load_sample(p / f"eval_{s:07d}", "dev") for s in range(50000, 1000001, 50000) if (p / f"eval_{s:07d}/summary.json").exists()}
        out["dev"][m] = {s: avg(x) for s, x in pts.items()}
        if len(pts) == 20:
            prev = np.mean([pts[s] for s in range(650000, 800001, 50000)], axis=0)
            late = np.mean([pts[s] for s in range(850000, 1000001, 50000)], axis=0)
            out["trends"][m] = dict(previous=avg(prev), late=avg(late), late_minus_previous=effect(late - prev))
            logs = [json.loads(line) for line in (p / "train.jsonl").read_text().splitlines() if line.strip()]
            out["training"][m] = {k: logs[-1][k] for k in ("training_steps", "combat_steps", "episodes", "wins", "reorders", "tarot_targets", "throughput", "elapsed", "truncated")}
        if (p / "panel/summary.json").exists():
            x = panels[m] = load_sample(p / "panel", "pilot")
            w = int(x[:, -1].sum())
            out["panel"][m] = {**avg(x), "wins": w, "wilson95": wilson95(w, len(x))}
            if ref_build is not None:
                out["paired"][f"{m}_vs_s4_build"] = effect(x - ref_build)
            if m != "s5a_cont" and "s5a_cont" in panels:
                out["paired"][f"{m}_vs_s5a"] = effect(x - panels["s5a_cont"])

    if "s5d_joint" in panels and "s5c_actions" in panels:
        out["paired"]["s5d_vs_s5c"] = effect(panels["s5d_joint"] - panels["s5c_actions"])
    if "s5c_actions" in panels and "s5b_blocks" in panels:
        out["paired"]["s5c_vs_s5b"] = effect(panels["s5c_actions"] - panels["s5b_blocks"])

    (ROOT / "contrasts.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["panel"], indent=2))


if __name__ == "__main__":
    main()
