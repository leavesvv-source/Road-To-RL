#!/usr/bin/env python3
"""Paired statistical analysis for Stage 6 (S6-A/B/C final & best-rolling-3 vs Stage 4 build@1M)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from stage5.analysis import avg, effect, load_sample, wilson95
from stage6 import VALID_ARMS

ROOT = Path("results/stage6")


def main() -> None:
    out: dict = {"dev": {}, "panel": {}, "panel_best": {}, "trends": {}, "paired": {}, "training": {}}
    ref_p = Path("results/stage4/build/panel")
    ref = load_sample(ref_p, "pilot") if (ref_p / "summary.json").is_file() else None
    if ref is not None:
        w = int(ref[:, -1].sum())
        out["panel"]["s4_build_1m"] = {**avg(ref), "wins": w, "wilson95": wilson95(w, len(ref))}

    finals: dict[str, np.ndarray] = {}
    bests: dict[str, np.ndarray] = {}
    for arm in VALID_ARMS:
        p = ROOT / arm
        pts = {s: load_sample(p / f"eval_{s:07d}", "dev") for s in range(100000, 2000001, 100000) if (p / f"eval_{s:07d}/summary.json").exists()}
        out["dev"][arm] = {s: avg(x) for s, x in pts.items()}
        if len(pts) == 20:
            prev = np.mean([pts[s] for s in range(1300000, 1600001, 100000)], axis=0)
            late = np.mean([pts[s] for s in range(1700000, 2000001, 100000)], axis=0)
            out["trends"][arm] = dict(previous=avg(prev), late=avg(late), late_minus_previous=effect(late - prev))
            logs = [json.loads(line) for line in (p / "train.jsonl").read_text().splitlines() if line.strip()]
            out["training"][arm] = {k: logs[-1][k] for k in ("training_steps", "episodes", "wins", "reorders", "tarot_targets", "throughput", "elapsed", "truncated", "lr")}

        if (p / "panel/summary.json").exists():
            x = finals[arm] = load_sample(p / "panel", "pilot")
            w = int(x[:, -1].sum())
            out["panel"][arm] = {**avg(x), "wins": w, "wilson95": wilson95(w, len(x))}
            if ref is not None:
                out["paired"][f"{arm}_final_vs_build1m"] = effect(x - ref)

        if (p / "panel_best/games.jsonl.gz").exists():
            xb = bests[arm] = load_sample(p / "panel_best", "pilot")
            sm_b = json.loads((p / "panel_best/summary.json").read_text())
            w = int(xb[:, -1].sum())
            out["panel_best"][arm] = {"step": (sm_b.get("config") or {}).get("step"), **avg(xb), "wins": w, "wilson95": wilson95(w, len(xb))}
            if ref is not None:
                out["paired"][f"{arm}_best_vs_build1m"] = effect(xb - ref)
        elif (p / "panel_best/summary.json").exists() and arm in finals:
            sm_b = json.loads((p / "panel_best/summary.json").read_text())
            bests[arm] = finals[arm]
            out["panel_best"][arm] = {"step": (sm_b.get("config") or {}).get("step"), **out["panel"][arm]}

    for a, b in [("s6b_cosine", "s6a_fixed"), ("s6c_prog", "s6b_cosine"), ("s6c_prog", "s6a_fixed")]:
        if a in finals and b in finals:
            out["paired"][f"{a}_vs_{b}_final"] = effect(finals[a] - finals[b])
        if a in bests and b in bests:
            out["paired"][f"{a}_vs_{b}_best"] = effect(bests[a] - bests[b])

    (ROOT / "contrasts.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("FINAL PANELS:", json.dumps(out["panel"], indent=2))
    print("BEST PANELS:", json.dumps(out["panel_best"], indent=2))


if __name__ == "__main__":
    main()
