#!/usr/bin/env python3
"""Stage 6 checkpoint monitor & evaluator:
- Evaluates every 100k step on 200 dev seeds into eval_{step:07d}/
- Selects best checkpoint by 3-checkpoint rolling mean A6+ (tiebreak: rolling mean blinds)
- Evaluates BOTH final (2M) into panel/ and best into panel_best/ on 1,000 pilot seeds (never test_seeds)
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import stat
import sys
import time
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.evaluate import _make_error_record, load_seeds, summarize_records
from stage3.monitor import (
    DEFAULT_DEV_SEEDS,
    DEFAULT_PILOT_SEEDS,
    _atomic_write_games_gz,
    _atomic_write_text,
    _guard_not_test_seeds,
    enrich_summary,
    expected_steps,
    validate_records_and_summary,
)
from stage5.env import make_frozen_tactics
from stage6 import VALID_ARMS
from stage6.model import Stage6ActorCritic
from stage6.train import run_game_s6

_W_TACTICS: Any = None
_W_MODEL: Stage6ActorCritic | None = None
_W_CKPT_KEY: tuple[str, int, int] | None = None


def _init_worker() -> None:
    global _W_TACTICS, _W_MODEL, _W_CKPT_KEY
    torch.set_num_threads(1)
    _W_TACTICS = make_frozen_tactics()
    _W_MODEL = Stage6ActorCritic()
    _W_MODEL.eval()
    _W_CKPT_KEY = None


def _eval_one_seed(seed: str, ckpt_path: str, mtime_ns: int, size: int, arm: str) -> dict[str, Any]:
    global _W_CKPT_KEY
    try:
        key = (ckpt_path, mtime_ns, size)
        if _W_CKPT_KEY != key:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            assert ckpt["arm"] == arm, f"ckpt arm {ckpt['arm']} != {arm}"
            _W_MODEL.load_state_dict(ckpt["model_state"], strict=True)
            _W_MODEL.eval()
            _W_CKPT_KEY = key
        rec, _ = run_game_s6(seed, _W_MODEL, _W_TACTICS, sample=False, verify=True)
        return rec
    except Exception as exc:
        return _make_error_record(seed, f"{type(exc).__name__}: {exc}", {})


def _ckpt_ready(p: Path) -> bool:
    try:
        st = p.stat()
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def _a6_rate(sm: dict[str, Any]) -> float:
    n = max(1, int(sm.get("n", 0)))
    a6 = sum(int(v) for k, v in (sm.get("ante_histogram") or {}).items() if int(k) >= 6)
    return a6 / n


def select_best_step(dev_steps: list[int], completed_dev: dict[int, dict[str, Any]]) -> int:
    """Select center step maximizing 3-checkpoint rolling mean A6+ (tiebreak: rolling mean blinds)."""
    if len(dev_steps) < 3:
        return max(dev_steps, key=lambda s: (_a6_rate(completed_dev[s]), float(completed_dev[s]["mean_blinds"])))
    best_s = dev_steps[-1]
    best_key = (-1.0, -1.0)
    for i in range(1, len(dev_steps) - 1):
        win = [dev_steps[i - 1], dev_steps[i], dev_steps[i + 1]]
        r_a6 = sum(_a6_rate(completed_dev[s]) for s in win) / 3.0
        r_bl = sum(float(completed_dev[s]["mean_blinds"]) for s in win) / 3.0
        key = (round(r_a6, 8), round(r_bl, 8))
        if key > best_key:
            best_key = key
            best_s = dev_steps[i]
    return best_s


def _run_eval_set(
    ex: ProcessPoolExecutor,
    arm: str,
    step: int,
    split: str,
    ckpt_p: Path,
    out_d: Path,
    seeds_path: Path,
    seeds: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    st = ckpt_p.stat()
    futs = [ex.submit(_eval_one_seed, s, str(ckpt_p.resolve()), int(st.st_mtime_ns), int(st.st_size), arm) for s in seeds]
    recs = [f.result() for f in futs]
    elapsed = round(time.perf_counter() - t0, 3)
    cfg = {"arm": arm, "step": step, "split": split, "seeds": str(seeds_path), "checkpoint": str(ckpt_p), "elapsed_s": elapsed, "verify": True}
    sm = enrich_summary(summarize_records(recs, config=cfg))
    validate_records_and_summary(recs, sm, seeds, context=f"{arm}/{split}@{step}")
    out_d.mkdir(parents=True, exist_ok=True)
    _atomic_write_games_gz(out_d / "games.jsonl.gz", recs)
    _atomic_write_text(out_d / "summary.json", json.dumps(sm, indent=2) + "\n")
    a6 = sum(int(v) for k, v in (sm.get("ante_histogram") or {}).items() if int(k) >= 6)
    print(
        f"[s6-eval] done arm={arm} split={split} step={step} n={sm['n']} wins={sm['wins']} "
        f"blinds={sm['mean_blinds']:.3f} a5={sm['reach_ante5_count']} a6={a6} a8={sm['reach_ante8_count']} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return sm


def run_eval_monitor(
    *,
    arm: str,
    root: Path,
    steps: int = 2_000_000,
    every: int = 100_000,
    workers: int = 2,
    poll: float = 5.0,
    dev_seeds_path: Path = DEFAULT_DEV_SEEDS,
    pilot_seeds_path: Path = DEFAULT_PILOT_SEEDS,
    once: bool = False,
) -> list[dict[str, Any]]:
    if arm not in VALID_ARMS:
        raise ValueError(f"Invalid arm {arm!r}")
    _guard_not_test_seeds(dev_seeds_path)
    _guard_not_test_seeds(pilot_seeds_path)
    dev_seeds = load_seeds(dev_seeds_path)
    pilot_seeds = load_seeds(pilot_seeds_path)
    dev_steps = expected_steps(steps, every)

    completed_dev: dict[int, dict[str, Any]] = {}
    for s in dev_steps:
        sp = root / arm / f"eval_{s:07d}" / "summary.json"
        if sp.is_file():
            completed_dev[s] = json.loads(sp.read_text(encoding="utf-8"))

    completed_panels: dict[str, tuple[int, dict[str, Any]]] = {}
    for pname in ("panel", "panel_best"):
        sp = root / arm / pname / "summary.json"
        if sp.is_file():
            sm = json.loads(sp.read_text(encoding="utf-8"))
            completed_panels[pname] = (int((sm.get("config") or {}).get("step", steps)), sm)

    def _write_curve() -> list[dict[str, Any]]:
        rows = []
        for s in dev_steps:
            if s in completed_dev:
                sm = enrich_summary(dict(completed_dev[s]))
                a6 = sum(int(v) for k, v in (sm.get("ante_histogram") or {}).items() if int(k) >= 6)
                rows.append({"arm": arm, "step": s, "split": "dev", "n": sm["n"], "wins": sm["wins"], "mean_blinds": sm["mean_blinds"], "a5": sm["reach_ante5_count"], "a6": a6, "a8": sm["reach_ante8_count"]})
        for pname, (st_p, sm0) in sorted(completed_panels.items()):
            sm = enrich_summary(dict(sm0))
            a6 = sum(int(v) for k, v in (sm.get("ante_histogram") or {}).items() if int(k) >= 6)
            rows.append({"arm": arm, "step": st_p, "split": pname, "n": sm["n"], "wins": sm["wins"], "wilson95": sm["wilson95"], "mean_blinds": sm["mean_blinds"], "a5": sm["reach_ante5_count"], "a6": a6, "a8": sm["reach_ante8_count"]})
        _atomic_write_text(root / f"curve_{arm}.json", json.dumps(rows, indent=2) + "\n")
        return rows

    curve = _write_curve()
    print(f"[s6-eval] start arm={arm} steps={steps} dev_every={every} workers={workers} dev_done={len(completed_dev)}/{len(dev_steps)}", flush=True)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as ex:
        while True:
            ran = False
            # 1. Prioritize all ready dev checkpoints
            for s in dev_steps:
                if s in completed_dev:
                    continue
                ck = root / arm / f"policy_{s:07d}.pt"
                if _ckpt_ready(ck):
                    completed_dev[s] = _run_eval_set(ex, arm, s, "dev", ck, root / arm / f"eval_{s:07d}", dev_seeds_path, dev_seeds)
                    curve = _write_curve()
                    ran = True
                    break
            if ran:
                continue

            # 2. Once all dev checkpoints complete, run final panel + best-rolling-3 panel
            if len(completed_dev) == len(dev_steps):
                if "panel" not in completed_panels:
                    ck_final = root / arm / f"policy_{steps:07d}.pt"
                    if _ckpt_ready(ck_final):
                        completed_panels["panel"] = (steps, _run_eval_set(ex, arm, steps, "panel", ck_final, root / arm / "panel", pilot_seeds_path, pilot_seeds))
                        curve = _write_curve()
                        continue
                best_s = select_best_step(dev_steps, completed_dev)
                if "panel_best" not in completed_panels:
                    if best_s == steps and "panel" in completed_panels:
                        # Mirror final panel into panel_best with metadata noting best==final
                        sm_copy = dict(completed_panels["panel"][1])
                        (root / arm / "panel_best").mkdir(parents=True, exist_ok=True)
                        _atomic_write_text(root / arm / "panel_best" / "summary.json", json.dumps(sm_copy, indent=2) + "\n")
                        completed_panels["panel_best"] = (best_s, sm_copy)
                        curve = _write_curve()
                    else:
                        ck_best = root / arm / f"policy_{best_s:07d}.pt"
                        if _ckpt_ready(ck_best):
                            completed_panels["panel_best"] = (best_s, _run_eval_set(ex, arm, best_s, "panel_best", ck_best, root / arm / "panel_best", pilot_seeds_path, pilot_seeds))
                            curve = _write_curve()
                            continue
                if "panel" in completed_panels and "panel_best" in completed_panels:
                    print(f"[s6-eval] ALL DONE arm={arm} best_step={best_s}", flush=True)
                    return curve

            if once:
                return curve
            time.sleep(poll)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 6 checkpoint evaluator")
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--root", type=Path, default=Path("results/stage6"))
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--every", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--dev-seeds", type=Path, default=DEFAULT_DEV_SEEDS)
    ap.add_argument("--pilot-seeds", type=Path, default=DEFAULT_PILOT_SEEDS)
    ap.add_argument("--once", action="store_true")
    ns = ap.parse_args()
    run_eval_monitor(
        arm=ns.arm, root=ns.root, steps=ns.steps, every=ns.every,
        workers=ns.workers, poll=ns.poll, dev_seeds_path=ns.dev_seeds,
        pilot_seeds_path=ns.pilot_seeds, once=ns.once,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
