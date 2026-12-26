#!/usr/bin/env python3
"""Stage 5 persistent CPU checkpoint monitor and evaluator.

Watches `{root}/{mode}/policy_{step:07d}.pt`, evaluates each checkpoint on 200 dev seeds
into `eval_{step:07d}/` and final checkpoint on 1,000 pilot seeds into `panel/` (never test_seeds),
writes per-mode `curve_{mode}.json`, and strictly verifies 100% tape hashes.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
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
from stage5 import VALID_MODES
from stage5.env import make_frozen_tactics, run_game_s5
from stage5.model import Stage5Agent

_W_TACTICS: Any = None
_W_MODEL: Stage5Agent | None = None
_W_CKPT_KEY: tuple[str, int, int] | None = None


def _init_worker(mode: str) -> None:
    global _W_TACTICS, _W_MODEL, _W_CKPT_KEY
    torch.set_num_threads(1)
    _W_TACTICS = make_frozen_tactics()
    _W_MODEL = Stage5Agent(mode)
    _W_MODEL.eval()
    _W_CKPT_KEY = None


def _eval_one_seed(seed: str, ckpt_path: str, mtime_ns: int, size: int, mode: str) -> dict[str, Any]:
    global _W_CKPT_KEY
    try:
        key = (ckpt_path, mtime_ns, size)
        if _W_CKPT_KEY != key:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            assert ckpt["mode"] == mode, f"ckpt mode {ckpt['mode']} != {mode}"
            _W_MODEL.load_state_dict(ckpt["model_state"], strict=True)
            _W_MODEL.eval()
            _W_CKPT_KEY = key
        rec, _ = run_game_s5(seed, _W_MODEL, _W_TACTICS, sample=False, verify=True)
        return rec
    except Exception as exc:
        return _make_error_record(seed, f"{type(exc).__name__}: {exc}", {})


def _ckpt_ready(p: Path) -> bool:
    try:
        st = p.stat()
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def run_eval_monitor(
    *,
    mode: str,
    root: Path,
    steps: int = 1_000_000,
    every: int = 50_000,
    workers: int = 2,
    poll: float = 5.0,
    dev_seeds_path: Path = DEFAULT_DEV_SEEDS,
    pilot_seeds_path: Path = DEFAULT_PILOT_SEEDS,
    once: bool = False,
) -> list[dict[str, Any]]:
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}")
    _guard_not_test_seeds(dev_seeds_path)
    _guard_not_test_seeds(pilot_seeds_path)
    dev_seeds = load_seeds(dev_seeds_path)
    pilot_seeds = load_seeds(pilot_seeds_path)

    step_list = expected_steps(steps, every)
    jobs: list[tuple[int, str, Path, Path, Path, list[str]]] = []
    for s in step_list:
        jobs.append((s, "dev", root / mode / f"policy_{s:07d}.pt", root / mode / f"eval_{s:07d}", dev_seeds_path, dev_seeds))
    jobs.append((steps, "panel", root / mode / f"policy_{steps:07d}.pt", root / mode / "panel", pilot_seeds_path, pilot_seeds))

    completed: dict[tuple[int, str], dict[str, Any]] = {}
    for s, split, ckpt_p, out_d, spath, slist in jobs:
        sum_p = out_d / "summary.json"
        if sum_p.is_file():
            completed[(s, split)] = json.loads(sum_p.read_text(encoding="utf-8"))

    def _write_curve() -> list[dict[str, Any]]:
        rows = []
        for s, split, ckpt_p, out_d, spath, _ in jobs:
            if (s, split) not in completed:
                continue
            sm = enrich_summary(dict(completed[(s, split)]))
            rows.append({
                "mode": mode,
                "step": s,
                "split": split,
                "n": sm["n"],
                "wins": sm["wins"],
                "win_rate": sm["win_rate"],
                "wilson95": sm["wilson95"],
                "mean_blinds": sm["mean_blinds"],
                "reach_ante5_rate": sm["reach_ante5_rate"],
                "reach_ante8_rate": sm["reach_ante8_rate"],
                "ante_histogram": sm["ante_histogram"],
            })
        _atomic_write_text(root / f"curve_{mode}.json", json.dumps(rows, indent=2) + "\n")
        return rows

    curve = _write_curve()
    print(f"[s5-eval] start mode={mode} root={root} steps={steps} every={every} workers={workers} resumed={len(completed)}/{len(jobs)}", flush=True)
    if len(completed) == len(jobs):
        return curve

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(mode,)) as ex:
        while len(completed) < len(jobs):
            ran = False
            for s, split, ckpt_p, out_d, spath, slist in jobs:
                if (s, split) in completed or not _ckpt_ready(ckpt_p):
                    continue
                t0 = time.perf_counter()
                st = ckpt_p.stat()
                futs = [ex.submit(_eval_one_seed, seed, str(ckpt_p.resolve()), int(st.st_mtime_ns), int(st.st_size), mode) for seed in slist]
                recs = [f.result() for f in futs]
                elapsed = round(time.perf_counter() - t0, 3)
                cfg = {"mode": mode, "seeds": str(spath), "checkpoint": str(ckpt_p), "elapsed_s": elapsed, "verify": True}
                sm = enrich_summary(summarize_records(recs, config=cfg))
                validate_records_and_summary(recs, sm, slist, context=f"{mode}/{split}@{s}")
                out_d.mkdir(parents=True, exist_ok=True)
                _atomic_write_games_gz(out_d / "games.jsonl.gz", recs)
                _atomic_write_text(out_d / "summary.json", json.dumps(sm, indent=2) + "\n")
                completed[(s, split)] = sm
                curve = _write_curve()
                a6 = sum(int(v) for k, v in (sm.get("ante_histogram") or {}).items() if int(k) >= 6)
                print(
                    f"[s5-eval] done mode={mode} split={split} step={s} n={sm['n']} wins={sm['wins']} "
                    f"blinds={sm['mean_blinds']:.3f} a5={sm['reach_ante5_count']} a6={a6} a8={sm['reach_ante8_count']} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
                ran = True
                break
            if not ran:
                if once:
                    break
                time.sleep(poll)
    return curve


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5 checkpoint evaluator")
    ap.add_argument("--mode", required=True, choices=VALID_MODES)
    ap.add_argument("--root", type=Path, default=Path("results/stage5"))
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--every", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--dev-seeds", type=Path, default=DEFAULT_DEV_SEEDS)
    ap.add_argument("--pilot-seeds", type=Path, default=DEFAULT_PILOT_SEEDS)
    ap.add_argument("--once", action="store_true")
    ns = ap.parse_args()
    run_eval_monitor(
        mode=ns.mode, root=ns.root, steps=ns.steps, every=ns.every,
        workers=ns.workers, poll=ns.poll, dev_seeds_path=ns.dev_seeds,
        pilot_seeds_path=ns.pilot_seeds, once=ns.once,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
