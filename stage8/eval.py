#!/usr/bin/env python3
"""Stage 8 BalatroZero V2 Checkpoint Evaluator & Watch Daemon.

- Evaluates every 250k checkpoint on 200 dev seeds into eval_{step:08d}/
- Evaluates milestone checkpoints (1M, 3M, 5M, 10M) on 1,000 pilot seeds into panel_{step:08d}/
- Evaluates final checkpoint on a new 5,000-game independent eval pool (S8EVAL_*) into panel_5k/
- Never touches test_seeds.json
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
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

from stage2.evaluate import load_seeds
from stage3.monitor import (
    DEFAULT_DEV_SEEDS,
    DEFAULT_PILOT_SEEDS,
    _atomic_write_games_gz,
    _atomic_write_text,
    _guard_not_test_seeds,
)
from stage8 import VALID_ARMS, make_s8_seeds
from stage8.model import BalatroV2Net
from stage8.rollout import make_fast_scorer, run_eval_game_v2

_W_SCORER: Any = None
_W_MODEL: BalatroV2Net | None = None
_W_KEY: tuple[str, int, int] | None = None


def _init_worker() -> None:
    global _W_SCORER, _W_MODEL, _W_KEY
    torch.set_num_threads(1)
    _W_SCORER = make_fast_scorer()
    _W_MODEL = BalatroV2Net()
    _W_MODEL.eval()
    _W_KEY = None


def _eval_one(args: tuple[str, str, int, int, float, bool]) -> dict[str, Any]:
    global _W_KEY
    seed, ckpt_p, mtime, size, temp, verify = args
    key = (ckpt_p, mtime, size)
    if _W_KEY != key:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        _W_MODEL.load_state_dict(ck["model_state"], strict=True)
        _W_MODEL.eval()
        _W_KEY = key
    return run_eval_game_v2(seed, _W_MODEL, _W_SCORER, device=torch.device("cpu"), shop_temp=temp, verify=verify)


def _summarize(recs: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = max(1, len(recs))
    wins = sum(1 for r in recs if r["end_reason"] == "won")
    errs = sum(1 for r in recs if r["end_reason"] == "error")
    unv = sum(1 for r in recs if meta.get("verify") and not r.get("verified"))
    a5 = sum(1 for r in recs if int(r["ante"]) >= 5)
    a6 = sum(1 for r in recs if int(r["ante"]) >= 6)
    a7 = sum(1 for r in recs if int(r["ante"]) >= 7)
    a8 = sum(1 for r in recs if int(r["ante"]) >= 8)
    b8 = sum(1 for r in recs if r.get("boss8_reached"))
    mb = sum(int(r["blinds"]) for r in recs) / n
    z = 1.959963984540054
    p = wins / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / den
    return {
        "config": meta,
        "n": len(recs),
        "wins": wins,
        "win_rate": round(p, 5),
        "wilson95": [round(max(0.0, cen - half), 5), round(min(1.0, cen + half), 5)],
        "mean_blinds": round(mb, 4),
        "a5": a5, "a6": a6, "a7": a7, "a8": a8, "boss8": b8,
        "p_win_given_a8": round(wins / max(1, a8), 4),
        "p_win_given_boss8": round(wins / max(1, b8), 4),
        "combat_cons": sum(int(r.get("combat_cons", 0)) for r in recs),
        "combat_reorders": sum(int(r.get("combat_reorders", 0)) for r in recs),
        "skips": sum(int(r.get("skips", 0)) for r in recs),
        "errors": errs,
        "truncated": sum(r["end_reason"] == "truncated" for r in recs),
        "boss_rerolls": sum(a[0]=="RerollBoss" for r in recs for a in r.get("tape",[])),
        "sales": sum(a[0]=="SellCard" for r in recs for a in r.get("tape",[])),
        "unverified": unv,
    }


def _ckpt_ready(p: Path) -> bool:
    try:
        st = p.stat()
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def eval_ckpt(
    ex: ProcessPoolExecutor,
    arm: str,
    step: int,
    split: str,
    ckpt_p: Path,
    out_d: Path,
    seeds: list[str],
    *,
    temp: float = 0.0,
    verify: bool = True,
    save_games: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    st = ckpt_p.stat()
    jobs = [(s, str(ckpt_p.resolve()), int(st.st_mtime_ns), int(st.st_size), temp, verify) for s in seeds]
    recs = list(ex.map(_eval_one, jobs, chunksize=4))
    elapsed = round(time.perf_counter() - t0, 1)
    sm = _summarize(recs, {"arm": arm, "step": step, "split": split, "temp": temp, "verify": verify, "elapsed_s": elapsed})
    out_d.mkdir(parents=True, exist_ok=True)
    if save_games:
        _atomic_write_games_gz(out_d / "games.jsonl.gz", recs)
    _atomic_write_text(out_d / "summary.json", json.dumps(sm, indent=2) + "\n")
    print(
        f"[v2-eval] {arm} {split}@{step} n={sm['n']} bl={sm['mean_blinds']:.3f} "
        f"a5={sm['a5']} a6={sm['a6']} a8={sm['a8']} b8={sm['boss8']} wins={sm['wins']} "
        f"cc={sm['combat_cons']} cr={sm['combat_reorders']} sk={sm['skips']} err={sm['errors']} ({elapsed}s)",
        flush=True,
    )
    return sm


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 8 V2 evaluator")
    ap.add_argument("--root", type=Path, default=Path("results/stage8_v22"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--poll", type=float, default=15.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--eval-5k", action="store_true")
    ap.add_argument("--milestones", type=int, nargs="*", default=[1_000_000, 3_000_000, 5_000_000, 10_000_000])
    ns = ap.parse_args()

    _guard_not_test_seeds(DEFAULT_DEV_SEEDS)
    _guard_not_test_seeds(DEFAULT_PILOT_SEEDS)
    dev_seeds = load_seeds(DEFAULT_DEV_SEEDS)
    pilot_seeds = load_seeds(DEFAULT_PILOT_SEEDS)
    eval5k_seeds = make_s8_seeds("S8EVAL", 5000)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=ns.workers, mp_context=ctx, initializer=_init_worker) as ex:
        while True:
            did = False
            for arm in VALID_ARMS:
                rd = ns.root / arm
                if not rd.is_dir():
                    continue
                # 1. Dev eval for every policy_*.pt
                for ck in sorted(rd.glob("policy_*.pt")):
                    if not _ckpt_ready(ck):
                        continue
                    step = int(ck.stem.split("_")[1])
                    ed = rd / f"eval_{step:08d}"
                    if not (ed / "summary.json").is_file():
                        eval_ckpt(ex, arm, step, "dev", ck, ed, dev_seeds, verify=True, save_games=False)
                        did = True
                        break
                    if step in ns.milestones:
                        pd = rd / f"panel_{step:08d}"
                        if not (pd / "summary.json").is_file():
                            eval_ckpt(ex, arm, step, "panel", ck, pd, pilot_seeds, verify=True, save_games=True)
                            did = True
                            break
                if did:
                    break
                # 2. Optional 5,000-game independent eval on final checkpoint
                if ns.eval_5k:
                    final_cks = sorted(rd.glob("policy_*.pt"))
                    if final_cks and not (rd / "panel_5k" / "summary.json").is_file():
                        ck = final_cks[-1]
                        step = int(ck.stem.split("_")[1])
                        eval_ckpt(ex, arm, step, "panel_5k", ck, rd / "panel_5k", eval5k_seeds, verify=True, save_games=False)
                        did = True
                        break
            if did:
                continue
            if ns.once:
                return 0
            time.sleep(ns.poll)


if __name__ == "__main__":
    raise SystemExit(main())
