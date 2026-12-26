#!/usr/bin/env python3
"""Stage 8 V2.3 Checkpoint Evaluator, Temperature Sweeper & Watch Daemon.

- Evaluates checkpoints on:
    * dev (200 seeds) — quick progress check
    * pilot (1,000 seeds) — direct paired comparison with V2.2 warm@0
    * gate (2,000 new seeds S8GATE_*) — primary V2.3 decision benchmark (NEVER touches test_seeds.json!)
- Evaluates BOTH Greedy (T=0) and Rollout Temperature (T_0) so we catch any train/eval divergence immediately!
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
from stage8.rollout import make_fast_scorer
from stage8_v23 import VALID_ARMS, make_v23_seeds
from stage8_v23.model import BalatroV23Actor
from stage8_v23.rollout import run_eval_game_v23

_W_ACTOR: BalatroV23Actor | None = None
_W_SCORER: Any = None


def _init_eval_worker(ckpt_path: str) -> None:
    global _W_ACTOR, _W_SCORER
    torch.set_num_threads(1)
    _W_SCORER = make_fast_scorer()
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = BalatroV23Actor()
    actor.load_state_dict(blob["actor_state"], strict=True)
    actor.eval()
    _W_ACTOR = actor


def _eval_one(args: tuple[str, float, float, float, bool]) -> dict[str, Any]:
    seed_str, ts, tc, to, verify = args
    assert _W_ACTOR is not None
    return run_eval_game_v23(
        seed_str,
        _W_ACTOR,
        _W_SCORER,
        device=torch.device("cpu"),
        temp_shop=ts,
        temp_combat=tc,
        temp_other=to,
        verify=verify,
    )


def _wilson95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return [round(max(0.0, cen - rad), 5), round(min(1.0, cen + rad), 5)]


def eval_checkpoint_v23(
    ckpt_path: Path,
    seeds: list[str],
    out_dir: Path | None,
    *,
    workers: int = 12,
    temp_shop: float = 0.0,
    temp_combat: float = 0.0,
    temp_other: float = 0.0,
    verify: bool = True,
    split_name: str = "gate",
    arm: str = "",
    step: int = 0,
    save_games: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    jobs = [(sd, temp_shop, temp_combat, temp_other, verify) for sd in seeds]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_eval_worker,
        initargs=(str(ckpt_path),),
    ) as ex:
        recs = list(ex.map(_eval_one, jobs, chunksize=max(1, len(seeds) // (workers * 2))))
    el = time.perf_counter() - t0

    n = len(recs)
    wins = sum(1 for r in recs if r["won"])
    a5 = sum(1 for r in recs if r["ante"] >= 5)
    a6 = sum(1 for r in recs if r["ante"] >= 6)
    a7 = sum(1 for r in recs if r["ante"] >= 7)
    a8 = sum(1 for r in recs if r["ante"] >= 8)
    b8 = sum(1 for r in recs if r["boss8_reached"])
    errs = sum(1 for r in recs if r["end_reason"] == "error")
    truncs = sum(1 for r in recs if r["end_reason"] == "truncated")
    unv = sum(1 for r in recs if verify and not r["verified"])
    a4_vals = [float(r["a4_cash"]) for r in recs if r["a4_cash"] is not None]
    tot_bl = sum(int(r["blinds"]) for r in recs)

    summary = {
        "config": {
            "arm": arm,
            "step": int(step),
            "split": split_name,
            "temps": {"shop": temp_shop, "combat": temp_combat, "other": temp_other},
            "verify": bool(verify),
            "elapsed_s": round(el, 1),
        },
        "n": n,
        "wins": wins,
        "win_rate": round(wins / max(1, n), 5),
        "wilson95": _wilson95(wins, n),
        "mean_reached_blind": round(sum(int(r["reached_blind_idx"]) for r in recs) / max(1, n), 3),
        "mean_blinds": round(tot_bl / max(1, n), 3),
        "a5": a5, "a6": a6, "a7": a7, "a8": a8, "boss8": b8,
        "p_a6_given_a5": round(a6 / a5, 4) if a5 else 0.0,
        "p_a8_given_a6": round(a8 / a6, 4) if a6 else 0.0,
        "p_win_given_a8": round(wins / a8, 4) if a8 else 0.0,
        "p_win_given_b8": round(wins / b8, 4) if b8 else 0.0,
        "a4_n": len(a4_vals),
        "a4_cash_mean": round(sum(a4_vals) / len(a4_vals), 2) if a4_vals else None,
        "boosters_per_blind": round(sum(int(r["boosters"]) for r in recs) / max(1, tot_bl), 3),
        "combat_cons": sum(int(r["combat_cons"]) for r in recs),
        "skips": sum(int(r["skips"]) for r in recs),
        "p_non_id": sum(int(r["p_non_id"]) for r in recs),
        "missed_lethal_deaths": sum(int(r["missed_lethal_deaths"]) for r in recs),
        "errors": errs,
        "truncated": truncs,
        "unverified": unv,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2))
        if save_games:
            slim_recs = [{k: v for k, v in r.items() if k != "tape"} for r in recs]
            _atomic_write_games_gz(out_dir / "games.jsonl.gz", slim_recs)
    return summary


def _fmt_line(tag: str, s: dict[str, Any]) -> str:
    return (
        f"[v23-eval] {tag} n={s['n']} w={s['wins']}({s['win_rate']*100:.2f}%) "
        f"rbl={s['mean_reached_blind']:.2f} a5={s['a5']} a6={s['a6']} a8={s['a8']} b8={s['boss8']} "
        f"a4$={s['a4_cash_mean']} b/bl={s['boosters_per_blind']} cc={s['combat_cons']} "
        f"sk={s['skips']} p!={s['p_non_id']} mld={s['missed_lethal_deaths']} "
        f"err={s['errors']} unv={s['unverified']} ({s['config']['elapsed_s']}s)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None, help="Watch root directory (results/stage8_v23)")
    ap.add_argument("--ckpt", type=Path, default=None, help="Evaluate a single checkpoint directly")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--split", choices=("dev", "pilot", "gate"), default="gate")
    ap.add_argument("--sweep-temps", action="store_true", help="Run temperature sweep on --ckpt")
    ap.add_argument("--temp-shop", type=float, default=0.0)
    ap.add_argument("--temp-combat", type=float, default=0.0)
    ap.add_argument("--temp-other", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll-sec", type=float, default=30.0)
    args = ap.parse_args()

    _guard_not_test_seeds(DEFAULT_DEV_SEEDS)
    _guard_not_test_seeds(DEFAULT_PILOT_SEEDS)
    dev_seeds = load_seeds(DEFAULT_DEV_SEEDS)
    pilot_seeds = load_seeds(DEFAULT_PILOT_SEEDS)
    gate_seeds = make_v23_seeds("S8GATE", 2000)

    if args.ckpt is not None:
        seeds = dev_seeds if args.split == "dev" else (pilot_seeds if args.split == "pilot" else gate_seeds)
        if args.sweep_temps:
            grid = [
                ("G0_greedy", 0.0, 0.0, 0.0),
                ("G1_0.30_0.15", 0.30, 0.15, 0.20),
                ("G2_0.40_0.25", 0.40, 0.25, 0.25),
                ("G3_0.50_0.35", 0.50, 0.35, 0.30),
                ("G4_0.70_0.50", 0.70, 0.50, 0.40),
                ("G5_1.00_1.00", 1.00, 1.00, 1.00),
            ]
            res = {}
            for name, ts, tc, to in grid:
                s = eval_checkpoint_v23(
                    args.ckpt, seeds, (args.out / name) if args.out else None,
                    workers=args.workers, temp_shop=ts, temp_combat=tc, temp_other=to,
                    verify=(name == "G0_greedy"), split_name=args.split, arm=name,
                )
                res[name] = s
                print(_fmt_line(name, s), flush=True)
            if args.out is not None:
                args.out.mkdir(parents=True, exist_ok=True)
                _atomic_write_text(args.out / "temp_sweep.json", json.dumps(res, indent=2))
        else:
            s = eval_checkpoint_v23(
                args.ckpt, seeds, args.out,
                workers=args.workers,
                temp_shop=args.temp_shop, temp_combat=args.temp_combat, temp_other=args.temp_other,
                verify=True, split_name=args.split, save_games=(args.out is not None),
            )
            print(_fmt_line(f"{args.ckpt.stem}@{args.split}", s), flush=True)
        return

    assert args.root is not None
    gate_milestones = {0, 250_000, 500_000, 1_000_000, 1_500_000, 2_000_000}
    while True:
        did_work = False
        for arm in VALID_ARMS:
            adir = args.root / arm
            if not adir.is_dir():
                continue
            for ckpt in sorted(adir.glob("policy_*.pt")):
                try:
                    step = int(ckpt.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                # Quick 200-dev greedy check on every saved checkpoint
                d_out = adir / f"dev_{step:08d}"
                if not (d_out / "summary.json").exists():
                    s = eval_checkpoint_v23(
                        ckpt, dev_seeds, d_out,
                        workers=args.workers, verify=True, split_name="dev", arm=arm, step=step,
                    )
                    print(_fmt_line(f"{arm} dev@{step}", s), flush=True)
                    did_work = True

                # 2,000-game Gate eval (BOTH greedy T=0 AND rollout T_0!) at key milestones
                if step in gate_milestones:
                    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
                    temps = blob.get("temps") or {"shop": 0.40, "combat": 0.25, "other": 0.25}
                    g0_out = adir / f"gate_{step:08d}_greedy"
                    if not (g0_out / "summary.json").exists():
                        s = eval_checkpoint_v23(
                            ckpt, gate_seeds, g0_out,
                            workers=args.workers, verify=True, split_name="gate", arm=arm, step=step, save_games=True,
                        )
                        print(_fmt_line(f"{arm} gate_greedy@{step}", s), flush=True)
                        did_work = True
                    gt_out = adir / f"gate_{step:08d}_T0"
                    if not (gt_out / "summary.json").exists():
                        s = eval_checkpoint_v23(
                            ckpt, gate_seeds, gt_out,
                            workers=args.workers,
                            temp_shop=float(temps["shop"]),
                            temp_combat=float(temps["combat"]),
                            temp_other=float(temps["other"]),
                            verify=True, split_name="gate", arm=arm, step=step,
                        )
                        print(_fmt_line(f"{arm} gate_T0@{step}", s), flush=True)
                        did_work = True
        if args.once:
            break
        if not did_work:
            time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
