#!/usr/bin/env python3
"""Stage 7 Checkpoint Evaluator & Global Watch Daemon:
- Evaluates every 100k step on 200 dev seeds into eval_{step:07d}/
- Selects best checkpoint by 3-checkpoint rolling mean A6+ (tiebreak: rolling mean blinds)
- Evaluates BOTH final (2M) into panel/ and dev-best into panel_best/ on 1,000 pilot seeds (verify_tape=True)
- Evaluates final (2M) on frozen late-game conditional eval set (late_eval/) when available
- Never touches test_seeds.json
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
from stage5.env import make_frozen_tactics
from stage6.eval import select_best_step
from stage7 import ARM_SPECS, VALID_ARMS
from stage7.model import Stage7Agent
from stage7.train import run_game_s7

_W_TACTICS: Any = None
_W_MODELS: dict[bool, Stage7Agent] = {}
_W_CKPT_KEY: tuple[str, int, int] | None = None


def _init_worker() -> None:
    global _W_TACTICS, _W_MODELS, _W_CKPT_KEY
    torch.set_num_threads(1)
    _W_TACTICS = make_frozen_tactics()
    _W_MODELS = {False: Stage7Agent(combat_enhance=False), True: Stage7Agent(combat_enhance=True)}
    for m in _W_MODELS.values():
        m.eval()
    _W_CKPT_KEY = None


def _load_worker_model(ckpt_path: str, mtime_ns: int, size: int, arm: str) -> Stage7Agent:
    global _W_CKPT_KEY
    combat_enh = ARM_SPECS[arm]["combat_enhance"]
    model = _W_MODELS[combat_enh]
    key = (ckpt_path, mtime_ns, size)
    if _W_CKPT_KEY != key:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt["arm"] == arm, f"ckpt arm {ckpt['arm']} != {arm}"
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        _W_CKPT_KEY = key
    return model


def _eval_one_seed(args: tuple[str, str, int, int, str]) -> dict[str, Any]:
    seed, ckpt_path, mtime_ns, size, arm = args
    try:
        model = _load_worker_model(ckpt_path, mtime_ns, size, arm)
        rec, _, _ = run_game_s7(
            seed, model, _W_TACTICS, sample=False, combat_enhance=model.combat_enhance, verify=True,
        )
        return rec
    except Exception as exc:
        return _make_error_record(seed, f"{type(exc).__name__}: {exc}", {})


def _eval_one_late_snap(args: tuple[dict[str, Any], str, int, int, str]) -> dict[str, Any]:
    snap, ckpt_path, mtime_ns, size, arm = args
    try:
        model = _load_worker_model(ckpt_path, mtime_ns, size, arm)
        rec, _, _ = run_game_s7(
            str(snap["seed"]), model, _W_TACTICS, sample=False, combat_enhance=model.combat_enhance,
            start_snapshot=snap, verify=False,
        )
        return {
            "bucket": snap["bucket"],
            "seed": snap["seed"],
            "won": rec["end_reason"] == "won",
            "ante": rec["ante"],
            "blinds": rec["blinds"],
            "boss8_reached": rec["boss8_reached"],
            "boss8_key": rec["boss8_key"],
            "combat_cons_used": rec["combat_cons_used"],
            "combat_reorders": rec["combat_reorders"],
        }
    except Exception as exc:
        return {"bucket": snap["bucket"], "seed": snap["seed"], "won": False, "ante": snap["ante"], "blinds": 0, "error": str(exc)}


def _ckpt_ready(p: Path) -> bool:
    try:
        st = p.stat()
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def _enrich_s7_summary(recs: list[dict[str, Any]], sm: dict[str, Any]) -> dict[str, Any]:
    sm = enrich_summary(sm)
    n = max(1, len(recs))
    a5 = sum(1 for r in recs if int(r.get("ante", 0)) >= 5)
    a6 = sum(1 for r in recs if int(r.get("ante", 0)) >= 6)
    a7 = sum(1 for r in recs if int(r.get("ante", 0)) >= 7)
    a8 = sum(1 for r in recs if int(r.get("ante", 0)) >= 8)
    boss8 = sum(1 for r in recs if r.get("boss8_reached"))
    wins = sum(1 for r in recs if r.get("end_reason") == "won")
    boss_stats: dict[str, dict[str, int]] = {}
    for r in recs:
        if r.get("boss8_reached"):
            bk = str(r.get("boss8_key") or "unknown")
            d = boss_stats.setdefault(bk, {"reached": 0, "won": 0})
            d["reached"] += 1
            if r.get("end_reason") == "won":
                d["won"] += 1
    sm["funnel"] = {
        "n": len(recs), "a5": a5, "a6": a6, "a7": a7, "a8": a8, "boss8": boss8, "wins": wins,
        "p_a5": round(a5 / n, 5),
        "p_a6_given_a5": round(a6 / max(1, a5), 5),
        "p_a7_given_a6": round(a7 / max(1, a6), 5),
        "p_a8_given_a7": round(a8 / max(1, a7), 5),
        "p_boss8_given_a8": round(boss8 / max(1, a8), 5),
        "p_win_given_boss8": round(wins / max(1, boss8), 5),
    }
    sm["boss8_breakdown"] = boss_stats
    sm["combat_cons_total"] = sum(int(r.get("combat_cons_used", 0)) for r in recs)
    sm["combat_reorders_total"] = sum(int(r.get("combat_reorders", 0)) for r in recs)
    sm["mean_unused_cons_at_end"] = round(sum(int(r.get("unused_cons_at_end", 0)) for r in recs) / n, 3)
    return sm


def _run_eval_set(
    ex: ProcessPoolExecutor,
    arm: str,
    run_name: str,
    step: int,
    split: str,
    ckpt_p: Path,
    out_d: Path,
    seeds_path: Path,
    seeds: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    st = ckpt_p.stat()
    jobs = [(s, str(ckpt_p.resolve()), int(st.st_mtime_ns), int(st.st_size), arm) for s in seeds]
    recs = list(ex.map(_eval_one_seed, jobs, chunksize=4))
    elapsed = round(time.perf_counter() - t0, 2)
    cfg = {"arm": arm, "run": run_name, "step": step, "split": split, "seeds": str(seeds_path), "checkpoint": str(ckpt_p), "elapsed_s": elapsed, "verify": True}
    sm = _enrich_s7_summary(recs, summarize_records(recs, config=cfg))
    validate_records_and_summary(recs, sm, seeds, context=f"{run_name}/{split}@{step}")
    out_d.mkdir(parents=True, exist_ok=True)
    _atomic_write_games_gz(out_d / "games.jsonl.gz", recs)
    _atomic_write_text(out_d / "summary.json", json.dumps(sm, indent=2) + "\n")
    fn = sm["funnel"]
    print(
        f"[s7-eval] {run_name} {split}@{step} n={sm['n']} blinds={sm['mean_blinds']:.3f} "
        f"a5={fn['a5']} a6={fn['a6']} a8={fn['a8']} b8={fn['boss8']} wins={fn['wins']} "
        f"ccons={sm['combat_cons_total']} ({elapsed:.1f}s)",
        flush=True,
    )
    return sm


def _run_late_eval(
    ex: ProcessPoolExecutor,
    arm: str,
    run_name: str,
    step: int,
    ckpt_p: Path,
    out_d: Path,
    late_bank_path: Path,
) -> dict[str, Any]:
    with gzip.open(late_bank_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    snaps: list[dict[str, Any]] = []
    for bname in ("A6_shop", "A7_shop", "A8_shop"):
        snaps.extend(raw["buckets"].get(bname) or [])
    if not snaps:
        return {}
    t0 = time.perf_counter()
    st = ckpt_p.stat()
    jobs = [(sn, str(ckpt_p.resolve()), int(st.st_mtime_ns), int(st.st_size), arm) for sn in snaps]
    rows = list(ex.map(_eval_one_late_snap, jobs, chunksize=4))
    by_b: dict[str, Any] = {}
    for bname in ("A6_shop", "A7_shop", "A8_shop"):
        sub = [r for r in rows if r["bucket"] == bname]
        if not sub:
            continue
        n = len(sub)
        by_b[bname] = {
            "n": n,
            "wins": sum(1 for r in sub if r["won"]),
            "win_rate": round(sum(1 for r in sub if r["won"]) / n, 5),
            "reach_a7": sum(1 for r in sub if int(r["ante"]) >= 7),
            "reach_a8": sum(1 for r in sub if int(r["ante"]) >= 8),
            "boss8": sum(1 for r in sub if r.get("boss8_reached")),
            "mean_blinds": round(sum(int(r["blinds"]) for r in sub) / n, 3),
            "combat_cons": sum(int(r.get("combat_cons_used", 0)) for r in sub),
            "combat_reorders": sum(int(r.get("combat_reorders", 0)) for r in sub),
        }
    sm = {"run": run_name, "arm": arm, "step": step, "elapsed_s": round(time.perf_counter() - t0, 1), "by_bucket": by_b}
    out_d.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_d / "summary.json", json.dumps(sm, indent=2) + "\n")
    print(f"[s7-late] {run_name}@{step} {json.dumps(by_b)}", flush=True)
    return sm


def _arm_from_run_dir(run_dir: Path) -> str | None:
    name = run_dir.name
    for arm in VALID_ARMS:
        if name.endswith(arm):
            return arm
    return None


def eval_all_ready(
    root: Path,
    *,
    steps: int = 2_000_000,
    every: int = 100_000,
    workers: int = 2,
    dev_seeds_path: Path = DEFAULT_DEV_SEEDS,
    pilot_seeds_path: Path = DEFAULT_PILOT_SEEDS,
    late_bank_path: Path | None = None,
    poll: float = 10.0,
    once: bool = False,
    stop_flag: Path | None = None,
) -> None:
    _guard_not_test_seeds(dev_seeds_path)
    _guard_not_test_seeds(pilot_seeds_path)
    dev_seeds = load_seeds(dev_seeds_path)
    pilot_seeds = load_seeds(pilot_seeds_path)
    dev_steps = expected_steps(steps, every)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as ex:
        while True:
            did_work = False
            run_dirs = sorted([d for d in root.iterdir() if d.is_dir() and _arm_from_run_dir(d) is not None])
            for rd in run_dirs:
                arm = _arm_from_run_dir(rd)
                assert arm is not None
                # 1. Dev evals
                completed_dev: dict[int, dict[str, Any]] = {}
                for s in dev_steps:
                    sp = rd / f"eval_{s:07d}" / "summary.json"
                    if sp.is_file():
                        completed_dev[s] = json.loads(sp.read_text(encoding="utf-8"))
                        continue
                    ck = rd / f"policy_{s:07d}.pt"
                    if _ckpt_ready(ck):
                        completed_dev[s] = _run_eval_set(ex, arm, rd.name, s, "dev", ck, rd / f"eval_{s:07d}", dev_seeds_path, dev_seeds)
                        did_work = True
                        break
                if did_work:
                    break

                # 2. Final panel + best panel + late_eval once final ckpt & all dev evals exist
                ck_final = rd / f"policy_{steps:07d}.pt"
                if len(completed_dev) == len(dev_steps) and _ckpt_ready(ck_final):
                    if not (rd / "panel" / "summary.json").is_file():
                        _run_eval_set(ex, arm, rd.name, steps, "panel", ck_final, rd / "panel", pilot_seeds_path, pilot_seeds)
                        did_work = True
                        break
                    best_s = select_best_step(dev_steps, completed_dev)
                    if not (rd / "panel_best" / "summary.json").is_file():
                        if best_s == steps:
                            sm_copy = json.loads((rd / "panel" / "summary.json").read_text(encoding="utf-8"))
                            (rd / "panel_best").mkdir(parents=True, exist_ok=True)
                            _atomic_write_text(rd / "panel_best" / "summary.json", json.dumps(sm_copy, indent=2) + "\n")
                            # Link games.jsonl.gz to avoid duplicate file
                            dst_gz = rd / "panel_best" / "games.jsonl.gz"
                            if not dst_gz.exists():
                                os.link(rd / "panel" / "games.jsonl.gz", dst_gz)
                        else:
                            ck_best = rd / f"policy_{best_s:07d}.pt"
                            if _ckpt_ready(ck_best):
                                _run_eval_set(ex, arm, rd.name, best_s, "panel_best", ck_best, rd / "panel_best", pilot_seeds_path, pilot_seeds)
                        did_work = True
                        break
                    if late_bank_path is not None and late_bank_path.is_file() and not (rd / "late_eval" / "summary.json").is_file():
                        _run_late_eval(ex, arm, rd.name, steps, ck_final, rd / "late_eval", late_bank_path)
                        did_work = True
                        break

            if did_work:
                continue
            if once:
                return
            if stop_flag is not None and stop_flag.is_file():
                return
            time.sleep(poll)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 7 global checkpoint evaluator")
    ap.add_argument("--root", type=Path, default=Path("results/stage7"))
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--every", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--dev-seeds", type=Path, default=DEFAULT_DEV_SEEDS)
    ap.add_argument("--pilot-seeds", type=Path, default=DEFAULT_PILOT_SEEDS)
    ap.add_argument("--late-bank", type=Path, default=Path("results/stage7/statebank/late_eval.json.gz"))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--stop-flag", type=Path, default=None)
    ns = ap.parse_args()
    eval_all_ready(
        ns.root, steps=ns.steps, every=ns.every, workers=ns.workers,
        dev_seeds_path=ns.dev_seeds, pilot_seeds_path=ns.pilot_seeds,
        late_bank_path=ns.late_bank, poll=ns.poll, once=ns.once, stop_flag=ns.stop_flag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
