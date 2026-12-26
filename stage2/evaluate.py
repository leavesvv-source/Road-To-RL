"""CLI evaluator for BalatroZero Blue Deck Gold Stake (blue-8) full-game rollouts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import statistics
import time
from typing import Any, Callable

import torch

from stage2.control import (
    BACK,
    BCShop,
    DEFAULT_BC_CHECKPOINT,
    DEFAULT_MAX_FREE_MOVES,
    DEFAULT_MAX_STEPS,
    ENGINE_VERSION,
    STAKE,
    TAPE_FORMAT,
    TRACK,
    run_game,
)

_WORKER_TACTICS: Any = None
_WORKER_SHOP: Any = None
_WORKER_KWARGS: dict[str, Any] = {}


def load_seeds(path: Path, limit: int | None = None) -> list[str]:
    """Load and validate a JSON list of string seeds."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(s, str) and s for s in data):
        raise ValueError(f"--seeds must be a non-empty JSON list of non-empty strings: {path}")
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        data = data[:limit]
    return list(data)


def _default_tactics_factory() -> Any:
    torch.set_num_threads(1)
    from stage2.tactics import Tactics

    return Tactics()


def _default_shop_factory(bc_checkpoint: str | Path) -> Any:
    torch.set_num_threads(1)
    return BCShop(checkpoint=bc_checkpoint)


def _init_worker(
    bc_checkpoint: str,
    max_steps: int,
    max_free_moves: int,
    verify: bool,
    tactics_factory: Callable[[], Any] | None = None,
    shop_factory: Callable[[], Any] | None = None,
) -> None:
    global _WORKER_TACTICS, _WORKER_SHOP, _WORKER_KWARGS
    torch.set_num_threads(1)
    _WORKER_TACTICS = tactics_factory() if tactics_factory is not None else _default_tactics_factory()
    _WORKER_SHOP = shop_factory() if shop_factory is not None else _default_shop_factory(bc_checkpoint)
    _WORKER_KWARGS = {
        "max_steps": max_steps,
        "max_free_moves": max_free_moves,
        "verify": verify,
    }


def _run_seed_in_worker(seed: str) -> dict[str, Any]:
    try:
        return run_game(seed, _WORKER_TACTICS, _WORKER_SHOP, **_WORKER_KWARGS)
    except Exception as exc:
        return _make_error_record(seed, f"worker {type(exc).__name__}: {exc}", _WORKER_KWARGS)


def _make_error_record(seed: str, error_msg: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    import uuid

    return {
        "format": TAPE_FORMAT,
        "id": str(uuid.uuid4()),
        "engine_version": ENGINE_VERSION,
        "action_version": 3,
        "track": TRACK,
        "back": BACK,
        "stake": STAKE,
        "seed": str(seed),
        "max_steps": int(kwargs.get("max_steps", DEFAULT_MAX_STEPS)),
        "end_on_win": True,
        "max_free_moves": int(kwargs.get("max_free_moves", DEFAULT_MAX_FREE_MOVES)),
        "tape": [],
        "attempted": None,
        "final_state_hash": "",
        "verified": False,
        "end_reason": "error",
        "blinds": 0,
        "ante": 1,
        "round": 0,
        "steps": 0,
        "first_shop": False,
        "shop_decisions": 0,
        "pack_decisions": 0,
        "play_count": 0,
        "discard_count": 0,
        "free_actions": 0,
        "final_phase": "error",
        "g_won": False,
        "error": error_msg,
        "elapsed_s": 0.0,
    }


def summarize_records(
    records: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute aggregate metrics over ALL attempted games (never dropping errors)."""
    n = len(records)
    end_counts = Counter(r.get("end_reason", "error") for r in records)
    wins = int(end_counts.get("won", 0))
    losses = int(end_counts.get("lost", 0))
    truncations = int(end_counts.get("truncated", 0))
    errors = int(end_counts.get("error", 0))

    blinds_vals = [int(r.get("blinds", 0)) for r in records]
    ante_vals = [int(r.get("ante", 0)) for r in records]
    steps_vals = [int(r.get("steps", 0)) for r in records]
    shop_vals = [int(r.get("shop_decisions", 0)) for r in records]
    pack_vals = [int(r.get("pack_decisions", 0)) for r in records]
    play_vals = [int(r.get("play_count", 0)) for r in records]
    discard_vals = [int(r.get("discard_count", 0)) for r in records]
    first_shop_count = sum(1 for r in records if r.get("first_shop"))
    verified_count = sum(1 for r in records if r.get("verified") is True)

    ante_hist_raw = Counter(ante_vals)
    blinds_hist_raw = Counter(blinds_vals)
    ante_histogram = {str(k): int(ante_hist_raw[k]) for k in sorted(ante_hist_raw)}
    blinds_histogram = {str(k): int(blinds_hist_raw[k]) for k in sorted(blinds_hist_raw)}

    error_records = [
        {"seed": r.get("seed"), "id": r.get("id"), "error": r.get("error")}
        for r in records
        if r.get("end_reason") == "error" or r.get("error") is not None
    ]

    mean = lambda xs: round(sum(xs) / n, 6) if n else 0.0

    summary: dict[str, Any] = {
        "n": n,
        "wins": wins,
        "losses": losses,
        "truncations": truncations,
        "errors": errors,
        "win_rate": round(wins / n, 6) if n else 0.0,
        "verified_count": verified_count,
        "unverified_count": n - verified_count,
        "mean_blinds": mean(blinds_vals),
        "median_blinds": float(statistics.median(blinds_vals)) if n else 0.0,
        "max_blinds": max(blinds_vals) if n else 0,
        "blinds_histogram": blinds_histogram,
        "mean_ante": mean(ante_vals),
        "ante_histogram": ante_histogram,
        "first_shop_count": first_shop_count,
        "first_shop_rate": round(first_shop_count / n, 6) if n else 0.0,
        "mean_steps": mean(steps_vals),
        "mean_shop_decisions": mean(shop_vals),
        "mean_pack_decisions": mean(pack_vals),
        "mean_play_count": mean(play_vals),
        "mean_discard_count": mean(discard_vals),
        "error_records": error_records,
    }
    if config is not None:
        summary["config"] = config
    return summary


def evaluate_seeds(
    seeds: list[str],
    out_dir: Path,
    *,
    workers: int = 1,
    bc_checkpoint: str | Path = DEFAULT_BC_CHECKPOINT,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
    verify: bool = True,
    seeds_path: str | None = None,
    limit: int | None = None,
    tactics_factory: Callable[[], Any] | None = None,
    shop_factory: Callable[[], Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run seeds sequentially or across CPU workers and write games.jsonl.gz + summary.json."""
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_kwargs = {
        "max_steps": max_steps,
        "max_free_moves": max_free_moves,
        "verify": verify,
    }

    records: list[dict[str, Any]] = []
    if workers == 1 or len(seeds) <= 1:
        tactics = tactics_factory() if tactics_factory is not None else _default_tactics_factory()
        shop = shop_factory() if shop_factory is not None else _default_shop_factory(bc_checkpoint)
        for seed in seeds:
            try:
                rec = run_game(seed, tactics, shop, **run_kwargs)
            except Exception as exc:
                rec = _make_error_record(seed, f"{type(exc).__name__}: {exc}", run_kwargs)
            records.append(rec)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(
                str(bc_checkpoint),
                max_steps,
                max_free_moves,
                verify,
                tactics_factory,
                shop_factory,
            ),
        ) as ex:
            futures = [ex.submit(_run_seed_in_worker, s) for s in seeds]
            for seed, fut in zip(seeds, futures):
                try:
                    records.append(fut.result())
                except Exception as exc:
                    records.append(_make_error_record(seed, f"future {type(exc).__name__}: {exc}", run_kwargs))

    elapsed_s = round(time.perf_counter() - t0, 4)

    games_path = out_dir / "games.jsonl.gz"
    with gzip.open(games_path, "wt", encoding="utf-8", compresslevel=4) as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")

    config = {
        "seeds": seeds_path,
        "out": str(out_dir),
        "limit": limit,
        "workers": int(workers),
        "bc_checkpoint": str(bc_checkpoint),
        "max_steps": int(max_steps),
        "max_free_moves": int(max_free_moves),
        "verify": bool(verify),
        "elapsed_s": elapsed_s,
    }
    summary = summarize_records(records, config=config)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return records, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate BalatroZero blue-8 Tactics + BCShop controller.")
    ap.add_argument("--seeds", type=Path, required=True, help="JSON file containing list of string seeds.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for games.jsonl.gz and summary.json.")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on number of seeds to run.")
    ap.add_argument("--workers", type=int, default=1, help="Number of CPU worker processes (e.g. 1 or 3).")
    ap.add_argument("--bc-checkpoint", type=Path, default=DEFAULT_BC_CHECKPOINT, help="BCShop checkpoint path.")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Arena max steps per episode.")
    ap.add_argument("--max-free-moves", type=int, default=DEFAULT_MAX_FREE_MOVES, help="Arena max free moves in a row.")
    args = ap.parse_args(argv)

    seeds = load_seeds(args.seeds, limit=args.limit)
    _, summary = evaluate_seeds(
        seeds,
        args.out,
        workers=args.workers,
        bc_checkpoint=args.bc_checkpoint,
        max_steps=args.max_steps,
        max_free_moves=args.max_free_moves,
        verify=True,
        seeds_path=str(args.seeds),
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
