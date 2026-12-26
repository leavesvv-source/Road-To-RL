#!/usr/bin/env python3
"""Local persistent-pool checkpoint evaluator and streaming curve monitor for Stage 3.

CLI:
    .venv/bin/python -m stage3.monitor \\
        --root results/stage3 --steps 1000000 --every 50000 --workers 2 --poll 10

Watches ``{root}/{arm}/policy_{step:07d}.pt`` for atomic checkpoints across arms
(default: ``plain``, ``explore``), evaluates every checkpoint on ``dev_seeds.json``
into ``{root}/{arm}/eval_{step:07d}/{summary.json,games.jsonl.gz}``, evaluates both
final ``--steps`` policies on ``pilot_seeds.json`` into
``{root}/{arm}/panel/{summary.json,games.jsonl.gz}`` (never touching test seeds),
prioritizes dev evaluations ahead of panel evaluations, skips already verified
complete jobs on resume, and atomically streams ``{root}/curve.json`` after each job
and on restart.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import stat
import sys
import time
from typing import Any, Callable

# Enforce single-threaded BLAS/OpenMP before torch work to avoid training contention.
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

import torch

from stage2.control import (
    BCShop,
    DEFAULT_MAX_FREE_MOVES,
    DEFAULT_MAX_STEPS,
    run_game,
)
from stage2.evaluate import _make_error_record, load_seeds, summarize_records

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = Path("results/stage3")
DEFAULT_DEV_SEEDS = Path("results/stage2/dev_seeds.json")
DEFAULT_PILOT_SEEDS = Path("results/stage2/pilot_seeds.json")
DEFAULT_ARMS: tuple[str, ...] = ("plain", "explore")
WILSON_Z_95 = 1.959963984540054

# Per-worker persistent state (initialized once per worker process).
_WORKER_TACTICS: Any = None
_WORKER_SHOP: Any = None
_WORKER_CKPT_KEY: tuple[str, int, int] | None = None


class VerificationError(RuntimeError):
    """Raised when an evaluation output fails sample-count or tape verification checks."""


@dataclass(frozen=True)
class EvalJob:
    arm: str
    step: int
    split: str  # "dev" or "panel"
    checkpoint: Path
    out_dir: Path
    seeds_path: Path
    seeds: tuple[str, ...]

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.arm, self.step, self.split)


def _rel_str(path: Path) -> str:
    """Return path relative to repository root when inside it, else str(path)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _guard_not_test_seeds(path: Path) -> None:
    """Refuse any seed file that looks like a held-out test seed split."""
    name = path.name.lower()
    if name == "test_seeds.json" or "test_seed" in name:
        raise ValueError(f"Refusing to evaluate on held-out test seeds file: {path}")


def expected_steps(total_steps: int, every: int) -> list[int]:
    """Return sorted checkpoint steps [every, 2*every, ..., total_steps]."""
    if total_steps < 1:
        raise ValueError(f"--steps must be >= 1, got {total_steps}")
    if every < 1:
        raise ValueError(f"--every must be >= 1, got {every}")
    steps = list(range(every, total_steps + 1, every))
    if not steps or steps[-1] != total_steps:
        steps.append(total_steps)
    return steps


def wilson_interval(wins: int, n: int, z: float = WILSON_Z_95) -> list[float]:
    """Two-sided 95% Wilson score interval for a binomial proportion (stdlib only)."""
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def ante_reach_counts(ante_histogram: dict[str, Any]) -> tuple[int, int]:
    """Return (count reaching Ante >= 5, count reaching Ante >= 8) from ante_histogram."""
    reach5 = 0
    reach8 = 0
    for k, cnt in ante_histogram.items():
        ante = int(k)
        c = int(cnt)
        if ante >= 5:
            reach5 += c
        if ante >= 8:
            reach8 += c
    return reach5, reach8


def enrich_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Attach Wilson 95% CI and Ante 5/8 reach metrics while keeping stage2.evaluate schema."""
    n = int(summary.get("n", 0))
    wins = int(summary.get("wins", 0))
    ante_hist = summary.get("ante_histogram") or {}
    reach5, reach8 = ante_reach_counts(ante_hist)
    summary["wilson95"] = wilson_interval(wins, n)
    summary["reach_ante5_count"] = reach5
    summary["reach_ante5_rate"] = round(reach5 / n, 6) if n else 0.0
    summary["reach_ante8_count"] = reach8
    summary["reach_ante8_rate"] = round(reach8 / n, 6) if n else 0.0
    return summary


def make_tactics() -> Any:
    """Instantiate Tactics or FastTactics (when BALATRO_FAST=1) on single CPU thread."""
    torch.set_num_threads(1)
    if os.environ.get("BALATRO_FAST") == "1":
        try:
            from stage3.fast_tactics import FastTactics

            return FastTactics()
        except ModuleNotFoundError as exc:
            if exc.name != "stage3.fast_tactics":
                raise
            print(
                "[monitor] BALATRO_FAST=1 set but stage3.fast_tactics not found; falling back to stage2.tactics.Tactics",
                file=sys.stderr,
                flush=True,
            )
    from stage2.tactics import Tactics

    return Tactics()


def _configure_worker_threads() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _init_worker() -> None:
    global _WORKER_TACTICS, _WORKER_SHOP, _WORKER_CKPT_KEY
    _configure_worker_threads()
    _WORKER_TACTICS = make_tactics()
    _WORKER_SHOP = None
    _WORKER_CKPT_KEY = None


def _run_seed_worker(
    seed: str,
    ckpt_path: str,
    ckpt_mtime_ns: int,
    ckpt_size: int,
    max_steps: int,
    max_free_moves: int,
    verify: bool,
) -> dict[str, Any]:
    global _WORKER_SHOP, _WORKER_CKPT_KEY
    run_kwargs = {
        "max_steps": max_steps,
        "max_free_moves": max_free_moves,
        "verify": verify,
    }
    try:
        key = (ckpt_path, ckpt_mtime_ns, ckpt_size)
        if _WORKER_SHOP is None or _WORKER_CKPT_KEY != key:
            _WORKER_SHOP = BCShop(checkpoint=ckpt_path)
            _WORKER_CKPT_KEY = key
        return run_game(seed, _WORKER_TACTICS, _WORKER_SHOP, **run_kwargs)
    except Exception as exc:
        return _make_error_record(seed, f"worker {type(exc).__name__}: {exc}", run_kwargs)


def _probe_checkpoint(ckpt_path: Path) -> tuple[str, int, int]:
    """Verify checkpoint exists, is non-empty, and loads cleanly as BCShop."""
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            st = ckpt_path.stat()
            if st.st_size <= 0:
                raise OSError(f"Checkpoint is empty: {ckpt_path}")
            # Validate weight deserialization before dispatching worker tasks.
            BCShop(checkpoint=ckpt_path)
            return (str(ckpt_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
        except (OSError, EOFError, RuntimeError, ValueError, KeyError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"Failed to load checkpoint {ckpt_path} as BCShop: {last_exc}") from last_exc


class PersistentEvalPool:
    """Persistent CPU worker pool that keeps Tactics loaded and reloads BCShop per checkpoint."""

    def __init__(
        self,
        workers: int = 2,
        *,
        tactics_factory: Callable[[], Any] | None = None,
        shop_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError(f"--workers must be >= 1, got {workers}")
        self.workers = int(workers)
        self._tactics_factory = tactics_factory
        self._shop_factory = shop_factory
        self._executor: ProcessPoolExecutor | None = None
        self._local_tactics: Any = None
        self._local_shop: Any = None
        self._local_ckpt_key: tuple[str, int, int] | None = None

    def _ensure_pool(self) -> ProcessPoolExecutor:
        if self._executor is None:
            ctx = mp.get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=ctx,
                initializer=_init_worker,
            )
        return self._executor

    def _use_in_process(self) -> bool:
        return (
            self.workers == 1
            or self._tactics_factory is not None
            or self._shop_factory is not None
        )

    def evaluate(
        self,
        checkpoint: Path,
        seeds: list[str] | tuple[str, ...],
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
        verify: bool = True,
    ) -> list[dict[str, Any]]:
        """Evaluate all seeds for a single checkpoint, reusing persistent workers."""
        torch.set_num_threads(1)
        run_kwargs = {
            "max_steps": int(max_steps),
            "max_free_moves": int(max_free_moves),
            "verify": bool(verify),
        }

        if self._use_in_process():
            if self._local_tactics is None:
                self._local_tactics = (
                    self._tactics_factory() if self._tactics_factory is not None else make_tactics()
                )
            st = checkpoint.stat()
            key = (str(checkpoint.resolve()), int(st.st_mtime_ns), int(st.st_size))
            if self._local_shop is None or self._local_ckpt_key != key:
                self._local_shop = (
                    self._shop_factory(checkpoint)
                    if self._shop_factory is not None
                    else BCShop(checkpoint=checkpoint)
                )
                self._local_ckpt_key = key

            records: list[dict[str, Any]] = []
            for seed in seeds:
                try:
                    rec = run_game(seed, self._local_tactics, self._local_shop, **run_kwargs)
                except Exception as exc:
                    rec = _make_error_record(seed, f"{type(exc).__name__}: {exc}", run_kwargs)
                records.append(rec)
            return records

        ckpt_str, mtime_ns, size = _probe_checkpoint(checkpoint)
        ex = self._ensure_pool()
        futures = [
            ex.submit(
                _run_seed_worker,
                seed,
                ckpt_str,
                mtime_ns,
                size,
                int(max_steps),
                int(max_free_moves),
                bool(verify),
            )
            for seed in seeds
        ]
        records = []
        for seed, fut in zip(seeds, futures):
            try:
                records.append(fut.result())
            except Exception as exc:
                records.append(_make_error_record(seed, f"future {type(exc).__name__}: {exc}", run_kwargs))
        return records

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._local_tactics = None
        self._local_shop = None
        self._local_ckpt_key = None

    def __enter__(self) -> PersistentEvalPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def validate_records_and_summary(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    expected_seeds: list[str] | tuple[str, ...],
    *,
    context: str,
) -> None:
    """Strictly verify sample counts, seed alignment, zero errors, and 100% tape verification."""
    expected_n = len(expected_seeds)
    if len(records) != expected_n:
        raise VerificationError(f"{context}: record count {len(records)} != expected {expected_n}")

    actual_seeds = [r.get("seed") for r in records]
    if actual_seeds != list(expected_seeds):
        if set(actual_seeds) != set(expected_seeds) or len(set(actual_seeds)) != expected_n:
            raise VerificationError(
                f"{context}: seed set mismatch (unique={len(set(actual_seeds))}, expected={expected_n})"
            )
        raise VerificationError(f"{context}: seed order mismatch against expected seeds list")

    if int(summary.get("n", -1)) != expected_n:
        raise VerificationError(f"{context}: summary.n={summary.get('n')} != expected {expected_n}")

    wins = int(summary.get("wins", 0))
    losses = int(summary.get("losses", 0))
    truncations = int(summary.get("truncations", 0))
    errors = int(summary.get("errors", 0))
    if wins + losses + truncations + errors != expected_n:
        raise VerificationError(
            f"{context}: outcome sum {wins}+{losses}+{truncations}+{errors} != {expected_n}"
        )
    if errors != 0 or summary.get("error_records"):
        raise VerificationError(
            f"{context}: evaluation had {errors} error(s): {summary.get('error_records', [])[:3]}"
        )

    verified_count = int(summary.get("verified_count", 0))
    unverified_count = int(summary.get("unverified_count", expected_n))
    if verified_count != expected_n or unverified_count != 0:
        raise VerificationError(
            f"{context}: verification incomplete ({verified_count}/{expected_n} verified, "
            f"{unverified_count} unverified)"
        )

    bad_records = [
        r.get("seed")
        for r in records
        if r.get("verified") is not True
        or r.get("end_reason") == "error"
        or r.get("error") is not None
    ]
    if bad_records:
        raise VerificationError(
            f"{context}: {len(bad_records)} record(s) failed verification/error checks (first: {bad_records[:3]})"
        )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_games_gz(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as fh:
            for rec in records:
                fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def verify_existing_job(job: EvalJob) -> dict[str, Any] | None:
    """Inspect an existing job output directory for resume.

    Returns the verified summary dict if complete, ``None`` if not yet completed
    (missing ``summary.json``), or raises ``VerificationError`` if ``summary.json``
    exists but fails sample-count, seed-match, or verification checks.
    """
    summary_path = job.out_dir / "summary.json"
    games_path = job.out_dir / "games.jsonl.gz"

    if not summary_path.is_file():
        return None

    context = f"resume {job.arm}/{job.split}/step={job.step} ({job.out_dir})"
    if not games_path.is_file():
        raise VerificationError(f"{context}: summary.json exists but games.jsonl.gz is missing")

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise VerificationError(f"{context}: failed to parse summary.json: {exc}") from exc
    if not isinstance(summary, dict):
        raise VerificationError(f"{context}: summary.json is not a JSON object")

    expected_n = len(job.seeds)
    records: list[dict[str, Any]] = []
    try:
        with gzip.open(games_path, "rt", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise VerificationError(f"{context}: games.jsonl.gz line {line_no} is not a JSON object")
                records.append(rec)
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError(f"{context}: failed to read games.jsonl.gz: {exc}") from exc

    validate_records_and_summary(records, summary, job.seeds, context=context)

    # Cross-check summary counts against games.jsonl.gz records.
    rec_wins = sum(1 for r in records if r.get("end_reason") == "won")
    rec_losses = sum(1 for r in records if r.get("end_reason") == "lost")
    rec_truncs = sum(1 for r in records if r.get("end_reason") == "truncated")
    if (
        int(summary.get("wins", -1)) != rec_wins
        or int(summary.get("losses", -1)) != rec_losses
        or int(summary.get("truncations", -1)) != rec_truncs
    ):
        raise VerificationError(
            f"{context}: summary outcome counts mismatch games.jsonl.gz "
            f"(summary={summary.get('wins')}/{summary.get('losses')}/{summary.get('truncations')} "
            f"vs games={rec_wins}/{rec_losses}/{rec_truncs})"
        )
    if int(summary.get("n", -1)) != expected_n:
        raise VerificationError(f"{context}: summary.n mismatch")

    return enrich_summary(summary)


def build_curve_record(job: EvalJob, summary: dict[str, Any]) -> dict[str, Any]:
    """Build a flat curve.json record from a verified job and summary."""
    enriched = enrich_summary(dict(summary))
    w = enriched["wilson95"]
    cfg = enriched.get("config") if isinstance(enriched.get("config"), dict) else {}
    return {
        "arm": job.arm,
        "step": int(job.step),
        "split": job.split,
        "checkpoint": _rel_str(job.checkpoint),
        "out_dir": _rel_str(job.out_dir),
        "seeds": _rel_str(job.seeds_path),
        "n": int(enriched["n"]),
        "wins": int(enriched["wins"]),
        "losses": int(enriched["losses"]),
        "truncations": int(enriched["truncations"]),
        "errors": int(enriched["errors"]),
        "verified_count": int(enriched["verified_count"]),
        "win_rate": float(enriched["win_rate"]),
        "wilson95": [float(w[0]), float(w[1])],
        "wilson95_low": float(w[0]),
        "wilson95_high": float(w[1]),
        "mean_blinds": float(enriched["mean_blinds"]),
        "median_blinds": float(enriched["median_blinds"]),
        "max_blinds": int(enriched["max_blinds"]),
        "mean_ante": float(enriched["mean_ante"]),
        "ante_histogram": enriched["ante_histogram"],
        "first_shop_count": int(enriched["first_shop_count"]),
        "first_shop_rate": float(enriched["first_shop_rate"]),
        "reach_ante5_count": int(enriched["reach_ante5_count"]),
        "reach_ante5_rate": float(enriched["reach_ante5_rate"]),
        "reach_ante8_count": int(enriched["reach_ante8_count"]),
        "reach_ante8_rate": float(enriched["reach_ante8_rate"]),
        "mean_steps": float(enriched["mean_steps"]),
        "elapsed_s": float(cfg.get("elapsed_s", 0.0)),
    }


def write_curve(
    root: Path,
    completed: dict[tuple[str, int, str], tuple[EvalJob, dict[str, Any]]],
    arms: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    """Atomically write streaming root/curve.json sorted by (split_order, step, arm_order)."""
    split_order = {"dev": 0, "panel": 1}
    arm_order = {a: i for i, a in enumerate(arms)}
    items = sorted(
        completed.values(),
        key=lambda pair: (
            split_order.get(pair[0].split, 99),
            pair[0].step,
            arm_order.get(pair[0].arm, 99),
            pair[0].arm,
        ),
    )
    rows = [build_curve_record(job, summary) for job, summary in items]
    _atomic_write_text(root / "curve.json", json.dumps(rows, indent=2) + "\n")
    return rows


def build_jobs(
    root: Path,
    *,
    arms: list[str] | tuple[str, ...],
    steps: int,
    every: int,
    dev_seeds_path: Path,
    dev_seeds: list[str],
    pilot_seeds_path: Path,
    pilot_seeds: list[str],
) -> tuple[list[EvalJob], list[EvalJob]]:
    """Construct ordered (dev_jobs, panel_jobs) for all arms and expected steps."""
    dev_tuple = tuple(dev_seeds)
    pilot_tuple = tuple(pilot_seeds)
    step_list = expected_steps(steps, every)

    dev_jobs: list[EvalJob] = []
    for step in step_list:
        for arm in arms:
            dev_jobs.append(
                EvalJob(
                    arm=arm,
                    step=step,
                    split="dev",
                    checkpoint=root / arm / f"policy_{step:07d}.pt",
                    out_dir=root / arm / f"eval_{step:07d}",
                    seeds_path=dev_seeds_path,
                    seeds=dev_tuple,
                )
            )

    panel_jobs: list[EvalJob] = []
    for arm in arms:
        panel_jobs.append(
            EvalJob(
                arm=arm,
                step=steps,
                split="panel",
                checkpoint=root / arm / f"policy_{steps:07d}.pt",
                out_dir=root / arm / "panel",
                seeds_path=pilot_seeds_path,
                seeds=pilot_tuple,
            )
        )
    return dev_jobs, panel_jobs


def run_job(
    job: EvalJob,
    pool: PersistentEvalPool,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
) -> dict[str, Any]:
    """Run one evaluation job, strictly verify outputs, and atomically persist artifacts."""
    t0 = time.perf_counter()
    records = pool.evaluate(
        job.checkpoint,
        job.seeds,
        max_steps=max_steps,
        max_free_moves=max_free_moves,
        verify=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)

    config = {
        "seeds": _rel_str(job.seeds_path),
        "out": _rel_str(job.out_dir),
        "limit": None,
        "workers": int(pool.workers),
        "bc_checkpoint": _rel_str(job.checkpoint),
        "max_steps": int(max_steps),
        "max_free_moves": int(max_free_moves),
        "verify": True,
        "elapsed_s": elapsed_s,
    }
    summary = enrich_summary(summarize_records(records, config=config))

    context = f"{job.arm}/{job.split}/step={job.step}"
    validate_records_and_summary(records, summary, job.seeds, context=context)

    job.out_dir.mkdir(parents=True, exist_ok=True)
    # Write games.jsonl.gz first, then summary.json last so summary.json commits completion atomically.
    _atomic_write_games_gz(job.out_dir / "games.jsonl.gz", records)
    _atomic_write_text(job.out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def _checkpoint_ready(path: Path) -> bool:
    """Return True if path exists as a non-empty regular file (following symlinks)."""
    try:
        st = path.stat()
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def _select_next_ready_job(
    dev_jobs: list[EvalJob],
    panel_jobs: list[EvalJob],
    completed: dict[tuple[str, int, str], tuple[EvalJob, dict[str, Any]]],
) -> EvalJob | None:
    """Return next runnable job, strictly prioritizing all ready dev jobs before panel jobs."""
    for job in dev_jobs:
        if job.key in completed:
            continue
        if _checkpoint_ready(job.checkpoint):
            return job
    for job in panel_jobs:
        if job.key in completed:
            continue
        if _checkpoint_ready(job.checkpoint):
            return job
    return None


def _format_job_log(job: EvalJob, summary: dict[str, Any]) -> str:
    w = summary["wilson95"]
    elapsed = summary.get("config", {}).get("elapsed_s", 0.0)
    return (
        f"[monitor] done arm={job.arm} split={job.split} step={job.step} "
        f"n={summary['n']} wins={summary['wins']} win_rate={summary['win_rate']:.4f} "
        f"wilson95=[{w[0]:.4f},{w[1]:.4f}] mean_blinds={summary['mean_blinds']:.3f} "
        f"ante5+={summary['reach_ante5_rate']:.4f} ante8+={summary['reach_ante8_rate']:.4f} "
        f"first_shop={summary['first_shop_rate']:.4f} "
        f"verified={summary['verified_count']}/{summary['n']} elapsed={elapsed:.1f}s"
    )


def run_monitor(
    *,
    root: Path = DEFAULT_ROOT,
    steps: int = 1_000_000,
    every: int = 50_000,
    workers: int = 2,
    poll: float = 10.0,
    arms: list[str] | tuple[str, ...] = DEFAULT_ARMS,
    dev_seeds_path: Path = DEFAULT_DEV_SEEDS,
    pilot_seeds_path: Path = DEFAULT_PILOT_SEEDS,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
    once: bool = False,
    tactics_factory: Callable[[], Any] | None = None,
    shop_factory: Callable[[Path], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run the local checkpoint monitor loop until all jobs complete (or --once finishes)."""
    if poll < 0:
        raise ValueError(f"--poll must be >= 0, got {poll}")
    if not arms:
        raise ValueError("--arms must be non-empty")

    _guard_not_test_seeds(dev_seeds_path)
    _guard_not_test_seeds(pilot_seeds_path)
    dev_seeds = load_seeds(dev_seeds_path)
    pilot_seeds = load_seeds(pilot_seeds_path)

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    dev_jobs, panel_jobs = build_jobs(
        root,
        arms=arms,
        steps=steps,
        every=every,
        dev_seeds_path=dev_seeds_path,
        dev_seeds=dev_seeds,
        pilot_seeds_path=pilot_seeds_path,
        pilot_seeds=pilot_seeds,
    )
    all_jobs = dev_jobs + panel_jobs
    total_jobs = len(all_jobs)

    # Resume: scan existing completed jobs, verify strictly, and emit curve.json immediately.
    completed: dict[tuple[str, int, str], tuple[EvalJob, dict[str, Any]]] = {}
    for job in all_jobs:
        existing = verify_existing_job(job)
        if existing is not None:
            completed[job.key] = (job, existing)

    curve = write_curve(root, completed, arms)
    print(
        f"[monitor] start root={_rel_str(root)} steps={steps} every={every} "
        f"workers={workers} poll={poll}s arms={list(arms)} "
        f"fast={os.environ.get('BALATRO_FAST', '0')} resumed={len(completed)}/{total_jobs}",
        flush=True,
    )

    if len(completed) == total_jobs:
        print(
            f"[monitor] all {total_jobs} jobs already verified complete; "
            f"curve updated at {_rel_str(root / 'curve.json')}",
            flush=True,
        )
        return curve

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if signal.getsignal(signal.SIGTERM) is not None:
        try:
            signal.signal(signal.SIGTERM, _handle_signal)
        except ValueError:
            pass

    try:
        with PersistentEvalPool(
            workers=workers,
            tactics_factory=tactics_factory,
            shop_factory=shop_factory,
        ) as pool:
            while not stop_requested:
                job = _select_next_ready_job(dev_jobs, panel_jobs, completed)
                if job is not None:
                    summary = run_job(
                        job,
                        pool,
                        max_steps=max_steps,
                        max_free_moves=max_free_moves,
                    )
                    completed[job.key] = (job, summary)
                    curve = write_curve(root, completed, arms)
                    print(_format_job_log(job, summary), flush=True)
                    if len(completed) == total_jobs:
                        print(
                            f"[monitor] all {total_jobs} jobs verified complete; "
                            f"curve written to {_rel_str(root / 'curve.json')}",
                            flush=True,
                        )
                        return curve
                    # Immediately re-scan without sleeping so dev checkpoints stay prioritized.
                    continue

                if once:
                    print(
                        f"[monitor] --once finished ({len(completed)}/{total_jobs} complete)",
                        flush=True,
                    )
                    return curve

                time.sleep(poll)
    except KeyboardInterrupt:
        print(f"[monitor] interrupted ({len(completed)}/{total_jobs} complete)", flush=True)
    finally:
        try:
            signal.signal(signal.SIGTERM, prev_sigterm)
        except (ValueError, TypeError):
            pass

    return curve


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Watch Stage 3 plain/explore checkpoints and stream dev + panel evaluations."
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Stage 3 root directory.")
    ap.add_argument("--steps", type=int, default=1_000_000, help="Final training step count.")
    ap.add_argument("--every", type=int, default=50_000, help="Checkpoint interval in steps.")
    ap.add_argument("--workers", type=int, default=2, help="Persistent CPU worker processes.")
    ap.add_argument("--poll", type=float, default=10.0, help="Polling interval in seconds.")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=list(DEFAULT_ARMS),
        help="Arm subdirectories under --root (default: plain explore).",
    )
    ap.add_argument("--dev-seeds", type=Path, default=DEFAULT_DEV_SEEDS, help="Fixed dev seed pool JSON.")
    ap.add_argument(
        "--pilot-seeds",
        type=Path,
        default=DEFAULT_PILOT_SEEDS,
        help="Fixed paired pilot panel seed pool JSON (never test_seeds).",
    )
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Arena max steps per episode.")
    ap.add_argument(
        "--max-free-moves",
        type=int,
        default=DEFAULT_MAX_FREE_MOVES,
        help="Arena max consecutive free moves.",
    )
    ap.add_argument(
        "--once",
        action="store_true",
        help="Evaluate all currently ready jobs once and exit without polling.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_monitor(
        root=args.root,
        steps=args.steps,
        every=args.every,
        workers=args.workers,
        poll=args.poll,
        arms=args.arms,
        dev_seeds_path=args.dev_seeds,
        pilot_seeds_path=args.pilot_seeds,
        max_steps=args.max_steps,
        max_free_moves=args.max_free_moves,
        once=args.once,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
