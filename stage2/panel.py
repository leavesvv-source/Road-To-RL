#!/usr/bin/env python3
"""Fixed 1,000-seed independent pilot panel evaluator and matched comparison CLI.

CLI:
    .venv/bin/python -m stage2.panel --arm baseline|plain|explore|compare

Reproduces ``results/stage2/pilot_seeds.json`` (1,000 seeds drawn with
``stage2.seeds.draw_unique_seeds(random.Random(314159), 1000, used)`` excluding
dev, smoke, rl, test, and the 500 archived blue-8 tape seeds), runs autonomous
evaluations via ``stage2.evaluate`` into ``results/stage2/panel/{arm}/``, and
performs matched per-seed comparisons (wins + Wilson 95% CI, exact McNemar, and
paired bootstrap 95% CI for mean blinds differences) using only the Python
standard library.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any

from stage2.seeds import (
    ALPHABET,
    DEFAULT_OUT_DIR,
    DEFAULT_TAPES_PATH,
    SEED_LENGTH,
    draw_unique_seeds,
    load_existing_tape_seeds,
)

ROOT = Path(__file__).resolve().parent.parent
STAGE2_DIR = DEFAULT_OUT_DIR
PILOT_SEEDS_REL = Path("results/stage2/pilot_seeds.json")
PILOT_SEEDS_PATH = ROOT / PILOT_SEEDS_REL
PANEL_REL = Path("results/stage2/panel")
PANEL_DIR = ROOT / PANEL_REL

PILOT_RNG_SEED = 314159
PILOT_SEED_COUNT = 1000
DEFAULT_WORKERS = 2
DEFAULT_BOOT_RESAMPLES = 10_000
DEFAULT_BOOT_SEED = 314159
WILSON_Z_95 = 1.959963984540054

EXCLUDED_POOL_FILES: tuple[str, ...] = (
    "dev_seeds.json",
    "smoke_seeds.json",
    "rl_seeds.json",
    "test_seeds.json",
)

ARM_ORDER: tuple[str, ...] = ("baseline", "plain", "explore")

ARM_CHECKPOINTS: dict[str, Path] = {
    "baseline": Path("results/pilot17/bc_pilot_seed17_best.pt"),
    "plain": Path("results/stage2/plain_100000/policy.pt"),
    "explore": Path("results/stage2/explore_100000/policy.pt"),
}

COMPARE_PAIRS: tuple[tuple[str, str], ...] = (
    ("plain", "baseline"),
    ("explore", "baseline"),
    ("explore", "plain"),
)


def _load_seed_list(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing seed pool file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(s, str) and s for s in data):
        raise ValueError(f"Invalid seed pool JSON list: {path}")
    return data


def load_excluded_seeds(
    stage2_dir: Path = STAGE2_DIR,
    tapes_path: Path = DEFAULT_TAPES_PATH,
) -> set[str]:
    """Return union of dev, smoke, rl, test, and the 500 archived blue-8 seeds."""
    excluded: set[str] = set(load_existing_tape_seeds(tapes_path))
    for filename in EXCLUDED_POOL_FILES:
        excluded.update(_load_seed_list(stage2_dir / filename))
    return excluded


def generate_pilot_seeds(
    stage2_dir: Path = STAGE2_DIR,
    tapes_path: Path = DEFAULT_TAPES_PATH,
) -> list[str]:
    """Deterministically draw the 1,000-seed independent pilot evaluation pool."""
    excluded = load_excluded_seeds(stage2_dir=stage2_dir, tapes_path=tapes_path)
    used = set(excluded)
    seeds = draw_unique_seeds(random.Random(PILOT_RNG_SEED), PILOT_SEED_COUNT, used)

    allowed = set(ALPHABET)
    if len(seeds) != PILOT_SEED_COUNT or len(set(seeds)) != PILOT_SEED_COUNT:
        raise ValueError(f"Expected {PILOT_SEED_COUNT} unique pilot seeds, got {len(set(seeds))}/{len(seeds)}")
    if set(seeds) & excluded:
        raise ValueError("Generated pilot seeds overlapped with excluded pools")
    for s in seeds:
        if len(s) != SEED_LENGTH or not set(s).issubset(allowed):
            raise ValueError(f"Invalid generated seed format: {s!r}")
    return seeds


def ensure_pilot_seeds(
    out_path: Path = PILOT_SEEDS_PATH,
    stage2_dir: Path = STAGE2_DIR,
    tapes_path: Path = DEFAULT_TAPES_PATH,
) -> list[str]:
    """Create ``results/stage2/pilot_seeds.json`` or verify it matches reproduction."""
    expected = generate_pilot_seeds(stage2_dir=stage2_dir, tapes_path=tapes_path)
    if out_path.is_file():
        existing = _load_seed_list(out_path)
        if existing != expected:
            raise ValueError(
                f"Existing {out_path} does not match deterministic pilot pool "
                f"(len={len(existing)} vs expected {len(expected)})"
            )
        return existing

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(expected, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return expected


def wilson_interval(wins: int, n: int, z: float = WILSON_Z_95) -> list[float]:
    """Two-sided 95% Wilson score interval for a binomial proportion (no scipy)."""
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_bootstrap_mean_diff(
    diffs: list[float],
    *,
    n_boot: int = DEFAULT_BOOT_RESAMPLES,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Per-seed paired bootstrap 95% percentile CI for mean(diffs) (no scipy)."""
    n = len(diffs)
    if n == 0:
        raise ValueError("Cannot bootstrap empty difference vector")
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = [sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot)]
    boots.sort()

    ci_lo = _quantile(boots, 0.025)
    ci_hi = _quantile(boots, 0.975)
    boot_mean = sum(boots) / n_boot
    boot_var = sum((x - boot_mean) ** 2 for x in boots) / max(1, n_boot - 1)
    boot_se = math.sqrt(boot_var)
    p_le = (sum(1 for x in boots if x <= 0.0) + 1) / (n_boot + 1)
    p_ge = (sum(1 for x in boots if x >= 0.0) + 1) / (n_boot + 1)
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "mean_diff": round(obs, 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "se": round(boot_se, 6),
        "p_two_sided": round(p_two_sided, 6),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def exact_mcnemar_p(b_only: int, a_only: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (no scipy)."""
    k = b_only + a_only
    if k == 0:
        return 1.0
    m = min(b_only, a_only)
    tail = sum(math.comb(k, i) for i in range(m + 1)) / (1 << k)
    return round(min(1.0, 2.0 * tail), 6)


def _is_win(rec: dict[str, Any]) -> bool:
    return rec.get("end_reason") == "won" and bool(rec.get("g_won")) and rec.get("final_phase") != "game_over"


def _load_arm_records(arm: str, pilot_seeds: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    arm_dir = PANEL_DIR / arm
    games_path = arm_dir / "games.jsonl.gz"
    if not games_path.is_file():
        raise FileNotFoundError(f"Missing evaluation games file for arm '{arm}': {games_path}")

    by_seed: dict[str, dict[str, Any]] = {}
    with gzip.open(games_path, "rt", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            seed = rec.get("seed")
            if not isinstance(seed, str) or not seed:
                raise ValueError(f"Arm '{arm}' line {line_no} missing valid seed")
            if seed in by_seed:
                raise ValueError(f"Arm '{arm}' has duplicate seed {seed!r}")
            by_seed[seed] = rec

    expected_set = set(pilot_seeds)
    actual_set = set(by_seed.keys())
    if actual_set != expected_set:
        missing = len(expected_set - actual_set)
        extra = len(actual_set - expected_set)
        raise ValueError(
            f"Arm '{arm}' seed mismatch against pilot_seeds.json: missing={missing}, extra={extra}"
        )

    summary_path = arm_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    return by_seed, summary


def _summarize_arm(
    arm: str,
    pilot_seeds: list[str],
    by_seed: dict[str, dict[str, Any]],
    summary_json: dict[str, Any] | None,
) -> dict[str, Any]:
    recs = [by_seed[s] for s in pilot_seeds]
    n = len(recs)
    wins = sum(1 for r in recs if _is_win(r))
    losses = sum(1 for r in recs if r.get("end_reason") == "lost")
    truncations = sum(1 for r in recs if r.get("end_reason") == "truncated")
    errors = sum(1 for r in recs if r.get("end_reason") == "error" or r.get("error") is not None)
    verified = sum(1 for r in recs if r.get("verified") is True)
    first_shop = sum(1 for r in recs if r.get("first_shop"))

    blinds = [int(r.get("blinds", 0)) for r in recs]
    antes = [int(r.get("ante", 0)) for r in recs]
    steps = [int(r.get("steps", 0)) for r in recs]

    ckpt = None
    if isinstance(summary_json, dict) and isinstance(summary_json.get("config"), dict):
        ckpt = summary_json["config"].get("bc_checkpoint")

    return {
        "arm": arm,
        "bc_checkpoint": ckpt or str(ARM_CHECKPOINTS[arm]),
        "n": n,
        "wins": wins,
        "losses": losses,
        "truncations": truncations,
        "errors": errors,
        "verified_count": verified,
        "unverified_count": n - verified,
        "win_rate": round(wins / n, 6) if n else 0.0,
        "wilson95": wilson_interval(wins, n),
        "mean_blinds": round(sum(blinds) / n, 6) if n else 0.0,
        "std_blinds": round(statistics.stdev(blinds), 6) if n > 1 else 0.0,
        "median_blinds": float(statistics.median(blinds)) if n else 0.0,
        "max_blinds": max(blinds) if n else 0,
        "mean_ante": round(sum(antes) / n, 6) if n else 0.0,
        "first_shop_count": first_shop,
        "first_shop_rate": round(first_shop / n, 6) if n else 0.0,
        "mean_steps": round(sum(steps) / n, 6) if n else 0.0,
    }


def _compare_pair(
    arm_b: str,
    arm_a: str,
    pilot_seeds: list[str],
    records_by_arm: dict[str, dict[str, dict[str, Any]]],
    *,
    n_boot: int,
    boot_seed: int,
) -> dict[str, Any]:
    n = len(pilot_seeds)
    rec_a = records_by_arm[arm_a]
    rec_b = records_by_arm[arm_b]

    win_a = [1 if _is_win(rec_a[s]) else 0 for s in pilot_seeds]
    win_b = [1 if _is_win(rec_b[s]) else 0 for s in pilot_seeds]
    win_diffs = [float(b - a) for a, b in zip(win_a, win_b)]

    both_won = sum(1 for a, b in zip(win_a, win_b) if a == 1 and b == 1)
    b_only_won = sum(1 for a, b in zip(win_a, win_b) if a == 0 and b == 1)
    a_only_won = sum(1 for a, b in zip(win_a, win_b) if a == 1 and b == 0)
    both_lost = sum(1 for a, b in zip(win_a, win_b) if a == 0 and b == 0)

    blinds_a = [int(rec_a[s].get("blinds", 0)) for s in pilot_seeds]
    blinds_b = [int(rec_b[s].get("blinds", 0)) for s in pilot_seeds]
    blinds_diffs = [float(b - a) for a, b in zip(blinds_a, blinds_b)]
    b_higher = sum(1 for d in blinds_diffs if d > 0)
    tied = sum(1 for d in blinds_diffs if d == 0)
    a_higher = sum(1 for d in blinds_diffs if d < 0)
    non_ties = b_higher + a_higher

    ante_a = [int(rec_a[s].get("ante", 0)) for s in pilot_seeds]
    ante_b = [int(rec_b[s].get("ante", 0)) for s in pilot_seeds]
    ante_diffs = [float(b - a) for a, b in zip(ante_a, ante_b)]

    wins_a_sum = sum(win_a)
    wins_b_sum = sum(win_b)

    blinds_boot = paired_bootstrap_mean_diff(blinds_diffs, n_boot=n_boot, seed=boot_seed)
    win_boot = paired_bootstrap_mean_diff(win_diffs, n_boot=n_boot, seed=boot_seed + 1)
    ante_boot = paired_bootstrap_mean_diff(ante_diffs, n_boot=n_boot, seed=boot_seed + 2)

    return {
        "arm_b": arm_b,
        "arm_a": arm_a,
        "direction": f"{arm_b} - {arm_a}",
        "n_paired": n,
        "wins": {
            "wins_a": wins_a_sum,
            "wins_b": wins_b_sum,
            "win_rate_a": round(wins_a_sum / n, 6),
            "win_rate_b": round(wins_b_sum / n, 6),
            "wilson95_a": wilson_interval(wins_a_sum, n),
            "wilson95_b": wilson_interval(wins_b_sum, n),
            "win_rate_diff": win_boot["mean_diff"],
            "paired_bootstrap_ci95": win_boot["ci95"],
            "both_won": both_won,
            "b_only_won": b_only_won,
            "a_only_won": a_only_won,
            "both_lost": both_lost,
            "exact_mcnemar_p": exact_mcnemar_p(b_only_won, a_only_won),
        },
        "blinds": {
            "mean_a": round(sum(blinds_a) / n, 6),
            "mean_b": round(sum(blinds_b) / n, 6),
            "mean_diff": blinds_boot["mean_diff"],
            "paired_bootstrap_ci95": blinds_boot["ci95"],
            "bootstrap_se": blinds_boot["se"],
            "bootstrap_p_two_sided": blinds_boot["p_two_sided"],
            "bootstrap_resamples": blinds_boot["n_boot"],
            "bootstrap_seed": blinds_boot["seed"],
            "b_higher": b_higher,
            "tied": tied,
            "a_higher": a_higher,
            "b_higher_rate_non_ties": round(b_higher / non_ties, 6) if non_ties else None,
            "b_higher_wilson95_non_ties": wilson_interval(b_higher, non_ties) if non_ties else None,
        },
        "ante": {
            "mean_a": round(sum(ante_a) / n, 6),
            "mean_b": round(sum(ante_b) / n, 6),
            "mean_diff": ante_boot["mean_diff"],
            "paired_bootstrap_ci95": ante_boot["ci95"],
        },
    }


def run_arm(arm: str, *, workers: int = DEFAULT_WORKERS) -> dict[str, Any]:
    """Ensure pilot seed pool exists, then evaluate ``arm`` via ``stage2.evaluate``."""
    ensure_pilot_seeds()
    ckpt_rel = ARM_CHECKPOINTS[arm]
    ckpt_abs = ROOT / ckpt_rel
    if not ckpt_abs.is_file():
        raise FileNotFoundError(
            f"Final checkpoint for arm '{arm}' not found: {ckpt_rel} "
            f"(intermediate checkpoints are intentionally not loaded)"
        )

    out_rel = PANEL_REL / arm
    cmd = [
        sys.executable,
        "-m",
        "stage2.evaluate",
        "--seeds",
        str(PILOT_SEEDS_REL),
        "--out",
        str(out_rel),
        "--workers",
        str(workers),
        "--bc-checkpoint",
        str(ckpt_rel),
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"

    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)

    summary_path = ROOT / out_rel / "summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def run_compare(
    *,
    n_boot: int = DEFAULT_BOOT_RESAMPLES,
    boot_seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Perform matched per-seed comparisons over completed panel arms."""
    pilot_seeds = ensure_pilot_seeds()

    records_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    missing_arms: list[str] = []

    for arm in ARM_ORDER:
        games_path = PANEL_DIR / arm / "games.jsonl.gz"
        if not games_path.is_file():
            missing_arms.append(arm)
            continue
        by_seed, summary_json = _load_arm_records(arm, pilot_seeds)
        records_by_arm[arm] = by_seed
        arm_summaries[arm] = _summarize_arm(arm, pilot_seeds, by_seed, summary_json)

    if len(records_by_arm) < 2:
        raise FileNotFoundError(
            f"Need at least 2 completed panel arms to compare; found {sorted(records_by_arm)}, "
            f"missing {missing_arms}"
        )

    pairwise: dict[str, dict[str, Any]] = {}
    for idx, (arm_b, arm_a) in enumerate(COMPARE_PAIRS):
        if arm_a in records_by_arm and arm_b in records_by_arm:
            key = f"{arm_b}_vs_{arm_a}"
            pairwise[key] = _compare_pair(
                arm_b,
                arm_a,
                pilot_seeds,
                records_by_arm,
                n_boot=n_boot,
                boot_seed=boot_seed + idx * 100,
            )

    report: dict[str, Any] = {
        "pilot_seeds_path": str(PILOT_SEEDS_REL),
        "n_seeds": len(pilot_seeds),
        "pilot_rng_seed": PILOT_RNG_SEED,
        "completed_arms": [a for a in ARM_ORDER if a in records_by_arm],
        "missing_arms": missing_arms,
        "arms": arm_summaries,
        "pairwise": pairwise,
    }

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_DIR / "comparison.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run or compare locked Stage-2 policies on the 1,000-seed independent pilot panel."
    )
    ap.add_argument(
        "--arm",
        choices=("baseline", "plain", "explore", "compare"),
        required=True,
        help="Evaluation arm to run, or 'compare' to write matched comparison.json.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"CPU worker processes for stage2.evaluate (default: {DEFAULT_WORKERS}).",
    )
    ap.add_argument(
        "--boot-resamples",
        type=int,
        default=DEFAULT_BOOT_RESAMPLES,
        help=f"Bootstrap resamples for compare mode (default: {DEFAULT_BOOT_RESAMPLES}).",
    )
    ap.add_argument(
        "--boot-seed",
        type=int,
        default=DEFAULT_BOOT_SEED,
        help=f"Bootstrap RNG seed for compare mode (default: {DEFAULT_BOOT_SEED}).",
    )
    args = ap.parse_args(argv)

    if args.arm == "compare":
        report = run_compare(n_boot=args.boot_resamples, boot_seed=args.boot_seed)
        print(json.dumps(report, indent=2))
        return 0

    run_arm(args.arm, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
