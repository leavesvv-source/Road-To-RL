#!/usr/bin/env python3
"""Generate reproducible, mutually disjoint Stage-2 Balatro seed pools.

Pools written to results/stage2/:
- dev_seeds.json   (200 seeds): development evaluation pool
- rl_seeds.json    (30,000 seeds): private RL training pool
- smoke_seeds.json (20 seeds): fast smoke-check pool
- test_seeds.json  (1,000 seeds): reserved final holdout pool (do not run tests on these)

All generated seeds are 16-character ASCII uppercase alphanumeric strings drawn
deterministically from ``random.Random(271828)`` and guaranteed disjoint from
each other and from all 500 game seeds in ``data/blue-8/tapes.jsonl.gz``.

IMPORTANT: Never pass game seeds (or hashes derived from them) as model inputs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TAPES_PATH = ROOT / "data" / "blue-8" / "tapes.jsonl.gz"
DEFAULT_OUT_DIR = ROOT / "results" / "stage2"

RNG_SEED = 271828
SEED_LENGTH = 16
ALPHABET = string.ascii_uppercase + string.digits

POOL_SPECS: tuple[tuple[str, int], ...] = (
    ("dev_seeds.json", 200),
    ("rl_seeds.json", 30_000),
    ("smoke_seeds.json", 20),
    ("test_seeds.json", 1_000),
)


def load_existing_tape_seeds(tapes_path: Path) -> set[str]:
    """Load all game seeds from the reference blue-8 tapes JSONL(.gz)."""
    if not tapes_path.is_file():
        raise FileNotFoundError(f"Missing reference tapes file: {tapes_path}")
    opener = gzip.open if tapes_path.suffix == ".gz" else open
    seeds: set[str] = set()
    row_count = 0
    with opener(tapes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row_count += 1
            rec = json.loads(line)
            seed = rec.get("seed")
            if not isinstance(seed, str) or not seed:
                raise ValueError(f"Invalid or missing seed at row {row_count} in {tapes_path}")
            seeds.add(seed)
    if row_count != 500 or len(seeds) != 500:
        raise ValueError(
            f"Expected 500 unique seeds in {tapes_path}, found {len(seeds)} unique across {row_count} rows"
        )
    return seeds


def draw_unique_seeds(rng: random.Random, count: int, used: set[str]) -> list[str]:
    """Draw ``count`` unique 16-char uppercase alphanumeric seeds not in ``used``."""
    out: list[str] = []
    while len(out) < count:
        candidate = "".join(rng.choices(ALPHABET, k=SEED_LENGTH))
        if candidate in used:
            continue
        used.add(candidate)
        out.append(candidate)
    return out


def validate_pools(pools: dict[str, list[str]], excluded_seeds: set[str]) -> None:
    """Verify exact sizes, character format, and full pairwise disjointness."""
    allowed = set(ALPHABET)
    seen_all: set[str] = set(excluded_seeds)
    expected_total = len(excluded_seeds)

    for filename, expected_count in POOL_SPECS:
        seeds = pools[filename]
        if len(seeds) != expected_count:
            raise ValueError(f"{filename}: expected {expected_count} seeds, got {len(seeds)}")
        expected_total += expected_count
        for s in seeds:
            if not isinstance(s, str) or len(s) != SEED_LENGTH or not set(s).issubset(allowed):
                raise ValueError(f"{filename}: invalid seed format {s!r}")
            if s in seen_all:
                raise ValueError(f"{filename}: duplicate/overlapping seed detected: {s!r}")
            seen_all.add(s)

    if len(seen_all) != expected_total:
        raise ValueError(f"Total unique seed count mismatch: {len(seen_all)} != {expected_total}")


def generate_seed_pools(tapes_path: Path, out_dir: Path) -> dict[str, list[str]]:
    """Generate, validate, and write all Stage-2 seed JSON files."""
    excluded_seeds = load_existing_tape_seeds(tapes_path)
    used: set[str] = set(excluded_seeds)
    rng = random.Random(RNG_SEED)

    pools: dict[str, list[str]] = {}
    for filename, count in POOL_SPECS:
        pools[filename] = draw_unique_seeds(rng, count, used)

    validate_pools(pools, excluded_seeds)

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, _ in POOL_SPECS:
        out_path = out_dir / filename
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(pools[filename], fh, ensure_ascii=True, indent=2)
            fh.write("\n")

    return pools


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate reproducible disjoint Stage-2 seed pools."
    )
    parser.add_argument(
        "--tapes",
        type=Path,
        default=DEFAULT_TAPES_PATH,
        help="Path to existing blue-8 tapes JSONL(.gz) whose seeds must be excluded.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated seed JSON files.",
    )
    args = parser.parse_args(argv)

    pools = generate_seed_pools(args.tapes, args.out_dir)
    for filename, _ in POOL_SPECS:
        seeds = pools[filename]
        print(f"[OK] {args.out_dir / filename}: {len(seeds)} seeds (first={seeds[0]}, last={seeds[-1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
