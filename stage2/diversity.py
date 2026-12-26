#!/usr/bin/env python3
"""Secondary endpoint analysis: Joker build diversity at Ante 3 first fight.

Compares matched baseline, plain, and explore rollouts on the common subset of
seeds where all three arms reach the first ``SelectBlind`` in Ante 3.

CLI:
    .venv/bin/python -m stage2.diversity
        Reads  results/stage2/panel/{baseline,plain,explore}/games.jsonl.gz
        Writes results/stage2/panel/diversity.json

    .venv/bin/python -m stage2.diversity --smoke
        Reads  results/stage2/{baseline,plain_8192/eval,explore_8192/eval}/games.jsonl.gz
        Writes results/stage2/diversity_smoke.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import statistics
import time
from typing import Any

from jackdaw.core.game import Game

ROOT = Path(__file__).resolve().parent.parent
ARM_ORDER: tuple[str, ...] = ("baseline", "plain", "explore")
COMPARE_PAIRS: tuple[tuple[str, str], ...] = (
    ("plain", "baseline"),
    ("explore", "baseline"),
    ("explore", "plain"),
)
TARGET_ANTE = 3

PANEL_INPUT_RELS: dict[str, Path] = {
    "baseline": Path("results/stage2/panel/baseline/games.jsonl.gz"),
    "plain": Path("results/stage2/panel/plain/games.jsonl.gz"),
    "explore": Path("results/stage2/panel/explore/games.jsonl.gz"),
}
PANEL_OUT_REL = Path("results/stage2/panel/diversity.json")

SMOKE_INPUT_RELS: dict[str, Path] = {
    "baseline": Path("results/stage2/baseline/games.jsonl.gz"),
    "plain": Path("results/stage2/plain_8192/eval/games.jsonl.gz"),
    "explore": Path("results/stage2/explore_8192/eval/games.jsonl.gz"),
}
SMOKE_OUT_REL = Path("results/stage2/diversity_smoke.json")


@dataclass(frozen=True)
class Ante3State:
    """State snapshot immediately after the first SelectBlind in Ante 3."""

    seed: str
    joker_keys: tuple[str, ...]
    cash: int
    blind_key: str


def state_unordered_pairs(joker_keys: tuple[str, ...] | list[str]) -> set[tuple[str, str]]:
    """Return distinct unordered joker-key pairs present in a single state.

    - Ignores joker order: (a, b) and (b, a) normalize to (min, max).
    - Allows (x, x) when two distinct occupied slots hold the same joker key x.
    - Excludes duplicate occurrences of the same pair within the same state.
    """
    pairs: set[tuple[str, str]] = set()
    n = len(joker_keys)
    for i in range(n):
        ki = joker_keys[i]
        for j in range(i + 1, n):
            kj = joker_keys[j]
            pairs.add((ki, kj) if ki <= kj else (kj, ki))
    return pairs


def simpson_without_replacement(pair_counts: Counter[tuple[str, str]]) -> float | None:
    """Probability that two randomly selected pair occurrences without replacement differ.

    Returns 1 - sum_p c_p * (c_p - 1) / (N * (N - 1)) for N = sum_p c_p >= 2,
    or None if N < 2.
    """
    n_total = sum(pair_counts.values())
    if n_total < 2:
        return None
    same_draws = sum(c * (c - 1) for c in pair_counts.values())
    return 1.0 - (same_draws / (n_total * (n_total - 1)))


def extract_first_ante3_fight(rec: dict[str, Any], *, target_ante: int = TARGET_ANTE) -> Ante3State | None:
    """Replay a tape via Game.new and stop right after the first SelectBlind in target_ante."""
    seed = str(rec["seed"])
    tape = rec.get("tape") or []
    if not tape:
        return None

    g = Game.new(str(rec["back"]), int(rec["stake"]), seed)
    for step_idx, move in enumerate(tape):
        pre_phase = g.phase.value
        act = str(move[0]) if move else ""
        try:
            g.step(move)
        except Exception as exc:
            raise RuntimeError(
                f"Replay failed for seed={seed!r} at step={step_idx}, move={move!r}: {exc}"
            ) from exc

        if (
            pre_phase == "blind_select"
            and act == "SelectBlind"
            and g.phase.value == "selecting_hand"
            and int(g.ante) == target_ante
        ):
            joker_keys = tuple(str(getattr(j, "key", "__unknown__")) for j in g.jokers)
            blind_key = str(getattr(g.blind, "key", "") or "")
            return Ante3State(
                seed=seed,
                joker_keys=joker_keys,
                cash=int(g.dollars),
                blind_key=blind_key,
            )

    return None


def load_arm_ante3_states(
    arm: str,
    games_path: Path,
    *,
    target_ante: int = TARGET_ANTE,
) -> tuple[list[str], dict[str, Ante3State]]:
    """Load an arm's games.jsonl.gz and extract Ante 3 first-fight states by seed."""
    if not games_path.is_file():
        raise FileNotFoundError(f"Missing games file for arm '{arm}': {games_path}")

    seed_order: list[str] = []
    seen_seeds: set[str] = set()
    states: dict[str, Ante3State] = {}

    with gzip.open(games_path, "rt", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            seed = rec.get("seed")
            if not isinstance(seed, str) or not seed:
                raise ValueError(f"Arm '{arm}' line {line_no} missing valid seed")
            if seed in seen_seeds:
                raise ValueError(f"Arm '{arm}' has duplicate seed {seed!r}")
            seen_seeds.add(seed)
            seed_order.append(seed)

            st = extract_first_ante3_fight(rec, target_ante=target_ante)
            if st is not None:
                states[seed] = st

    return seed_order, states


def summarize_arm(
    arm: str,
    games_rel: Path,
    n_total_games: int,
    n_reached_ante3: int,
    common_seeds: list[str],
    states_by_seed: dict[str, Ante3State],
) -> dict[str, Any]:
    """Compute per-arm diversity and build statistics on the common seed subset."""
    n_common = len(common_seeds)
    slots = [len(states_by_seed[s].joker_keys) for s in common_seeds]
    cash = [states_by_seed[s].cash for s in common_seeds]

    pair_counts: Counter[tuple[str, str]] = Counter()
    joker_keys_seen: set[str] = set()
    n_states_with_pairs = 0
    same_key_pair_occurrences = 0

    for s in common_seeds:
        st = states_by_seed[s]
        joker_keys_seen.update(st.joker_keys)
        pairs = state_unordered_pairs(st.joker_keys)
        if pairs:
            n_states_with_pairs += 1
        for pair in pairs:
            pair_counts[pair] += 1
            if pair[0] == pair[1]:
                same_key_pair_occurrences += 1

    total_pair_occurrences = sum(pair_counts.values())
    simpson = simpson_without_replacement(pair_counts)
    top_pairs = [
        {"pair": [p[0], p[1]], "count": int(cnt)}
        for p, cnt in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    return {
        "arm": arm,
        "games_path": str(games_rel),
        "n_total_games": int(n_total_games),
        "n_reached_ante3_first_fight": int(n_reached_ante3),
        "n_common_seeds": int(n_common),
        "n_states_with_ge2_jokers": int(n_states_with_pairs),
        "mean_occupied_joker_slots": round(sum(slots) / n_common, 6) if n_common else None,
        "median_occupied_joker_slots": float(statistics.median(slots)) if n_common else None,
        "mean_cash": round(sum(cash) / n_common, 6) if n_common else None,
        "median_cash": float(statistics.median(cash)) if n_common else None,
        "distinct_joker_keys": len(joker_keys_seen),
        "distinct_unordered_joker_pairs": len(pair_counts),
        "total_pair_occurrences": int(total_pair_occurrences),
        "same_key_pair_occurrences": int(same_key_pair_occurrences),
        "simpson_pair_diversity": round(simpson, 6) if simpson is not None else None,
        "top_pairs": top_pairs,
    }


def _diff_or_none(b: float | int | None, a: float | int | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(b) - float(a), 6)


def analyze_diversity(
    input_rels: dict[str, Path],
    out_rel: Path,
    *,
    mode: str,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Run paired Ante 3 first-fight Joker build diversity analysis and write JSON."""
    t0 = time.perf_counter()

    seed_orders: dict[str, list[str]] = {}
    states_by_arm: dict[str, dict[str, Ante3State]] = {}

    for arm in ARM_ORDER:
        games_path = root / input_rels[arm]
        order, states = load_arm_ante3_states(arm, games_path, target_ante=TARGET_ANTE)
        seed_orders[arm] = order
        states_by_arm[arm] = states

    common_input_seed_set = set(seed_orders[ARM_ORDER[0]])
    common_ante3_seed_set = set(states_by_arm[ARM_ORDER[0]])
    for arm in ARM_ORDER[1:]:
        common_input_seed_set &= set(seed_orders[arm])
        common_ante3_seed_set &= set(states_by_arm[arm])

    common_ante3_seeds = [s for s in seed_orders[ARM_ORDER[0]] if s in common_ante3_seed_set]

    arm_summaries: dict[str, dict[str, Any]] = {}
    raw_metrics: dict[str, dict[str, float | int | None]] = {}
    for arm in ARM_ORDER:
        summary = summarize_arm(
            arm=arm,
            games_rel=input_rels[arm],
            n_total_games=len(seed_orders[arm]),
            n_reached_ante3=len(states_by_arm[arm]),
            common_seeds=common_ante3_seeds,
            states_by_seed=states_by_arm[arm],
        )
        arm_summaries[arm] = summary
        n_common = len(common_ante3_seeds)
        pair_counts: Counter[tuple[str, str]] = Counter()
        for s in common_ante3_seeds:
            for pair in state_unordered_pairs(states_by_arm[arm][s].joker_keys):
                pair_counts[pair] += 1
        raw_metrics[arm] = {
            "mean_occupied_joker_slots": (
                sum(len(states_by_arm[arm][s].joker_keys) for s in common_ante3_seeds) / n_common
                if n_common
                else None
            ),
            "mean_cash": (
                sum(states_by_arm[arm][s].cash for s in common_ante3_seeds) / n_common
                if n_common
                else None
            ),
            "distinct_unordered_joker_pairs": len(pair_counts),
            "simpson_pair_diversity": simpson_without_replacement(pair_counts),
        }

    pairwise_diffs: dict[str, dict[str, Any]] = {}
    for arm_b, arm_a in COMPARE_PAIRS:
        ra = raw_metrics[arm_a]
        rb = raw_metrics[arm_b]
        pairwise_diffs[f"{arm_b}_vs_{arm_a}"] = {
            "direction": f"{arm_b} - {arm_a}",
            "mean_occupied_joker_slots_diff": _diff_or_none(
                rb["mean_occupied_joker_slots"], ra["mean_occupied_joker_slots"]
            ),
            "mean_cash_diff": _diff_or_none(rb["mean_cash"], ra["mean_cash"]),
            "distinct_unordered_joker_pairs_diff": (
                int(rb["distinct_unordered_joker_pairs"]) - int(ra["distinct_unordered_joker_pairs"])
            ),
            "simpson_pair_diversity_diff": _diff_or_none(
                rb["simpson_pair_diversity"], ra["simpson_pair_diversity"]
            ),
        }

    elapsed_s = round(time.perf_counter() - t0, 4)

    report: dict[str, Any] = {
        "mode": mode,
        "checkpoint": f"first_SelectBlind_ante_{TARGET_ANTE}",
        "note": (
            "Secondary endpoint on the paired common subset of seeds where all three arms "
            "reached the first SelectBlind in Ante 3. Conditioned on mutual Ante 3 arrival "
            "for build diversity comparison only; not intended to infer win-rate effect. "
            "Unordered joker-key pairs ignore order, allow (x, x) from duplicate occupied "
            "joker keys, and exclude duplicate occurrences of the same pair within a state. "
            "Simpson diversity is computed without replacement across all eligible pair occurrences."
        ),
        "input_paths": {arm: str(input_rels[arm]) for arm in ARM_ORDER},
        "output_path": str(out_rel),
        "n_common_input_seeds": len(common_input_seed_set),
        "n_common_ante3_seeds": len(common_ante3_seeds),
        "arms": arm_summaries,
        "pairwise_diffs": pairwise_diffs,
        "elapsed_s": elapsed_s,
    }

    out_path = root / out_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Compute paired Ante 3 first-fight Joker build diversity across "
            "baseline, plain, and explore rollouts."
        )
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run against existing smoke/dev files "
            "(results/stage2/{baseline,plain_8192/eval,explore_8192/eval}/games.jsonl.gz) "
            "and write results/stage2/diversity_smoke.json."
        ),
    )
    args = ap.parse_args(argv)

    if args.smoke:
        report = analyze_diversity(SMOKE_INPUT_RELS, SMOKE_OUT_REL, mode="smoke")
    else:
        report = analyze_diversity(PANEL_INPUT_RELS, PANEL_OUT_REL, mode="panel")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
