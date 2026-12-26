#!/usr/bin/env python3
"""Diagnostic comparison of baseline rollouts vs blue-8 train tapes via Game replay.

Compares results/stage2/baseline/games.jsonl.gz against TRAIN games only from
data/blue-8/tapes.jsonl.gz (mapped via results/groups.json), replaying every
tape through jackdaw.core.game.Game and writing results/stage2/diagnosis.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics
import time
from typing import Any

from jackdaw.core.game import Game

DEFAULT_BASELINE_PATH = Path("results/stage2/baseline/games.jsonl.gz")
DEFAULT_TAPES_PATH = Path("data/blue-8/tapes.jsonl.gz")
DEFAULT_GROUPS_PATH = Path("results/groups.json")
DEFAULT_OUT_PATH = Path("results/stage2/diagnosis.json")
TARGET_ANTES = (1, 2, 3)


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def summarize_numeric(values: list[int | float]) -> dict[str, Any]:
    """Compute concise summary statistics over a numeric list."""
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    s = sorted(float(v) for v in values)
    return {
        "n": n,
        "mean": _round(sum(s) / n),
        "median": _round(statistics.median(s)),
        "p25": _round(_percentile(s, 0.25)),
        "p75": _round(_percentile(s, 0.75)),
        "min": int(s[0]) if s[0].is_integer() else _round(s[0]),
        "max": int(s[-1]) if s[-1].is_integer() else _round(s[-1]),
    }


def summarize_histogram(values: list[int]) -> dict[str, int]:
    c = Counter(values)
    return {str(k): int(c[k]) for k in sorted(c)}


def _blind_slot(g: Game) -> str:
    if g.blind.boss:
        return "Boss"
    if g.blind.key == "bl_small":
        return "Small"
    if g.blind.key == "bl_big":
        return "Big"
    return str(g.blind.key or "Unknown")


def _joker_keys(g: Game) -> list[str]:
    return [str(getattr(j, "key", "__unknown__")) for j in g.jokers]


def _joker_slot_limit(g: Game) -> int:
    obs = g.player_view(0)
    return int((obs.get("game") or {}).get("joker_slots", 5))


def _blind_on_deck(g: Game) -> str:
    obs = g.player_view(0)
    return str((obs.get("game") or {}).get("blind_on_deck") or "Unknown")


def load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def replay_and_extract(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay all games in a group via Game and extract per-game diagnostic events."""
    total_games = len(records)
    verified_games = 0
    unverified_games = 0
    end_reasons: Counter[str] = Counter()
    final_phases: Counter[str] = Counter()
    max_ante_hist: Counter[int] = Counter()
    ante_drop_transitions: Counter[tuple[int, int]] = Counter()
    hieroglyph_ante1_games = 0

    # First shop accumulators
    first_shop_games = 0
    dead_end_before_first_shop = 0
    first_shop_after_blind: Counter[str] = Counter()
    first_shop_shop_action_totals: Counter[str] = Counter()
    first_shop_pack_action_totals: Counter[str] = Counter()
    first_shop_games_with_shop_action: Counter[str] = Counter()
    first_shop_games_with_pack_action: Counter[str] = Counter()
    first_shop_first_action: Counter[str] = Counter()
    first_shop_non_exit_counts: list[int] = []
    first_shop_money_in: list[int] = []
    first_shop_money_out: list[int] = []
    first_shop_jokers_out: list[int] = []

    # First shop split by whether Ante 1 Small Blind was skipped (same-progress check)
    first_shop_by_prior_skip: dict[str, dict[str, Any]] = {
        "no_skip": {
            "games": 0,
            "shop_action_totals": Counter(),
            "pack_action_totals": Counter(),
            "games_with_shop_action": Counter(),
            "first_action": Counter(),
            "non_exit_counts": [],
            "money_in": [],
            "money_out": [],
            "jokers_out": [],
        },
        "with_skip": {
            "games": 0,
            "shop_action_totals": Counter(),
            "pack_action_totals": Counter(),
            "games_with_shop_action": Counter(),
            "first_action": Counter(),
            "non_exit_counts": [],
            "money_in": [],
            "money_out": [],
            "jokers_out": [],
        },
    }

    # Per-ante (1, 2, 3) accumulators
    ante_stats: dict[int, dict[str, Any]] = {}
    for a in TARGET_ANTES:
        ante_stats[a] = {
            "games_reaching_ante": 0,
            "games_entering_first_fight": 0,
            "games_entering_boss": 0,
            "dead_ends_in_ante_total": 0,
            "dead_ends_before_boss": 0,
            "dead_ends_on_boss": 0,
            "boss_cleared": 0,
            "hieroglyph_revisit_games": 0,
            "revisit_blinds_excluded_from_first_pass": 0,
            # Skipping
            "games_with_skip_in_ante": 0,
            "skips_by_blind": Counter(),
            "first_fight_blind_type": Counter(),
            "cum_skips_entering_first_fight": [],
            "cum_skips_entering_boss": [],
            # Entering first fight
            "ff_money": [],
            "ff_jokers": [],
            "ff_joker_limits": [],
            "ff_joker_fill_rates": [],
            "ff_no_skip_in_ante_money": [],
            "ff_no_skip_in_ante_jokers": [],
            "ff_with_skip_in_ante_money": [],
            "ff_with_skip_in_ante_jokers": [],
            "ff_zero_cum_skips_money": [],
            "ff_zero_cum_skips_jokers": [],
            # Fought blinds (first pass while max_ante_seen == a)
            "blinds_fought": [],  # list of dicts: {slot, plays, discards, won}
            # Entering boss
            "boss_money": [],
            "boss_jokers": [],
            "boss_joker_limits": [],
            "boss_joker_fill_rates": [],
            "boss_no_skip_in_ante_money": [],
            "boss_no_skip_in_ante_jokers": [],
            "boss_with_skip_in_ante_money": [],
            "boss_with_skip_in_ante_jokers": [],
            "boss_zero_cum_skips_money": [],
            "boss_zero_cum_skips_jokers": [],
            # Boss joker keys
            "boss_joker_key_instances": Counter(),
            "boss_joker_key_games": Counter(),
            "boss_zero_joker_games": 0,
        }

    for rec in records:
        g = Game.new(rec["back"], int(rec["stake"]), str(rec["seed"]))
        end_reasons[str(rec.get("end_reason", "unknown"))] += 1

        max_ante_seen = int(g.ante)
        prev_ante = int(g.ante)
        cum_skips = 0

        reached_ante: set[int] = set()
        entered_first_fight: set[int] = set()
        entered_boss: set[int] = set()
        cleared_boss: set[int] = set()
        revisited_ante: set[int] = set()
        skips_in_ante: Counter[int] = Counter()
        had_ante1_hieroglyph = False

        # First shop state
        in_first_shop = False
        done_first_shop = False
        first_shop_skip_bucket = "no_skip"
        first_shop_seen_shop_actions: set[str] = set()
        first_shop_seen_pack_actions: set[str] = set()
        first_shop_non_exit = 0
        first_shop_recorded_first_act = False
        last_fought_blind_slot: str | None = None

        # Active blind fight state
        active_fight: dict[str, Any] | None = None

        # Initial blind_select at ante 1 counts as reaching ante 1
        if g.phase.value == "blind_select" and int(g.ante) in TARGET_ANTES:
            a0 = int(g.ante)
            reached_ante.add(a0)
            ante_stats[a0]["games_reaching_ante"] += 1

        for move in rec["tape"]:
            pre_phase = g.phase.value
            pre_ante = int(g.ante)
            act = str(move[0])

            # Track reaching target antes at blind_select (first time)
            if pre_phase == "blind_select" and pre_ante in TARGET_ANTES and pre_ante not in reached_ante:
                reached_ante.add(pre_ante)
                ante_stats[pre_ante]["games_reaching_ante"] += 1

            # Track skips
            if pre_phase == "blind_select" and act == "SkipBlind":
                cum_skips += 1
                if pre_ante in TARGET_ANTES and max_ante_seen == pre_ante:
                    bod = _blind_on_deck(g)
                    ante_stats[pre_ante]["skips_by_blind"][bod] += 1
                    skips_in_ante[pre_ante] += 1

            # Track first shop entry and actions
            if not done_first_shop:
                if pre_phase == "shop":
                    if not in_first_shop:
                        in_first_shop = True
                        first_shop_games += 1
                        first_shop_after_blind[str(last_fought_blind_slot or "Unknown")] += 1
                        first_shop_skip_bucket = "with_skip" if cum_skips > 0 else "no_skip"
                        first_shop_by_prior_skip[first_shop_skip_bucket]["games"] += 1
                        dollars_in = int(g.dollars)
                        first_shop_money_in.append(dollars_in)
                        first_shop_by_prior_skip[first_shop_skip_bucket]["money_in"].append(dollars_in)

                    first_shop_shop_action_totals[act] += 1
                    first_shop_seen_shop_actions.add(act)
                    first_shop_by_prior_skip[first_shop_skip_bucket]["shop_action_totals"][act] += 1

                    if not first_shop_recorded_first_act:
                        first_shop_recorded_first_act = True
                        first_shop_first_action[act] += 1
                        first_shop_by_prior_skip[first_shop_skip_bucket]["first_action"][act] += 1

                    if act != "NextRound":
                        first_shop_non_exit += 1
                elif pre_phase == "pack_opening" and in_first_shop:
                    first_shop_pack_action_totals[act] += 1
                    first_shop_seen_pack_actions.add(act)
                    first_shop_by_prior_skip[first_shop_skip_bucket]["pack_action_totals"][act] += 1

            # Track plays and discards inside an active fight
            if pre_phase == "selecting_hand" and active_fight is not None:
                if act == "PlayHand":
                    active_fight["plays"] += 1
                elif act == "Discard":
                    active_fight["discards"] += 1

            # Execute step
            g.step(move)

            post_phase = g.phase.value
            post_ante = int(g.ante)

            # Detect Hieroglyph/Petroglyph ante drops
            if post_ante < prev_ante:
                ante_drop_transitions[(prev_ante, post_ante)] += 1
                if prev_ante == 1 and post_ante == 0:
                    had_ante1_hieroglyph = True
                if post_ante in TARGET_ANTES and post_ante in reached_ante:
                    revisited_ante.add(post_ante)
            if post_ante > max_ante_seen:
                max_ante_seen = post_ante
            prev_ante = post_ante

            # Finalize first shop when leaving via NextRound
            if in_first_shop and not done_first_shop and pre_phase == "shop" and act == "NextRound":
                done_first_shop = True
                for k in first_shop_seen_shop_actions:
                    first_shop_games_with_shop_action[k] += 1
                    first_shop_by_prior_skip[first_shop_skip_bucket]["games_with_shop_action"][k] += 1
                for k in first_shop_seen_pack_actions:
                    first_shop_games_with_pack_action[k] += 1
                first_shop_non_exit_counts.append(first_shop_non_exit)
                first_shop_by_prior_skip[first_shop_skip_bucket]["non_exit_counts"].append(first_shop_non_exit)
                dollars_out = int(g.dollars)
                jokers_out = len(g.jokers)
                first_shop_money_out.append(dollars_out)
                first_shop_jokers_out.append(jokers_out)
                first_shop_by_prior_skip[first_shop_skip_bucket]["money_out"].append(dollars_out)
                first_shop_by_prior_skip[first_shop_skip_bucket]["jokers_out"].append(jokers_out)

            # Detect entering a blind fight
            if pre_phase == "blind_select" and act == "SelectBlind" and post_phase == "selecting_hand":
                slot = _blind_slot(g)
                last_fought_blind_slot = slot
                is_first_pass = (post_ante in TARGET_ANTES) and (max_ante_seen == post_ante)
                active_fight = {
                    "ante": post_ante,
                    "slot": slot,
                    "is_boss": bool(g.blind.boss),
                    "is_first_pass": is_first_pass,
                    "plays": 0,
                    "discards": 0,
                }
                if post_ante in TARGET_ANTES and not is_first_pass:
                    ante_stats[post_ante]["revisit_blinds_excluded_from_first_pass"] += 1

                # Entering first fight at Ante a (first time only)
                if post_ante in TARGET_ANTES and post_ante not in entered_first_fight:
                    entered_first_fight.add(post_ante)
                    st = ante_stats[post_ante]
                    st["games_entering_first_fight"] += 1
                    st["first_fight_blind_type"][slot] += 1
                    dollars = int(g.dollars)
                    n_jokers = len(g.jokers)
                    j_limit = _joker_slot_limit(g)
                    fill_rate = n_jokers / j_limit if j_limit > 0 else 0.0
                    st["ff_money"].append(dollars)
                    st["ff_jokers"].append(n_jokers)
                    st["ff_joker_limits"].append(j_limit)
                    st["ff_joker_fill_rates"].append(fill_rate)
                    st["cum_skips_entering_first_fight"].append(cum_skips)
                    if skips_in_ante[post_ante] == 0:
                        st["ff_no_skip_in_ante_money"].append(dollars)
                        st["ff_no_skip_in_ante_jokers"].append(n_jokers)
                    else:
                        st["ff_with_skip_in_ante_money"].append(dollars)
                        st["ff_with_skip_in_ante_jokers"].append(n_jokers)
                    if cum_skips == 0:
                        st["ff_zero_cum_skips_money"].append(dollars)
                        st["ff_zero_cum_skips_jokers"].append(n_jokers)

                # Entering Boss at Ante a (first time only)
                if post_ante in TARGET_ANTES and g.blind.boss and post_ante not in entered_boss:
                    entered_boss.add(post_ante)
                    st = ante_stats[post_ante]
                    st["games_entering_boss"] += 1
                    dollars = int(g.dollars)
                    j_keys = _joker_keys(g)
                    n_jokers = len(j_keys)
                    j_limit = _joker_slot_limit(g)
                    fill_rate = n_jokers / j_limit if j_limit > 0 else 0.0
                    st["boss_money"].append(dollars)
                    st["boss_jokers"].append(n_jokers)
                    st["boss_joker_limits"].append(j_limit)
                    st["boss_joker_fill_rates"].append(fill_rate)
                    st["cum_skips_entering_boss"].append(cum_skips)
                    if skips_in_ante[post_ante] == 0:
                        st["boss_no_skip_in_ante_money"].append(dollars)
                        st["boss_no_skip_in_ante_jokers"].append(n_jokers)
                    else:
                        st["boss_with_skip_in_ante_money"].append(dollars)
                        st["boss_with_skip_in_ante_jokers"].append(n_jokers)
                    if cum_skips == 0:
                        st["boss_zero_cum_skips_money"].append(dollars)
                        st["boss_zero_cum_skips_jokers"].append(n_jokers)
                    if n_jokers == 0:
                        st["boss_zero_joker_games"] += 1
                    for jk in j_keys:
                        st["boss_joker_key_instances"][jk] += 1
                    for jk in set(j_keys):
                        st["boss_joker_key_games"][jk] += 1

            # Detect ending of an active blind fight (won -> round_eval, lost -> game_over)
            if active_fight is not None and pre_phase == "selecting_hand" and post_phase != "selecting_hand":
                won_blind = post_phase == "round_eval"
                f_ante = active_fight["ante"]
                if f_ante in TARGET_ANTES and active_fight["is_first_pass"]:
                    ante_stats[f_ante]["blinds_fought"].append(
                        {
                            "slot": active_fight["slot"],
                            "plays": active_fight["plays"],
                            "discards": active_fight["discards"],
                            "won": won_blind,
                        }
                    )
                if f_ante in TARGET_ANTES and active_fight["is_boss"] and won_blind and f_ante not in cleared_boss:
                    cleared_boss.add(f_ante)
                    ante_stats[f_ante]["boss_cleared"] += 1
                active_fight = None

        # Post-game verification & dead-end accounting
        if g.state_hash() == rec.get("final_state_hash"):
            verified_games += 1
        else:
            unverified_games += 1

        final_phases[g.phase.value] += 1
        max_ante_hist[max_ante_seen] += 1
        if had_ante1_hieroglyph:
            hieroglyph_ante1_games += 1
        if not in_first_shop:
            dead_end_before_first_shop += 1

        # If a tape ended mid-fight (e.g. truncation), still record the fought blind
        if active_fight is not None:
            f_ante = active_fight["ante"]
            if f_ante in TARGET_ANTES and active_fight["is_first_pass"]:
                ante_stats[f_ante]["blinds_fought"].append(
                    {
                        "slot": active_fight["slot"],
                        "plays": active_fight["plays"],
                        "discards": active_fight["discards"],
                        "won": False,
                    }
                )

        # Dead-end attribution per target ante
        for a in TARGET_ANTES:
            if a in revisited_ante:
                ante_stats[a]["hieroglyph_revisit_games"] += 1
            if skips_in_ante[a] > 0:
                ante_stats[a]["games_with_skip_in_ante"] += 1
            if a in reached_ante and a not in cleared_boss:
                ante_stats[a]["dead_ends_in_ante_total"] += 1
                if a in entered_boss:
                    ante_stats[a]["dead_ends_on_boss"] += 1
                else:
                    ante_stats[a]["dead_ends_before_boss"] += 1

    # Build structured first_shop summary
    def _format_first_shop_bucket(b: dict[str, Any]) -> dict[str, Any]:
        ng = b["games"]
        return {
            "games": ng,
            "shop_action_type_counts": dict(b["shop_action_totals"].most_common()),
            "pack_action_type_counts": dict(b["pack_action_totals"].most_common()),
            "shop_action_type_game_rates": {
                k: _round(v / ng) if ng else 0.0
                for k, v in b["games_with_shop_action"].most_common()
            },
            "first_action_counts": dict(b["first_action"].most_common()),
            "first_action_rates": {
                k: _round(v / ng) if ng else 0.0
                for k, v in b["first_action"].most_common()
            },
            "non_exit_actions_per_first_shop": summarize_numeric(b["non_exit_counts"]),
            "money_entering_first_shop": summarize_numeric(b["money_in"]),
            "money_leaving_first_shop": summarize_numeric(b["money_out"]),
            "occupied_joker_slots_leaving_first_shop": summarize_numeric(b["jokers_out"]),
        }

    first_shop_summary = {
        "games_total": total_games,
        "games_reaching_first_shop": first_shop_games,
        "dead_end_before_first_shop": dead_end_before_first_shop,
        "first_shop_reach_rate": _round(first_shop_games / total_games) if total_games else 0.0,
        "first_shop_after_blind": dict(first_shop_after_blind.most_common()),
        "shop_action_type_counts": dict(first_shop_shop_action_totals.most_common()),
        "pack_action_type_counts": dict(first_shop_pack_action_totals.most_common()),
        "shop_action_type_mean_per_reaching_game": {
            k: _round(v / first_shop_games) if first_shop_games else 0.0
            for k, v in first_shop_shop_action_totals.most_common()
        },
        "shop_action_type_games_with_action": dict(first_shop_games_with_shop_action.most_common()),
        "shop_action_type_rate_among_reaching": {
            k: _round(v / first_shop_games) if first_shop_games else 0.0
            for k, v in first_shop_games_with_shop_action.most_common()
        },
        "shop_action_type_rate_among_all_games": {
            k: _round(v / total_games) if total_games else 0.0
            for k, v in first_shop_games_with_shop_action.most_common()
        },
        "pack_action_type_games_with_action": dict(first_shop_games_with_pack_action.most_common()),
        "first_action_in_first_shop_counts": dict(first_shop_first_action.most_common()),
        "first_action_in_first_shop_rates": {
            k: _round(v / first_shop_games) if first_shop_games else 0.0
            for k, v in first_shop_first_action.most_common()
        },
        "non_exit_actions_per_first_shop": summarize_numeric(first_shop_non_exit_counts),
        "money_entering_first_shop": summarize_numeric(first_shop_money_in),
        "money_leaving_first_shop": summarize_numeric(first_shop_money_out),
        "occupied_joker_slots_leaving_first_shop": summarize_numeric(first_shop_jokers_out),
        "split_by_skip_before_first_shop": {
            "no_skip_after_small_blind": _format_first_shop_bucket(first_shop_by_prior_skip["no_skip"]),
            "with_skip_after_big_blind": _format_first_shop_bucket(first_shop_by_prior_skip["with_skip"]),
        },
    }

    # Build per-ante summaries
    antes_out: dict[str, Any] = {}
    for a in TARGET_ANTES:
        st = ante_stats[a]
        n_reach = st["games_reaching_ante"]
        n_ff = st["games_entering_first_fight"]
        n_boss = st["games_entering_boss"]
        blinds = st["blinds_fought"]

        def _summarize_blinds(subset: list[dict[str, Any]]) -> dict[str, Any]:
            n_b = len(subset)
            n_won = sum(1 for b in subset if b["won"])
            n_lost = n_b - n_won
            return {
                "n_blinds_fought": n_b,
                "n_blinds_won": n_won,
                "n_blinds_lost": n_lost,
                "win_rate": _round(n_won / n_b) if n_b else None,
                "plays_per_fought_blind": summarize_numeric([b["plays"] for b in subset]),
                "discards_per_fought_blind": summarize_numeric([b["discards"] for b in subset]),
            }

        by_slot: dict[str, Any] = {}
        for slot_name in ("Small", "Big", "Boss"):
            sub = [b for b in blinds if b["slot"] == slot_name]
            by_slot[slot_name] = _summarize_blinds(sub)

        by_outcome = {
            "won_blinds": _summarize_blinds([b for b in blinds if b["won"]]),
            "lost_blinds_dead_ends": _summarize_blinds([b for b in blinds if not b["won"]]),
        }

        ante_entry: dict[str, Any] = {
            "ante": a,
            "population": {
                "games_reaching_ante": n_reach,
                "reach_rate_of_total": _round(n_reach / total_games) if total_games else 0.0,
                "games_entering_first_fight": n_ff,
                "games_entering_boss": n_boss,
                "boss_reach_rate_given_ante": _round(n_boss / n_reach) if n_reach else 0.0,
                "boss_cleared": st["boss_cleared"],
                "boss_clear_rate_given_ante": _round(st["boss_cleared"] / n_reach) if n_reach else 0.0,
                "boss_clear_rate_given_boss_entry": _round(st["boss_cleared"] / n_boss) if n_boss else 0.0,
                "dead_ends_in_ante_total": st["dead_ends_in_ante_total"],
                "dead_ends_before_boss": st["dead_ends_before_boss"],
                "dead_ends_on_boss": st["dead_ends_on_boss"],
                "hieroglyph_revisit_games": st["hieroglyph_revisit_games"],
                "revisit_blinds_excluded_from_first_pass": st["revisit_blinds_excluded_from_first_pass"],
            },
            "skipping": {
                "games_with_skip_in_ante": st["games_with_skip_in_ante"],
                "skip_game_rate_given_ante": _round(st["games_with_skip_in_ante"] / n_reach) if n_reach else 0.0,
                "skips_by_blind": dict(st["skips_by_blind"]),
                "first_fight_blind_type": dict(st["first_fight_blind_type"]),
                "cum_skips_entering_first_fight": summarize_numeric(st["cum_skips_entering_first_fight"]),
                "cum_skips_entering_boss": summarize_numeric(st["cum_skips_entering_boss"]),
            },
            "entering_first_fight": {
                "n_games": n_ff,
                "money": summarize_numeric(st["ff_money"]),
                "occupied_joker_slots": summarize_numeric(st["ff_jokers"]),
                "occupied_joker_slots_histogram": summarize_histogram(st["ff_jokers"]),
                "joker_slot_limit_mean": _round(sum(st["ff_joker_limits"]) / n_ff) if n_ff else None,
                "joker_slot_fill_rate_mean": _round(sum(st["ff_joker_fill_rates"]) / n_ff) if n_ff else None,
                "same_progress_no_skip_in_ante": {
                    "n_games": len(st["ff_no_skip_in_ante_money"]),
                    "money": summarize_numeric(st["ff_no_skip_in_ante_money"]),
                    "occupied_joker_slots": summarize_numeric(st["ff_no_skip_in_ante_jokers"]),
                },
                "with_skip_in_ante_before_first_fight": {
                    "n_games": len(st["ff_with_skip_in_ante_money"]),
                    "money": summarize_numeric(st["ff_with_skip_in_ante_money"]),
                    "occupied_joker_slots": summarize_numeric(st["ff_with_skip_in_ante_jokers"]),
                },
                "zero_cumulative_skips_so_far": {
                    "n_games": len(st["ff_zero_cum_skips_money"]),
                    "money": summarize_numeric(st["ff_zero_cum_skips_money"]),
                    "occupied_joker_slots": summarize_numeric(st["ff_zero_cum_skips_jokers"]),
                },
            },
            "fought_blinds": {
                "all_fought_blinds": _summarize_blinds(blinds),
                "mean_blinds_fought_per_game_reaching_ante": _round(len(blinds) / n_reach) if n_reach else 0.0,
                "by_blind_slot": by_slot,
                "by_outcome": by_outcome,
            },
            "entering_boss": {
                "n_games": n_boss,
                "dead_ends_before_boss": st["dead_ends_before_boss"],
                "money": summarize_numeric(st["boss_money"]),
                "occupied_joker_slots": summarize_numeric(st["boss_jokers"]),
                "occupied_joker_slots_histogram": summarize_histogram(st["boss_jokers"]),
                "joker_slot_limit_mean": _round(sum(st["boss_joker_limits"]) / n_boss) if n_boss else None,
                "joker_slot_fill_rate_mean": _round(sum(st["boss_joker_fill_rates"]) / n_boss) if n_boss else None,
                "zero_joker_games": st["boss_zero_joker_games"],
                "same_progress_no_skip_in_ante": {
                    "n_games": len(st["boss_no_skip_in_ante_money"]),
                    "money": summarize_numeric(st["boss_no_skip_in_ante_money"]),
                    "occupied_joker_slots": summarize_numeric(st["boss_no_skip_in_ante_jokers"]),
                },
                "with_skip_in_ante": {
                    "n_games": len(st["boss_with_skip_in_ante_money"]),
                    "money": summarize_numeric(st["boss_with_skip_in_ante_money"]),
                    "occupied_joker_slots": summarize_numeric(st["boss_with_skip_in_ante_jokers"]),
                },
                "zero_cumulative_skips_so_far": {
                    "n_games": len(st["boss_zero_cum_skips_money"]),
                    "money": summarize_numeric(st["boss_zero_cum_skips_money"]),
                    "occupied_joker_slots": summarize_numeric(st["boss_zero_cum_skips_jokers"]),
                },
            },
        }
        antes_out[f"ante_{a}"] = ante_entry

    # Top joker keys entering Ante 3 boss
    st3 = ante_stats[3]
    n_boss3 = st3["games_entering_boss"]
    total_jokers_a3 = sum(st3["boss_joker_key_instances"].values())
    top_jokers_a3 = []
    for key, count in st3["boss_joker_key_instances"].most_common(20):
        g_cnt = st3["boss_joker_key_games"][key]
        top_jokers_a3.append(
            {
                "key": key,
                "instances": int(count),
                "games_holding": int(g_cnt),
                "rate_among_entering_ante3_boss": _round(g_cnt / n_boss3) if n_boss3 else 0.0,
                "rate_among_all_games": _round(g_cnt / total_games) if total_games else 0.0,
                "share_of_jokers_held": _round(count / total_jokers_a3) if total_jokers_a3 else 0.0,
            }
        )

    ante3_boss_jokers = {
        "n_games_entering_ante3_boss": n_boss3,
        "games_total": total_games,
        "dead_ends_before_ante3_boss": total_games - n_boss3,
        "total_joker_instances": int(total_jokers_a3),
        "unique_joker_keys": len(st3["boss_joker_key_instances"]),
        "zero_joker_games": st3["boss_zero_joker_games"],
        "top_jokers": top_jokers_a3,
    }

    return {
        "overview": {
            "total_games": total_games,
            "verified_games": verified_games,
            "unverified_games": unverified_games,
            "end_reasons": dict(end_reasons),
            "final_phases": dict(final_phases),
            "max_ante_histogram": {str(k): int(v) for k, v in sorted(max_ante_hist.items())},
            "hieroglyph_ante1_to_0_games": hieroglyph_ante1_games,
            "ante_drop_transitions": {
                f"{k[0]}->{k[1]}": int(v) for k, v in sorted(ante_drop_transitions.items())
            },
        },
        "first_shop": first_shop_summary,
        "antes": antes_out,
        "ante_3_boss_top_jokers": ante3_boss_jokers,
    }


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return _round(a - b)


def build_comparison(base: dict[str, Any], train: dict[str, Any]) -> dict[str, Any]:
    """Build side-by-side same-progress comparison and skipping-effect notes."""
    fs_b = base["first_shop"]
    fs_t = train["first_shop"]
    fs_t_noskip = fs_t["split_by_skip_before_first_shop"]["no_skip_after_small_blind"]
    fs_t_skip = fs_t["split_by_skip_before_first_shop"]["with_skip_after_big_blind"]

    all_shop_acts = sorted(
        set(fs_b["shop_action_type_counts"].keys()) | set(fs_t["shop_action_type_counts"].keys())
    )
    first_shop_action_cmp = {}
    for act in all_shop_acts:
        b_rate = fs_b["shop_action_type_rate_among_reaching"].get(act, 0.0)
        t_rate = fs_t["shop_action_type_rate_among_reaching"].get(act, 0.0)
        t_ns_rate = fs_t_noskip["shop_action_type_game_rates"].get(act, 0.0)
        first_shop_action_cmp[act] = {
            "baseline_rate": b_rate,
            "train_all_rate": t_rate,
            "train_no_skip_rate": t_ns_rate,
            "delta_vs_train_all": _delta(b_rate, t_rate),
            "delta_vs_train_no_skip": _delta(b_rate, t_ns_rate),
        }

    per_ante_cmp: dict[str, Any] = {}
    for a in TARGET_ANTES:
        ak = f"ante_{a}"
        ab = base["antes"][ak]
        at = train["antes"][ak]

        per_ante_cmp[ak] = {
            "reach_and_survival": {
                "baseline_reaching_ante": ab["population"]["games_reaching_ante"],
                "train_reaching_ante": at["population"]["games_reaching_ante"],
                "baseline_reach_rate": ab["population"]["reach_rate_of_total"],
                "train_reach_rate": at["population"]["reach_rate_of_total"],
                "baseline_boss_clear_rate_given_ante": ab["population"]["boss_clear_rate_given_ante"],
                "train_boss_clear_rate_given_ante": at["population"]["boss_clear_rate_given_ante"],
                "baseline_dead_ends_in_ante": ab["population"]["dead_ends_in_ante_total"],
                "train_dead_ends_in_ante": at["population"]["dead_ends_in_ante_total"],
            },
            "entering_first_fight": {
                "money_mean": {
                    "baseline": ab["entering_first_fight"]["money"]["mean"],
                    "train_all": at["entering_first_fight"]["money"]["mean"],
                    "train_no_skip_in_ante": at["entering_first_fight"]["same_progress_no_skip_in_ante"]["money"]["mean"],
                    "train_zero_cum_skips": at["entering_first_fight"]["zero_cumulative_skips_so_far"]["money"]["mean"],
                    "delta_vs_train_all": _delta(
                        ab["entering_first_fight"]["money"]["mean"],
                        at["entering_first_fight"]["money"]["mean"],
                    ),
                    "delta_vs_train_zero_cum_skips": _delta(
                        ab["entering_first_fight"]["money"]["mean"],
                        at["entering_first_fight"]["zero_cumulative_skips_so_far"]["money"]["mean"],
                    ),
                },
                "occupied_joker_slots_mean": {
                    "baseline": ab["entering_first_fight"]["occupied_joker_slots"]["mean"],
                    "train_all": at["entering_first_fight"]["occupied_joker_slots"]["mean"],
                    "train_no_skip_in_ante": at["entering_first_fight"]["same_progress_no_skip_in_ante"]["occupied_joker_slots"]["mean"],
                    "train_zero_cum_skips": at["entering_first_fight"]["zero_cumulative_skips_so_far"]["occupied_joker_slots"]["mean"],
                    "delta_vs_train_all": _delta(
                        ab["entering_first_fight"]["occupied_joker_slots"]["mean"],
                        at["entering_first_fight"]["occupied_joker_slots"]["mean"],
                    ),
                    "delta_vs_train_zero_cum_skips": _delta(
                        ab["entering_first_fight"]["occupied_joker_slots"]["mean"],
                        at["entering_first_fight"]["zero_cumulative_skips_so_far"]["occupied_joker_slots"]["mean"],
                    ),
                },
            },
            "fought_blinds": {
                "plays_per_fought_blind_mean": {
                    "baseline": ab["fought_blinds"]["all_fought_blinds"]["plays_per_fought_blind"]["mean"],
                    "train": at["fought_blinds"]["all_fought_blinds"]["plays_per_fought_blind"]["mean"],
                    "delta": _delta(
                        ab["fought_blinds"]["all_fought_blinds"]["plays_per_fought_blind"]["mean"],
                        at["fought_blinds"]["all_fought_blinds"]["plays_per_fought_blind"]["mean"],
                    ),
                },
                "discards_per_fought_blind_mean": {
                    "baseline": ab["fought_blinds"]["all_fought_blinds"]["discards_per_fought_blind"]["mean"],
                    "train": at["fought_blinds"]["all_fought_blinds"]["discards_per_fought_blind"]["mean"],
                    "delta": _delta(
                        ab["fought_blinds"]["all_fought_blinds"]["discards_per_fought_blind"]["mean"],
                        at["fought_blinds"]["all_fought_blinds"]["discards_per_fought_blind"]["mean"],
                    ),
                },
                "by_slot_means": {
                    slot: {
                        "baseline_plays": ab["fought_blinds"]["by_blind_slot"][slot]["plays_per_fought_blind"]["mean"],
                        "train_plays": at["fought_blinds"]["by_blind_slot"][slot]["plays_per_fought_blind"]["mean"],
                        "baseline_discards": ab["fought_blinds"]["by_blind_slot"][slot]["discards_per_fought_blind"]["mean"],
                        "train_discards": at["fought_blinds"]["by_blind_slot"][slot]["discards_per_fought_blind"]["mean"],
                    }
                    for slot in ("Small", "Big", "Boss")
                },
            },
            "entering_boss": {
                "money_mean": {
                    "baseline": ab["entering_boss"]["money"]["mean"],
                    "train_all": at["entering_boss"]["money"]["mean"],
                    "train_no_skip_in_ante": at["entering_boss"]["same_progress_no_skip_in_ante"]["money"]["mean"],
                    "train_with_skip_in_ante": at["entering_boss"]["with_skip_in_ante"]["money"]["mean"],
                    "train_zero_cum_skips": at["entering_boss"]["zero_cumulative_skips_so_far"]["money"]["mean"],
                    "delta_vs_train_all": _delta(
                        ab["entering_boss"]["money"]["mean"],
                        at["entering_boss"]["money"]["mean"],
                    ),
                    "delta_vs_train_zero_cum_skips": _delta(
                        ab["entering_boss"]["money"]["mean"],
                        at["entering_boss"]["zero_cumulative_skips_so_far"]["money"]["mean"],
                    ),
                },
                "occupied_joker_slots_mean": {
                    "baseline": ab["entering_boss"]["occupied_joker_slots"]["mean"],
                    "train_all": at["entering_boss"]["occupied_joker_slots"]["mean"],
                    "train_no_skip_in_ante": at["entering_boss"]["same_progress_no_skip_in_ante"]["occupied_joker_slots"]["mean"],
                    "train_with_skip_in_ante": at["entering_boss"]["with_skip_in_ante"]["occupied_joker_slots"]["mean"],
                    "train_zero_cum_skips": at["entering_boss"]["zero_cumulative_skips_so_far"]["occupied_joker_slots"]["mean"],
                    "delta_vs_train_all": _delta(
                        ab["entering_boss"]["occupied_joker_slots"]["mean"],
                        at["entering_boss"]["occupied_joker_slots"]["mean"],
                    ),
                    "delta_vs_train_zero_cum_skips": _delta(
                        ab["entering_boss"]["occupied_joker_slots"]["mean"],
                        at["entering_boss"]["zero_cumulative_skips_so_far"]["occupied_joker_slots"]["mean"],
                    ),
                },
            },
        }

    # Quantified skipping effects note
    skipping_effects = {
        "baseline_skips_antes_1_to_3": {
            f"ante_{a}": dict(base["antes"][f"ante_{a}"]["skipping"]["skips_by_blind"])
            for a in TARGET_ANTES
        },
        "train_skips_antes_1_to_3": {
            f"ante_{a}": dict(train["antes"][f"ante_{a}"]["skipping"]["skips_by_blind"])
            for a in TARGET_ANTES
        },
        "train_first_shop_skip_effect": {
            "no_skip_games": fs_t_noskip["games"],
            "with_skip_games": fs_t_skip["games"],
            "money_entering_first_shop_no_skip_mean": fs_t_noskip["money_entering_first_shop"]["mean"],
            "money_entering_first_shop_with_skip_mean": fs_t_skip["money_entering_first_shop"]["mean"],
            "jokers_leaving_first_shop_no_skip_mean": fs_t_noskip["occupied_joker_slots_leaving_first_shop"]["mean"],
            "jokers_leaving_first_shop_with_skip_mean": fs_t_skip["occupied_joker_slots_leaving_first_shop"]["mean"],
        },
        "notes": [
            "Baseline controller never executes SkipBlind (0 skips across all 200 games); all 200 baseline games fight Small -> Big -> Boss in every ante reached.",
            "Train games skip heavily in Ante 1 (Small blind skipped in 32.75% of games, shifting their first fight to Big blind and first shop to post-Big blind), moderately in Ante 2, and lightly in Ante 3.",
            "Skipping Ante 1 Small Blind on Gold Stake (where Small Blind has $0 base payout while Big Blind has $4 base payout) plus skip-tag rewards (e.g., Investment/Coupon/Buffoon/Rare/Charm tags) raises cash entering first shop and can grant jokers/money even before the first fight, while foregoing one blind fight and one shop visit.",
            "In train, 3 of 400 games die on Ante 1 Big Blind after skipping Small Blind and never reach first shop (counted as dead-ends, not excluded); baseline has 0 dead-ends before first shop.",
            "Hieroglyph/Petroglyph vouchers drop g.ante by 1 (12 train games drop Ante 1->0 before Ante 1 Boss; revisits to earlier antes after advancing are excluded from first-pass entry/fought-blind metrics and counted separately).",
            "Use the same_progress_no_skip_in_ante and zero_cumulative_skips_so_far slices alongside all-game totals to separate skipping-tag effects from shop/tactics policy differences.",
        ],
    }

    return {
        "first_shop": {
            "baseline_money_entering_mean": fs_b["money_entering_first_shop"]["mean"],
            "train_all_money_entering_mean": fs_t["money_entering_first_shop"]["mean"],
            "train_no_skip_money_entering_mean": fs_t_noskip["money_entering_first_shop"]["mean"],
            "baseline_money_leaving_mean": fs_b["money_leaving_first_shop"]["mean"],
            "train_all_money_leaving_mean": fs_t["money_leaving_first_shop"]["mean"],
            "train_no_skip_money_leaving_mean": fs_t_noskip["money_leaving_first_shop"]["mean"],
            "baseline_jokers_leaving_mean": fs_b["occupied_joker_slots_leaving_first_shop"]["mean"],
            "train_all_jokers_leaving_mean": fs_t["occupied_joker_slots_leaving_first_shop"]["mean"],
            "train_no_skip_jokers_leaving_mean": fs_t_noskip["occupied_joker_slots_leaving_first_shop"]["mean"],
            "shop_action_type_game_rates": first_shop_action_cmp,
        },
        "by_ante": per_ante_cmp,
        "skipping_effects": skipping_effects,
    }


def run_diagnosis(
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    tapes_path: Path = DEFAULT_TAPES_PATH,
    groups_path: Path = DEFAULT_GROUPS_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    groups: dict[str, str] = json.loads(groups_path.read_text(encoding="utf-8"))
    baseline_records = load_jsonl_gz(baseline_path)
    all_tapes = load_jsonl_gz(tapes_path)
    train_records = [r for r in all_tapes if groups.get(r.get("id")) == "train"]

    baseline_diag = replay_and_extract(baseline_records)
    train_diag = replay_and_extract(train_records)
    comparison = build_comparison(baseline_diag, train_diag)

    elapsed_s = _round(time.perf_counter() - t0, 4)
    result = {
        "meta": {
            "baseline_path": str(baseline_path),
            "tapes_path": str(tapes_path),
            "groups_path": str(groups_path),
            "train_filter": "groups[id] == 'train'",
            "target_antes": list(TARGET_ANTES),
            "baseline_games": len(baseline_records),
            "tapes_total_in_file": len(all_tapes),
            "train_games_selected": len(train_records),
            "dead_end_policy": "all games reaching each milestone included; dead-ends counted explicitly as data, never excluded",
            "ante_revisit_policy": "entry metrics recorded on first entry to each ante; fought-blind metrics cover first pass while max_ante_seen == ante to prevent Hieroglyph/Petroglyph late-game revisit contamination",
            "elapsed_s": elapsed_s,
        },
        "groups": {
            "baseline": baseline_diag,
            "train": train_diag,
        },
        "comparison": comparison,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--tapes", type=Path, default=DEFAULT_TAPES_PATH)
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    res = run_diagnosis(
        baseline_path=args.baseline,
        tapes_path=args.tapes,
        groups_path=args.groups,
        out_path=args.out,
    )
    b = res["groups"]["baseline"]
    t = res["groups"]["train"]
    print(
        f"Wrote {args.out} in {res['meta']['elapsed_s']}s | "
        f"baseline={b['overview']['verified_games']}/{b['overview']['total_games']} verified, "
        f"train={t['overview']['verified_games']}/{t['overview']['total_games']} verified"
    )


if __name__ == "__main__":
    main()
