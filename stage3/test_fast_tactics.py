#!/usr/bin/env python3
"""Differential correctness test & benchmark for stage3.fast_tactics.FastTactics.

Uses ONLY:
  - Synthetic adversarial edge-case positions
  - TRAIN group tapes (data/blue-8/tapes.jsonl.gz filtered by results/groups.json == 'train')
  - Existing 200 development autonomous games (results/stage2/baseline/games.jsonl.gz & dev_seeds.json)
Never touches reserved test or imitation_test data.
"""
from __future__ import annotations

import gzip
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from jackdaw.core.game import Game

from stage2.control import BACK, BCShop, STAKE, enumerate_hand_legal, raw_legal_actions, run_game
from stage2.tactics import (
    HAND_TYPES,
    RANKS,
    SUITS,
    Tactics,
    _enumerate_candidates,
    estimate_play_score,
)
from stage3.fast_tactics import FastTactics, estimate_play_score_fast


def test_synthetic_edge_cases(ref: Tactics, fast: FastTactics) -> int:
    """Fuzz every joker, boss, enhancement, edition, seal, debuff, face-down, forced, n>10."""
    rng = random.Random(2026)

    all_jokers = [
        "j_four_fingers", "j_shortcut", "j_smeared", "j_splash", "j_hanging_chad",
        "j_photograph", "j_baron", "j_mime", "j_sock_and_buskin", "j_hack",
        "j_scary_face", "j_smiley", "j_even_steven", "j_odd_todd", "j_scholar",
        "j_walkie_talkie", "j_fibonacci", "j_triboulet", "j_pareidolia",
        "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_lusty_joker",
        "j_greedy_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_shoot_the_moon",
        "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
        "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_half",
        "j_duo", "j_trio", "j_family", "j_order", "j_tribe",
        "j_mystic_summit", "j_banner", "j_bull", "j_bootstraps", "j_abstract",
        "j_blue_joker", "j_supernova", "j_card_sharp", "j_acrobat",
        "j_blackboard", "j_raised_fist", "j_gros_michel", "j_cavendish",
        "j_square", "j_castle", "j_runner", "j_ice_cream", "j_stuntman", "j_stencil",
        "j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash", "j_popcorn",
        "j_trousers", "j_ceremonial", "j_swashbuckler", "j_fortune_teller", "j_erosion",
        "j_ramen", "j_hologram", "j_constellation", "j_steel_joker", "j_lucky_cat",
        "j_vampire", "j_campfire", "j_canio", "j_yorick", "j_obelisk",
        "j_madness", "j_throwback", "j_glass", "j_hit_the_road", "j_unknown_noop",
    ]
    enhancements = ["", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky"]
    editions = ["", "foil", "holo", "polychrome", "negative"]
    seals = ["", "Red", "Blue", "Gold", "Purple"]
    bosses = ["", "bl_psychic", "bl_eye", "bl_mouth", "bl_flint", "bl_arm", "bl_final_bell", "bl_needle"]

    subset_checks = 0
    for case_i in range(250):
        n = rng.choice([1, 3, 4, 5, 7, 8, 9, 12, 14])
        hand = []
        for _ in range(n):
            k = rng.choice(enhancements)
            c = {
                "rank": rng.choice(RANKS) if rng.random() > 0.03 else None,
                "suit": rng.choice(SUITS) if rng.random() > 0.03 else None,
                "key": k,
                "edition": rng.choice(editions),
                "seal": rng.choice(seals),
                "face_down": rng.random() < 0.12,
                "debuff": rng.random() < 0.15,
                "forced": False,
                "ability": {
                    "perma_bonus": rng.choice([0, 10, 25]),
                    "bonus": rng.choice([0, 15, 30]),
                    "mult": rng.choice([0, 4]),
                    "x_mult": rng.choice([1.0, 2.0]),
                },
            }
            hand.append(c)
        if rng.random() < 0.2 and n > 0:
            hand[rng.randrange(n)]["forced"] = True
            if rng.random() < 0.3 and n > 1:
                hand[rng.randrange(n)]["forced"] = True

        n_j = rng.randint(0, 8)
        jokers = []
        for _ in range(n_j):
            jk = rng.choice(all_jokers)
            jokers.append({
                "key": jk,
                "edition": rng.choice(editions),
                "debuff": rng.random() < 0.1,
                "face_down": rng.random() < 0.1,
                "ability": {
                    "mult": rng.choice([0, 5, 14, 22]),
                    "x_mult": rng.choice([1.0, 1.5, 2.25, 3.5]),
                    "extra": {"chips": rng.choice([0, 16, 48, 95])} if rng.random() < 0.8 else rng.choice([0, 12]),
                },
            })

        boss_key = rng.choice(bosses)
        boss_disabled = rng.random() < 0.15
        hands_info = {}
        for hname in HAND_TYPES:
            hands_info[hname] = {
                "level": rng.randint(1, 6),
                "chips": rng.choice([10, 30, 55, 120]),
                "mult": rng.choice([1, 2, 4, 8]),
                "played": rng.randint(0, 12),
                "played_this_round": rng.choice([0, 0, 1, 2]),
            }

        obs: dict[str, Any] = {
            "hand": hand,
            "jokers": jokers,
            "consumables": [],
            "deck_size": rng.randint(10, 52),
            "hands": hands_info,
            "blind": {
                "key": boss_key,
                "disabled": boss_disabled,
                "boss": bool(boss_key),
                "chips": rng.choice([100, 300, 1200, 8000, 50000]),
                "eye_hands": rng.sample(HAND_TYPES, k=rng.randint(0, 5)) if boss_key == "bl_eye" else [],
                "mouth_hand": rng.choice([None] + list(HAND_TYPES)) if boss_key == "bl_mouth" else None,
            },
            "game": {
                "chips": rng.choice([0, 150, 1000]),
                "ante": rng.randint(1, 8),
                "round": rng.randint(1, 24),
                "dollars": rng.randint(-5, 60),
                "joker_slots": rng.choice([4, 5, 6]),
            },
            "current_round": {
                "hands_left": rng.randint(1, 4),
                "discards_left": rng.randint(0, 3),
            },
        }
        can_disc = obs["current_round"]["discards_left"] > 0
        legal = [["PlayHand", [0]]] + ([["Discard", [0]]] if can_disc else [])

        # Check direct estimate_play_score parity on random subsets
        for _ in range(8):
            k = rng.randint(1, min(5, n))
            sub = tuple(sorted(rng.sample(range(n), k)))
            r_est, r_cons, r_ht, r_ban = estimate_play_score(obs, sub)
            f_est, f_cons, f_ht, f_ban = estimate_play_score_fast(obs, sub)
            subset_checks += 1
            if (r_est != f_est) or (r_cons != f_cons) or (r_ht != f_ht) or (r_ban != f_ban):
                raise AssertionError(
                    f"Synthetic subset mismatch case={case_i} sub={sub}: "
                    f"ref={(r_est, r_cons, r_ht, r_ban)} vs fast={(f_est, f_cons, f_ht, f_ban)}"
                )

        # Check full choose() parity
        r_mv = ref.choose(obs, legal)
        f_mv = fast.choose(obs, legal)
        if r_mv != f_mv:
            raise AssertionError(f"Synthetic choose mismatch case={case_i}: ref={r_mv} vs fast={f_mv}")

    # Test empty hand & fallback (n > 64)
    assert fast.choose({"hand": []}, []) == ref.choose({"hand": []}, [])
    big_hand = [{"rank": "Ace", "suit": "Spades", "key": "", "ability": {}} for _ in range(66)]
    big_obs = {
        "hand": big_hand,
        "jokers": [],
        "blind": {"key": "", "disabled": False, "chips": 300},
        "game": {"chips": 0, "ante": 1, "round": 1, "dollars": 4},
        "current_round": {"hands_left": 4, "discards_left": 3},
        "hands": {},
    }
    assert fast.choose(big_obs, [["PlayHand", [0]]]) == ref.choose(big_obs, [["PlayHand", [0]]])

    print(f"[PASS] Synthetic edge cases: 250 full choose() + {subset_checks} direct subset checks + fallback = 100% exact")
    return subset_checks


def collect_positions_from_games(
    records: list[dict[str, Any]],
    max_positions: int,
    seed_filter_desc: str,
) -> list[tuple[dict[str, Any], list[list[Any]], int]]:
    """Replay tapes via jackdaw to collect authentic (obs, hand_legal, ante) tactical positions."""
    positions: list[tuple[dict[str, Any], list[list[Any]], int]] = []
    for rec in records:
        seed = rec["seed"]
        tape = rec.get("tape") or []
        g = Game.new(BACK, STAKE, seed)
        for mv in tape:
            if g.phase.value == "selecting_hand":
                obs = g.player_view(1234567)
                rl = raw_legal_actions(g)
                hl = enumerate_hand_legal(obs, rl)
                if hl:
                    positions.append((obs, hl, int(g.ante)))
                    if len(positions) >= max_positions:
                        print(f"Collected {len(positions)} positions from {seed_filter_desc}")
                        return positions
            g.step(mv)
    print(f"Collected {len(positions)} positions from {seed_filter_desc}")
    return positions


def main() -> None:
    ref = Tactics()
    fast = FastTactics(require_native=True)
    assert fast.native_loaded, "Native library did not load!"

    # 1. Synthetic edge cases
    test_synthetic_edge_cases(ref, fast)

    # 2. Collect real positions from:
    #    (a) 200 dev autonomous games (prioritize later antes + sample early antes)
    dev_games = [json.loads(l) for l in gzip.open("results/stage2/baseline/games.jsonl.gz", "rt")]
    dev_late = [g for g in dev_games if g.get("ante", 1) >= 4]
    dev_early = [g for g in dev_games if g.get("ante", 1) < 4][:25]
    dev_selected = dev_late + dev_early
    dev_positions = collect_positions_from_games(dev_selected, 900, "dev autonomous games (Antes 1-8)")

    #    (b) TRAIN group tapes ONLY (verified against results/groups.json)
    groups = json.loads(Path("results/groups.json").read_text())
    train_tapes: list[dict[str, Any]] = []
    with gzip.open("data/blue-8/tapes.jsonl.gz", "rt") as f:
        for line in f:
            rec = json.loads(line)
            rid = rec.get("id") or rec.get("run_id")
            if groups.get(rid) == "train":
                train_tapes.append(rec)
    rng = random.Random(17)
    # Sort to get a mix of winning / deep-ante train games and random train games
    train_tapes.sort(key=lambda r: (r.get("ante", 1), r.get("blinds", 0)), reverse=True)
    train_selected = train_tapes[:20] + rng.sample(train_tapes[20:], min(25, len(train_tapes) - 20))
    train_positions = collect_positions_from_games(train_selected, 1200, "TRAIN group tapes (Antes 1-8)")

    all_positions = dev_positions + train_positions
    ante_counts = Counter(a for _, _, a in all_positions)
    print(f"Total real tactical positions: {len(all_positions)}, ante distribution: {dict(sorted(ante_counts.items()))}")

    # Differential check on ALL collected positions
    mismatches = 0
    for idx, (obs, hl, ante) in enumerate(all_positions):
        r_mv = ref.choose(obs, hl)
        f_mv = fast.choose(obs, hl)
        if r_mv != f_mv:
            mismatches += 1
            if mismatches <= 5:
                print(f"MISMATCH at pos={idx} ante={ante}: ref={r_mv} vs fast={f_mv}")
    if mismatches > 0:
        raise SystemExit(f"FAILED: {mismatches}/{len(all_positions)} mismatches!")
    print(f"[PASS] Differential test: {len(all_positions)}/{len(all_positions)} (100.00%) EXACT move matches!")

    # 3. Direct benchmark on the same real positions
    # Warmup
    for obs, hl, _ in all_positions[:20]:
        ref.choose(obs, hl)
        fast.choose(obs, hl)

    t0 = time.perf_counter()
    for obs, hl, _ in all_positions:
        ref.choose(obs, hl)
    t_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    for obs, hl, _ in all_positions:
        fast.choose(obs, hl)
    t_fast = time.perf_counter() - t0

    print(
        f"[BENCH] choose() on {len(all_positions)} positions: "
        f"Tactics={t_ref:.3f}s ({t_ref/len(all_positions)*1000:.3f} ms/pos) vs "
        f"FastTactics={t_fast:.3f}s ({t_fast/len(all_positions)*1000:.3f} ms/pos) -> "
        f"{t_ref/t_fast:.2f}x speedup"
    )

    # 4. Full-game end-to-end equivalence + wall-clock benchmark on 15 dev seeds
    dev_seeds = json.loads(Path("results/stage2/dev_seeds.json").read_text())[:15]
    shop = BCShop()
    t0 = time.perf_counter()
    ref_games = [run_game(s, ref, shop, view_key=42, verify=False) for s in dev_seeds]
    t_ref_g = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast_games = [run_game(s, fast, shop, view_key=42, verify=False) for s in dev_seeds]
    t_fast_g = time.perf_counter() - t0

    for s, rg, fg in zip(dev_seeds, ref_games, fast_games):
        assert rg["tape"] == fg["tape"], f"Full-game tape mismatch on dev seed {s}!"
        assert rg["final_state_hash"] == fg["final_state_hash"], f"Hash mismatch on {s}!"
        assert rg["blinds"] == fg["blinds"] and rg["ante"] == fg["ante"]
    tot_tactical = sum(g["play_count"] + g["discard_count"] for g in ref_games)
    print(
        f"[PASS] Full-game e2e on {len(dev_seeds)} dev seeds ({tot_tactical} tactical moves): "
        f"100% identical tapes & hashes! "
        f"Wall clock: Tactics={t_ref_g:.3f}s vs FastTactics={t_fast_g:.3f}s -> {t_ref_g/t_fast_g:.2f}x full-game speedup"
    )


if __name__ == "__main__":
    main()
