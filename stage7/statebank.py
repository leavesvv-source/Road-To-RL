#!/usr/bin/env python3
"""Stage 7 Phase 0 & StateBank builder:
1. Build legal midgame StateBank (strictly from disjoint training seeds S7BANK_*)
2. Build frozen late-game conditional eval set (strictly from disjoint unseen seeds S7LATE_*)
3. Run Phase 0 zero-training shop temperature sweep (G0..G4) on S6-C@2M (1,000 pilot seeds)
4. Run Phase 0 15-game Ante 8 2x2 counterfactual diagnosis (public-info deployable vs hindsight)
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from jackdaw.core.game import Game

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import bc_pilot
from stage2.control import (
    BACK,
    DEFAULT_MAX_FREE_MOVES,
    DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    DEFAULT_MAX_STEPS,
    FREE_ACTION_KINDS,
    STAKE,
    _validate_hand_move,
    enumerate_hand_legal,
    filter_shop_legal,
    is_win_state,
    raw_legal_actions,
)
from stage2.evaluate import load_seeds, summarize_records
from stage2.ppo import masked_categorical_stats
from stage3.monitor import DEFAULT_PILOT_SEEDS, _guard_not_test_seeds, enrich_summary
from stage5.actions import (
    expand_stage5_shop_actions,
    extract_extra_action_features,
    featurize_stage5_shop,
    generate_tarot_targets,
    perm_to_swaps,
    topk_joker_reorders,
)
from stage5.env import make_frozen_tactics
from stage6.model import Stage6ActorCritic, collate_s6
from stage7 import make_disjoint_seeds
from stage7.combat import COMBAT_CONSUMABLE_PRIORITY, capture_public_joker_keys

BUCKETS = ("A4_shop", "A5_shop", "A6_shop", "A7_shop", "A8_shop", "A8_blind", "boss")

_W_TACTICS: Any = None
_W_MODEL: Stage6ActorCritic | None = None


def _init_s6_worker(ckpt_path: str) -> None:
    global _W_TACTICS, _W_MODEL
    torch.set_num_threads(1)
    _W_TACTICS = make_frozen_tactics()
    _W_MODEL = Stage6ActorCritic()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ms = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    _W_MODEL.load_state_dict(ms, strict=True)
    _W_MODEL.eval()


def _seed_rng(tag: str, seed_str: str) -> tuple[int, int]:
    d = hashlib.blake2b(f"{tag}:{seed_str}".encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(d[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF, int.from_bytes(d[8:], "little")


def _collect_snapshots_one_seed(args: tuple[str, bool, float, int]) -> list[dict[str, Any]]:
    seed_str, sample, temp, max_per_game = args
    rng_seed, vkey = _seed_rng("bank", seed_str)
    random.seed(rng_seed)
    np.random.seed(rng_seed & 0xFFFF_FFFF)
    torch.manual_seed(rng_seed)

    g = Game.new(BACK, STAKE, seed_str)
    tape: list[list[Any]] = []
    cleared_milestones: set[tuple[int, str]] = set()
    pre_boss_jokers: list[str] = []
    captured: list[dict[str, Any]] = []
    captured_buckets: set[str] = set()

    blinds_beaten = 0
    shop_visit_steps = 0
    reordered_this_shop = False
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()
    free_in_row = 0

    try:
        while len(tape) < DEFAULT_MAX_STEPS:
            pre_phase = g.phase.value
            if pre_phase == "game_over" or is_win_state(pre_phase, int(g.ante), bool(g.won)):
                break
            pre_ante = int(g.ante)
            pre_bod = ""
            obs: dict[str, Any] | None = None
            moves: list[list[Any]] = []

            if pre_phase == "blind_select":
                obs_bs = g.player_view(vkey)
                bod_bs = str((obs_bs.get("game") or {}).get("blind_on_deck") or "")
                if bod_bs == "Boss":
                    pre_boss_jokers = capture_public_joker_keys(obs_bs)
                # Capture A8_blind (Big/Small) and A8 Boss entry
                if pre_ante == 8:
                    bname = "boss" if bod_bs == "Boss" else ("A8_blind" if bod_bs == "Big" else None)
                    if bname and bname not in captured_buckets:
                        captured_buckets.add(bname)
                        captured.append({
                            "bucket": bname,
                            "seed": seed_str,
                            "prefix_tape": [list(m) for m in tape],
                            "cleared_milestones": [[int(a), str(b)] for a, b in sorted(cleared_milestones)],
                            "ante": pre_ante,
                            "blind_on_deck": bod_bs,
                            "phase": pre_phase,
                            "state_hash": g.state_hash(),
                            "dollars": float((obs_bs.get("game") or {}).get("dollars", 0)),
                            "blinds_beaten": int(blinds_beaten),
                            "pre_boss_jokers": list(pre_boss_jokers),
                        })
                moves = [["SelectBlind"]]
            elif pre_phase == "round_eval":
                moves = [["CashOut"]]
            elif pre_phase == "selecting_hand":
                obs = g.player_view(vkey)
                pre_bod = str((obs.get("game") or {}).get("blind_on_deck") or "")
                raw_legal = raw_legal_actions(g)
                hand_legal = enumerate_hand_legal(obs, raw_legal)
                if not hand_legal:
                    break
                chosen = _W_TACTICS.choose(obs, hand_legal)
                moves = [_validate_hand_move(chosen, hand_legal)]
            elif pre_phase in ("shop", "pack_opening"):
                obs = g.player_view(vkey)
                # Capture first shop entry of Ante 4, 5, 6, 7, 8
                if pre_phase == "shop" and shop_visit_steps == 0 and 4 <= pre_ante <= 8:
                    bname = f"A{pre_ante}_shop"
                    if bname not in captured_buckets:
                        captured_buckets.add(bname)
                        captured.append({
                            "bucket": bname,
                            "seed": seed_str,
                            "prefix_tape": [list(m) for m in tape],
                            "cleared_milestones": [[int(a), str(b)] for a, b in sorted(cleared_milestones)],
                            "ante": pre_ante,
                            "blind_on_deck": str((obs.get("game") or {}).get("blind_on_deck") or ""),
                            "phase": pre_phase,
                            "state_hash": g.state_hash(),
                            "dollars": float((obs.get("game") or {}).get("dollars", 0)),
                            "blinds_beaten": int(blinds_beaten),
                            "pre_boss_jokers": list(pre_boss_jokers),
                        })
                raw_legal = raw_legal_actions(g)
                allowed = filter_shop_legal(
                    obs, raw_legal, bought_keys, sold_keys, shop_visit_steps,
                    max_shop_actions_per_visit=DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
                )
                actions, rmeta = expand_stage5_shop_actions(
                    obs, allowed, allow_reorder=True, allow_tarot_targets=True, reordered_this_shop=reordered_this_shop,
                )
                feat = featurize_stage5_shop(obs, actions, rmeta, use_blocks=False)
                feat["extra_cand"] = extract_extra_action_features(obs, actions, rmeta)
                batch = collate_s6([feat], torch.device("cpu"))
                with torch.no_grad():
                    logits, _ = _W_MODEL(batch)
                    if sample and temp > 0.0:
                        probs, _, _, _ = masked_categorical_stats(logits / temp, batch["mask"])
                        a_idx = int(torch.multinomial(probs[0], num_samples=1).item())
                    else:
                        a_idx = int(logits[0, : len(actions)].argmax().item())
                chosen_act = actions[a_idx]
                if chosen_act[0] == "ReorderJokers":
                    reordered_this_shop = True
                    moves = perm_to_swaps(tuple(chosen_act[1]))
                else:
                    moves = [chosen_act]
            else:
                break

            last_mv = None
            for mv in moves:
                if mv[0] in FREE_ACTION_KINDS:
                    if free_in_row >= DEFAULT_MAX_FREE_MOVES:
                        return _cap_per_game(captured, max_per_game)
                    free_in_row += 1
                else:
                    free_in_row = 0
                g.step(mv)
                tape.append(mv)
                last_mv = mv

            post_phase = g.phase.value
            if pre_phase == "selecting_hand" and post_phase == "round_eval":
                blinds_beaten += 1
                mkey = (pre_ante, pre_bod or f"r{g.round}")
                cleared_milestones.add(mkey)
            if pre_phase in ("shop", "pack_opening") and last_mv is not None:
                shop_visit_steps += 1
                if obs is not None:
                    if last_mv[0] == "BuyCard":
                        c, _ = bc_pilot.resolve_card(obs, last_mv)
                        ck = bc_pilot.card_key(c)
                        if ck != "__none__":
                            bought_keys.add(ck)
                    elif last_mv[0] == "SellCard":
                        c, _ = bc_pilot.resolve_card(obs, last_mv)
                        ck = bc_pilot.card_key(c)
                        if ck != "__none__":
                            sold_keys.add(ck)
                if last_mv[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
                    shop_visit_steps = 0
                    reordered_this_shop = False
                    bought_keys.clear()
                    sold_keys.clear()
    except Exception:
        return []
    return _cap_per_game(captured, max_per_game)


def _cap_per_game(items: list[dict[str, Any]], max_per_game: int) -> list[dict[str, Any]]:
    """Keep rarest (highest-ante) snapshots up to max_per_game per original seed."""
    if len(items) <= max_per_game:
        return items
    prio = {b: i for i, b in enumerate(BUCKETS)}
    items_sorted = sorted(items, key=lambda x: prio.get(x["bucket"], 0), reverse=True)
    return items_sorted[:max_per_game]


def build_statebank(
    ckpt_path: Path,
    out_path: Path,
    *,
    prefix: str,
    n_games: int,
    workers: int,
    caps: dict[str, int],
    max_per_game: int = 2,
    sample_frac: float = 0.75,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = make_disjoint_seeds(prefix, n_games)
    jobs = [(s, (i % 4) != 0 if sample_frac > 0 else False, 1.0, max_per_game) for i, s in enumerate(seeds)]
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in BUCKETS}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_s6_worker, initargs=(str(ckpt_path),)) as ex:
        for res in ex.map(_collect_snapshots_one_seed, jobs, chunksize=8):
            for entry in res:
                b = entry["bucket"]
                if b in buckets and len(buckets[b]) < caps.get(b, 500):
                    buckets[b].append(entry)

    # Verify a random sample of restored states match state_hash bit-for-bit
    verified_n = 0
    for b, entries in buckets.items():
        for e in entries[:5]:
            g = Game.new(BACK, STAKE, str(e["seed"]))
            for mv in e["prefix_tape"]:
                g.step(mv)
            if g.state_hash() != e["state_hash"]:
                raise RuntimeError(f"StateBank hash mismatch in {b} seed={e['seed']}")
            verified_n += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "prefix": prefix,
        "source_ckpt": str(ckpt_path),
        "n_games_scanned": n_games,
        "counts": {b: len(buckets[b]) for b in BUCKETS},
        "verified_sample": verified_n,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "buckets": buckets,
    }
    tmp = out_path.with_suffix(".tmp.gz")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    tmp.replace(out_path)
    meta = {k: v for k, v in payload.items() if k != "buckets"}
    print(f"[statebank] wrote {out_path} {json.dumps(meta)}", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Phase 0-1: Zero-Training Shop Temperature Sweep (G0..G4) on S6-C@2M
# ---------------------------------------------------------------------------

def _eval_temp_one(args: tuple[str, str, int]) -> dict[str, Any]:
    seed_str, mode, rep = args
    rng_seed, vkey = _seed_rng(f"temp:{mode}:{rep}", seed_str)
    random.seed(rng_seed)
    np.random.seed(rng_seed & 0xFFFF_FFFF)
    torch.manual_seed(rng_seed)

    g = Game.new(BACK, STAKE, seed_str)
    tape: list[list[Any]] = []
    blinds_beaten = 0
    shop_decisions = 0
    rerolls = 0
    ent_sum = 0.0
    shop_visit_steps = 0
    reordered_this_shop = False
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()
    free_in_row = 0
    end_reason = "truncated"

    while len(tape) < DEFAULT_MAX_STEPS:
        pre_phase = g.phase.value
        if pre_phase == "game_over":
            end_reason = "lost"
            break
        if is_win_state(pre_phase, int(g.ante), bool(g.won)):
            end_reason = "won"
            break
        pre_ante = int(g.ante)
        obs = None
        moves: list[list[Any]] = []
        if pre_phase == "blind_select":
            moves = [["SelectBlind"]]
        elif pre_phase == "round_eval":
            moves = [["CashOut"]]
        elif pre_phase == "selecting_hand":
            obs = g.player_view(vkey)
            raw_legal = raw_legal_actions(g)
            hand_legal = enumerate_hand_legal(obs, raw_legal)
            moves = [_validate_hand_move(_W_TACTICS.choose(obs, hand_legal), hand_legal)]
        elif pre_phase in ("shop", "pack_opening"):
            obs = g.player_view(vkey)
            raw_legal = raw_legal_actions(g)
            allowed = filter_shop_legal(
                obs, raw_legal, bought_keys, sold_keys, shop_visit_steps,
                max_shop_actions_per_visit=DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
            )
            actions, rmeta = expand_stage5_shop_actions(
                obs, allowed, allow_reorder=True, allow_tarot_targets=True, reordered_this_shop=reordered_this_shop,
            )
            feat = featurize_stage5_shop(obs, actions, rmeta, use_blocks=False)
            feat["extra_cand"] = extract_extra_action_features(obs, actions, rmeta)
            batch = collate_s6([feat], torch.device("cpu"))
            with torch.no_grad():
                logits, _ = _W_MODEL(batch)
                probs1, _, ent1, _ = masked_categorical_stats(logits, batch["mask"])
                ent_sum += float(ent1[0].item())
                if mode == "G0":
                    temp = 0.0
                elif mode == "G1":
                    temp = 0.3
                elif mode == "G2":
                    temp = 0.6
                elif mode == "G3":
                    temp = 1.0
                elif mode == "G4":
                    temp = 0.5 if pre_ante >= 6 else 0.0
                else:
                    raise ValueError(mode)
                if temp <= 0.0:
                    a_idx = int(logits[0, : len(actions)].argmax().item())
                else:
                    p_t, _, _, _ = masked_categorical_stats(logits / temp, batch["mask"])
                    a_idx = int(torch.multinomial(p_t[0], num_samples=1).item())
            chosen_act = actions[a_idx]
            if chosen_act[0] == "ReorderJokers":
                reordered_this_shop = True
                moves = perm_to_swaps(tuple(chosen_act[1]))
            else:
                if chosen_act[0] == "Reroll":
                    rerolls += 1
                moves = [chosen_act]
        last_mv = None
        for mv in moves:
            if mv[0] in FREE_ACTION_KINDS:
                if free_in_row >= DEFAULT_MAX_FREE_MOVES:
                    end_reason = "truncated"
                    break
                free_in_row += 1
            else:
                free_in_row = 0
            g.step(mv)
            tape.append(mv)
            last_mv = mv
        post_phase = g.phase.value
        if pre_phase == "selecting_hand" and post_phase == "round_eval":
            blinds_beaten += 1
        if pre_phase in ("shop", "pack_opening"):
            shop_decisions += 1
            if last_mv is not None:
                shop_visit_steps += 1
                if obs is not None:
                    if last_mv[0] == "BuyCard":
                        c, _ = bc_pilot.resolve_card(obs, last_mv)
                        ck = bc_pilot.card_key(c)
                        if ck != "__none__":
                            bought_keys.add(ck)
                    elif last_mv[0] == "SellCard":
                        c, _ = bc_pilot.resolve_card(obs, last_mv)
                        ck = bc_pilot.card_key(c)
                        if ck != "__none__":
                            sold_keys.add(ck)
                if last_mv[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
                    shop_visit_steps = 0
                    reordered_this_shop = False
                    bought_keys.clear()
                    sold_keys.clear()
        if post_phase == "game_over":
            end_reason = "lost"
            break
        if is_win_state(post_phase, int(g.ante), bool(g.won)):
            end_reason = "won"
            break

    return {
        "seed": seed_str,
        "end_reason": end_reason,
        "blinds": blinds_beaten,
        "ante": int(g.ante),
        "won": end_reason == "won",
        "shop_decisions": shop_decisions,
        "rerolls": rerolls,
        "mean_entropy": ent_sum / max(1, shop_decisions),
    }


def run_temp_sweep(ckpt_path: Path, out_path: Path, seeds_path: Path = DEFAULT_PILOT_SEEDS, workers: int = 12) -> dict[str, Any]:
    _guard_not_test_seeds(seeds_path)
    seeds = load_seeds(seeds_path)
    modes = ("G0", "G1", "G2", "G3", "G4")
    results: dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_s6_worker, initargs=(str(ckpt_path),)) as ex:
        for mode in modes:
            t0 = time.perf_counter()
            recs = list(ex.map(_eval_temp_one, [(s, mode, 0) for s in seeds], chunksize=8))
            n = len(recs)
            wins = sum(1 for r in recs if r["won"])
            a5 = sum(1 for r in recs if r["ante"] >= 5)
            a6 = sum(1 for r in recs if r["ante"] >= 6)
            a8 = sum(1 for r in recs if r["ante"] >= 8)
            bl = sum(r["blinds"] for r in recs) / n
            rerolls_100 = 100.0 * sum(r["rerolls"] for r in recs) / max(1, sum(r["shop_decisions"] for r in recs))
            ment = sum(r["mean_entropy"] for r in recs) / n
            # Wilson 95%
            z = 1.959963984540054
            p = wins / n
            denom = 1.0 + z * z / n
            cen = (p + z * z / (2 * n)) / denom
            half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
            results[mode] = {
                "n": n,
                "wins": wins,
                "win_rate": round(p, 5),
                "wilson95": [round(max(0.0, cen - half), 5), round(min(1.0, cen + half), 5)],
                "mean_blinds": round(bl, 4),
                "a5": a5,
                "a6": a6,
                "a8": a8,
                "rerolls_per_100_shop": round(rerolls_100, 2),
                "mean_entropy": round(ment, 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            print(f"[phase0-temp] {mode}: blinds={bl:.3f} a5={a5} a6={a6} a8={a8} wins={wins} ({results[mode]['elapsed_s']}s)", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"ckpt": str(ckpt_path), "modes": results}, indent=2) + "\n", encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# Phase 0-2: 15-Game A8 2x2 Counterfactual Diagnosis (Public-Info Heuristic)
# ---------------------------------------------------------------------------

def _enhanced_combat_heuristic(g: Game, obs: dict[str, Any], raw_legal: list[list[Any]], hand_legal: list[list[Any]], tactics: Any, reordered: bool, cons_used: int) -> tuple[list[list[Any]], bool, int]:
    """Strictly public-info deployable enhanced combat rule for Phase 0 counterfactual diagnosis."""
    # 1. Reorder jokers if visible gain > 0.05 and not yet reordered
    jokers = obs.get("jokers") or []
    if not reordered and any(isinstance(j, dict) and not j.get("face_down") for j in jokers):
        reords = topk_joker_reorders(obs, k=1, max_swaps=6)
        if reords and reords[0][1] > 0.05:
            return perm_to_swaps(reords[0][0]), True, cons_used
    # 2. Use high-impact combat consumables (Glass/Steel/Death/Strength/Empress/Heirophant/Aura/Cryptid)
    if cons_used < 3:
        cons_list = obs.get("consumables") or []
        raw_cons = [a for a in raw_legal if a and a[0] == "UseConsumable"]
        best_c = None
        for act in raw_cons:
            c_idx = int(act[1]) if len(act) > 1 and isinstance(act[1], int) else -1
            card = cons_list[c_idx] if 0 <= c_idx < len(cons_list) else None
            ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
            prio = COMBAT_CONSUMABLE_PRIORITY.get(ck, 0.0)
            if prio >= 0.70:
                if len(act) >= 3 and isinstance(act[2], list) and act[2]:
                    tsets = generate_tarot_targets(obs, ck, list(act[2]), max_combos=2)
                    mv = ["UseConsumable", act[1], tsets[0]]
                else:
                    mv = list(act)
                if best_c is None or prio > best_c[0]:
                    best_c = (prio, mv)
        if best_c is not None:
            return [best_c[1]], reordered, cons_used + 1
    # 3. Default FastTactics play/discard
    mv = _validate_hand_move(tactics.choose(obs, hand_legal), hand_legal)
    return [mv], False, 0


def run_a8_counterfactual(s6_games_gz: Path, ckpt_path: Path, out_path: Path) -> dict[str, Any]:
    """Run public-info 2x2 counterfactual (CF-00/01/10/11) on S6-C@2M's Ante 8 losses from blind start & A7-post shop."""
    tactics = make_frozen_tactics()
    model = Stage6ActorCritic()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt, strict=True)
    model.eval()

    a8_games = []
    with gzip.open(s6_games_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if int(rec.get("ante", 0)) >= 8 and rec.get("end_reason") != "won":
                a8_games.append(rec)

    def _run_from_prefix(seed_str: str, prefix: list[list[Any]], enh_shop: bool, enh_combat: bool) -> dict[str, Any]:
        g = Game.new(BACK, STAKE, seed_str)
        for mv in prefix:
            g.step(mv)
        reord_hand, cons_used = False, 0
        shop_visit, reord_shop = 0, False
        bought, sold = set(), set()
        steps = 0
        while steps < 400:
            ph = g.phase.value
            if ph == "game_over":
                return {"won": False, "ante": int(g.ante), "chips": float(g.chips)}
            if is_win_state(ph, int(g.ante), bool(g.won)):
                return {"won": True, "ante": int(g.ante), "chips": float(g.chips)}
            if ph == "blind_select":
                moves = [["SelectBlind"]]
            elif ph == "round_eval":
                moves = [["CashOut"]]
            elif ph == "selecting_hand":
                obs = g.player_view(42)
                raw = raw_legal_actions(g)
                hl = enumerate_hand_legal(obs, raw)
                if enh_combat:
                    moves, reord_hand, cons_used = _enhanced_combat_heuristic(g, obs, raw, hl, tactics, reord_hand, cons_used)
                else:
                    moves = [_validate_hand_move(tactics.choose(obs, hl), hl)]
            elif ph in ("shop", "pack_opening"):
                obs = g.player_view(42)
                raw = raw_legal_actions(g)
                allowed = filter_shop_legal(obs, raw, bought, sold, shop_visit, max_shop_actions_per_visit=DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT)
                actions, rmeta = expand_stage5_shop_actions(obs, allowed, allow_reorder=True, allow_tarot_targets=True, reordered_this_shop=reord_shop)
                feat = featurize_stage5_shop(obs, actions, rmeta, use_blocks=False)
                feat["extra_cand"] = extract_extra_action_features(obs, actions, rmeta)
                batch = collate_s6([feat], torch.device("cpu"))
                with torch.no_grad():
                    logits, _ = model(batch)
                # Enhanced shop in A7-A8: spend remaining cash aggressively (penalize NextRound while dollars >= 10)
                if enh_shop and int(g.ante) >= 7 and ph == "shop" and float((obs.get("game") or {}).get("dollars", 0)) >= 10:
                    for ai, act in enumerate(actions):
                        if act[0] == "NextRound":
                            logits[0, ai] -= 1.5
                a_idx = int(logits[0, : len(actions)].argmax().item())
                ca = actions[a_idx]
                if ca[0] == "ReorderJokers":
                    reord_shop = True
                    moves = perm_to_swaps(tuple(ca[1]))
                else:
                    moves = [ca]
                shop_visit += 1
                if ca[0] == "NextRound":
                    shop_visit, reord_shop = 0, False
                    bought.clear()
                    sold.clear()
            else:
                break
            for mv in moves:
                g.step(mv)
                steps += 1
        return {"won": bool(g.won), "ante": int(g.ante), "chips": float(g.chips)}

    # Checkpoints: failing blind start ("blind_start") and A8 Small start ("a8_start")
    summary = {"n_a8_losses": len(a8_games), "public_info_only": True, "checkpoints": {}}
    for cp_name in ("blind_start", "a8_start"):
        counts = {"CF-00": 0, "CF-01": 0, "CF-10": 0, "CF-11": 0}
        details = []
        for rec in a8_games:
            seed_str = str(rec["seed"])
            tape = rec["tape"]
            g = Game.new(BACK, STAKE, seed_str)
            cp_idx = None
            last_blind_start = 0
            a8_start_idx = None
            for idx, mv in enumerate(tape):
                if g.phase.value == "blind_select":
                    last_blind_start = idx
                    if int(g.ante) == 8 and a8_start_idx is None:
                        a8_start_idx = idx
                g.step(mv)
            assert g.state_hash() == rec["final_state_hash"], f"Hash mismatch on {seed_str}"
            cp_idx = last_blind_start if cp_name == "blind_start" else (a8_start_idx if a8_start_idx is not None else last_blind_start)
            prefix = tape[:cp_idx]
            row = {"seed": seed_str, "cp_step": cp_idx}
            for tag, es, ec in (("CF-00", False, False), ("CF-01", False, True), ("CF-10", True, False), ("CF-11", True, True)):
                res = _run_from_prefix(seed_str, prefix, es, ec)
                row[tag] = res["won"]
                if res["won"]:
                    counts[tag] += 1
            details.append(row)
        summary["checkpoints"][cp_name] = {"wins": counts, "details": details}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[phase0-cf] {json.dumps({k: v['wins'] for k, v in summary['checkpoints'].items()})}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 7 Phase 0 & StateBank tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bank = sub.add_parser("build-bank")
    p_bank.add_argument("--ckpt", type=Path, required=True)
    p_bank.add_argument("--out", type=Path, required=True)
    p_bank.add_argument("--prefix", default="S7BANK")
    p_bank.add_argument("--n-games", type=int, default=4000)
    p_bank.add_argument("--workers", type=int, default=14)
    p_bank.add_argument("--mode", choices=("train", "late_eval"), default="train")

    p_temp = sub.add_parser("temp-sweep")
    p_temp.add_argument("--ckpt", type=Path, required=True)
    p_temp.add_argument("--out", type=Path, required=True)
    p_temp.add_argument("--seeds", type=Path, default=DEFAULT_PILOT_SEEDS)
    p_temp.add_argument("--workers", type=int, default=14)

    p_cf = sub.add_parser("counterfactual")
    p_cf.add_argument("--s6-games", type=Path, required=True)
    p_cf.add_argument("--ckpt", type=Path, required=True)
    p_cf.add_argument("--out", type=Path, required=True)

    ns = ap.parse_args()
    if ns.cmd == "build-bank":
        caps = (
            {"A4_shop": 600, "A5_shop": 600, "A6_shop": 600, "A7_shop": 400, "A8_shop": 250, "A8_blind": 250, "boss": 250}
            if ns.mode == "train"
            else {"A4_shop": 0, "A5_shop": 0, "A6_shop": 500, "A7_shop": 300, "A8_shop": 200, "A8_blind": 0, "boss": 0}
        )
        build_statebank(
            ns.ckpt, ns.out, prefix=ns.prefix, n_games=ns.n_games, workers=ns.workers,
            caps=caps, max_per_game=(2 if ns.mode == "train" else 1),
            sample_frac=(0.75 if ns.mode == "train" else 0.0),
        )
    elif ns.cmd == "temp-sweep":
        run_temp_sweep(ns.ckpt, ns.out, seeds_path=ns.seeds, workers=ns.workers)
    elif ns.cmd == "counterfactual":
        run_a8_counterfactual(ns.s6_games, ns.ckpt, ns.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
