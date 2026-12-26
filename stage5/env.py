"""Stage 5 unified game controller and combat/shop policy adapters.

Produces 100% standard Jackdaw tapes verified via stage2.control.verify_tape.
Supports:
- S5-A (s5a_cont): Stage 4 build policy + frozen FastTactics/Tactics
- S5-B (s5b_blocks): SharedBuildEncoder + compact econ residual + frozen tactics
- S5-C (s5c_actions): S5-B + Top-K joker reorder (expanded to SwapJokersLeft) + tarot targets
- S5-D (s5d_joint): S5-C + joint TacticsNet with shared build injection & combat PPO transitions
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import secrets
import time
from typing import Any
import uuid

import numpy as np
import torch
from jackdaw.core.game import Game

import bc_pilot
from stage2.control import (
    BACK,
    DEFAULT_MAX_FREE_MOVES,
    DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    DEFAULT_MAX_STEPS,
    ENGINE_VERSION,
    FREE_ACTION_KINDS,
    STAKE,
    TAPE_FORMAT,
    TRACK,
    _ACTION_VERSION,
    _validate_hand_move,
    enumerate_hand_legal,
    filter_shop_legal,
    is_win_state,
    raw_legal_actions,
    verify_tape,
)
from stage2.ppo import BLIND_REWARD, WIN_REWARD, masked_categorical_stats
from stage2.tactics import (
    _enumerate_candidates,
    _f,
    can_discard_from_obs,
    estimate_play_score,
    extract_features as extract_tactics_features,
)
from stage5.actions import (
    expand_stage5_shop_actions,
    extract_structured_state,
    featurize_stage5_shop,
    perm_to_swaps,
)
from stage5.model import Stage5Agent, collate_combat, collate_shop


@dataclass
class S5Transition:
    phase: int  # 0=combat, 1=shop/pack
    feature: dict[str, Any]
    action: int
    old_logp: float
    old_value: float
    reward: float = 0.0
    blind_reward: float = 0.0
    win_reward: float = 0.0


def make_frozen_tactics() -> Any:
    torch.set_num_threads(1)
    if os.environ.get("BALATRO_FAST") == "1":
        try:
            from stage3.fast_tactics import FastTactics
            return FastTactics()
        except Exception:
            pass
    from stage2.tactics import Tactics
    return Tactics()


def _score_subsets_fast(
    obs: dict[str, Any],
    cands: list[tuple[int, ...]],
    fast_tactics: Any | None,
) -> list[tuple[float, float, bool]]:
    """Return [(est_score, cons_score, is_banned), ...] using C++ fast_score when available."""
    if fast_tactics is not None and hasattr(fast_tactics, "_score_batch_native"):
        res = fast_tactics._score_batch_native(obs, cands)
        if res is not None:
            return [(float(e), float(c), bool(b)) for e, c, b in res]
    out: list[tuple[float, float, bool]] = []
    for sub in cands:
        est, cons, _, banned = estimate_play_score(obs, sub)
        out.append((float(est), float(cons), bool(banned)))
    return out


def build_combat_candidates(
    obs: dict[str, Any],
    can_disc: bool,
    act_l: np.ndarray,
    cnt_l: np.ndarray,
    card_l: np.ndarray,
    fast_tactics: Any | None,
    *,
    max_play: int = 6,
    max_disc: int = 2,
) -> tuple[list[Any] | None, list[list[Any]], list[float]]:
    """Return `(guaranteed_win_move, top_k_moves, score_bonuses)` for combat decision.

    Aligned with stage2.tactics score coherence prior so S5-D starts at exact FastTactics parity.
    """
    hand = obs.get("hand") or []
    n = len(hand)
    forced_idxs = [i for i, c in enumerate(hand) if c.get("forced")]
    blind = obs.get("blind") or {}
    boss_key = str(blind.get("key") or "")
    boss_disabled = bool(blind.get("disabled"))
    exact_five = (not boss_disabled) and (boss_key == "bl_psychic") and (n >= 5)

    play_card_l = card_l[:, 0]
    cands = _enumerate_candidates(n, forced_idxs, exact_five, play_card_l)
    if not cands:
        fb = sorted(set(forced_idxs[:5])) or [0]
        return ["PlayHand", fb], [], []

    scores = _score_subsets_fast(obs, cands, fast_tactics)
    game = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    needed = max(1.0, _f(blind.get("chips"), 300.0)) - max(0.0, _f(game.get("chips"), 0.0))
    hands_left = int(_f(cr.get("hands_left"), 1.0))

    # Neural prior log-likelihood for each play subset
    pc_l = cnt_l[0]
    pc_lp = pc_l - float(np.max(pc_l)) - math.log(float(np.sum(np.exp(pc_l - float(np.max(pc_l))))))
    lp1 = -np.logaddexp(0.0, -play_card_l)
    lp0 = -np.logaddexp(0.0, play_card_l)
    s_lp0 = float(np.sum(lp0))
    diff_lp = lp1 - lp0

    best_win: tuple[float, float, tuple[int, ...]] | None = None
    scored_play: list[tuple[float, float, tuple[int, ...]]] = []
    max_est = 0.0
    for sub, (est, cons, banned) in zip(cands, scores):
        if banned:
            continue
        if est > max_est:
            max_est = est
        nn_lp = float(pc_lp[len(sub) - 1]) + s_lp0 + float(sum(diff_lp[i] for i in sub))
        if cons >= needed:
            key = (nn_lp, cons)
            if best_win is None or key > (best_win[0], best_win[1]):
                best_win = (key[0], key[1], sub)
        scored_play.append((est, nn_lp, sub))

    if best_win is not None:
        return ["PlayHand", list(best_win[2])], [], []

    if not scored_play:
        if can_disc:
            forced_set = set(forced_idxs[:5])
            k_min, k_max = max(1, len(forced_set)), min(5, n)
            rem = sorted([i for i in range(n) if i not in forced_set], key=lambda i: float(card_l[i, 1]), reverse=True)
            best_k = max(range(k_min, k_max + 1), key=lambda k: float(cnt_l[1, k - 1]))
            return ["Discard", sorted(list(forced_set) + rem[: max(0, best_k - len(forced_set))])], [], []
        return ["PlayHand", list(cands[0])], [], []

    log_max = math.log1p(max(1.0, max_est))
    score_w = 3.2 if hands_left <= 1 else 2.2

    # Compute FastTactics coherent score for every play candidate
    play_ranked = sorted(
        [(nn_lp + score_w * (math.log1p(max(0.0, est)) / max(1e-6, log_max)), est, nn_lp, sub) for est, nn_lp, sub in scored_play],
        key=lambda x: x[0],
        reverse=True,
    )
    best_play_coherence = play_ranked[0][0]

    moves: list[list[Any]] = []
    bonuses: list[float] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()

    def _add(kind: str, idxs: list[int], bonus: float) -> None:
        t = (kind, tuple(idxs))
        if t not in seen:
            seen.add(t)
            moves.append([kind, idxs])
            bonuses.append(float(bonus))

    # Top-4 by FastTactics coherent score + Top-2 by raw estimated score
    for _, est, _, sub in play_ranked[:4]:
        rel = math.log1p(max(0.0, est)) / max(1e-6, log_max)
        _add("PlayHand", list(sub), score_w * rel)
    for est, _, sub in sorted(scored_play, key=lambda x: x[0], reverse=True)[:max_play]:
        if len(moves) >= max_play:
            break
        rel = math.log1p(max(0.0, est)) / max(1e-6, log_max)
        _add("PlayHand", list(sub), score_w * rel)

    # Top-2 discard options calibrated so Discard beats best PlayHand at exact FastTactics threshold!
    if can_disc:
        forced_set = set(forced_idxs[:5])
        k_min, k_max = max(1, len(forced_set)), min(5, n)
        dc_l = cnt_l[1]
        dc_lp = dc_l - float(np.max(dc_l)) - math.log(float(np.sum(np.exp(dc_l - float(np.max(dc_l))))))
        disc_card_l = card_l[:, 1]
        dlp1 = -np.logaddexp(0.0, -disc_card_l)
        dlp0 = -np.logaddexp(0.0, disc_card_l)
        sd_lp0 = float(np.sum(dlp0))
        ddiff = dlp1 - dlp0

        rem = sorted([i for i in range(n) if i not in forced_set], key=lambda i: float(disc_card_l[i]), reverse=True)
        ks_sorted = sorted(range(k_min, k_max + 1), key=lambda k: float(cnt_l[1, k - 1]), reverse=True)
        top_disc_ll = None
        lethal_fish_boost = 1.26 if (hands_left == 1 and max_est < needed * 0.70) else 0.0
        for k in ks_sorted[:max_disc]:
            chosen = sorted(list(forced_set) + rem[: max(0, k - len(forced_set))])
            dll = float(dc_lp[len(chosen) - 1]) + sd_lp0 + float(sum(ddiff[i] for i in chosen))
            if top_disc_ll is None:
                top_disc_ll = dll
            # Offset aligns top Discard with best PlayHand so act_logits governs Play vs Discard cleanly
            disc_bonus = (best_play_coherence - top_disc_ll) + lethal_fish_boost
            _add("Discard", chosen, disc_bonus)

    return None, moves, bonuses


def run_game_s5(
    seed: str,
    model: Stage5Agent,
    frozen_tactics: Any,
    *,
    sample: bool,
    device: torch.device = torch.device("cpu"),
    run_id: str | None = None,
    view_key: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
    max_shop_actions_per_visit: int = DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    verify: bool = False,
) -> tuple[dict[str, Any], list[S5Transition]]:
    """Run one complete Blue Deck Gold Stake episode under Stage 5 policy."""
    t0 = time.perf_counter()
    seed_str = str(seed)
    rid = str(run_id) if run_id is not None else str(uuid.uuid4())
    vkey = secrets.randbits(64) if view_key is None else int(view_key)

    allow_reorder = model.mode in ("s5c_actions", "s5d_joint")
    allow_tarot = model.mode in ("s5c_actions", "s5d_joint")
    joint_combat = model.mode == "s5d_joint"

    g = Game.new(BACK, STAKE, seed_str)
    tape: list[list[Any]] = []
    transitions: list[S5Transition] = []
    attempted: list[Any] | None = None
    end_reason = "truncated"
    error_msg: str | None = None

    blinds_beaten = 0
    first_shop = False
    shop_decisions = 0
    pack_decisions = 0
    reorder_count = 0
    tarot_target_count = 0
    play_count = 0
    discard_count = 0
    free_actions = 0
    free_in_row = 0

    shop_visit_steps = 0
    reordered_this_shop = False
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()

    model.eval()
    try:
        while True:
            pre_phase = g.phase.value
            if pre_phase == "game_over":
                end_reason = "lost"
                break
            if is_win_state(pre_phase, int(g.ante), bool(g.won)):
                end_reason = "won"
                break
            if len(tape) >= max_steps:
                end_reason = "truncated"
                break

            obs_for_step: dict[str, Any] | None = None
            moves_to_exec: list[list[Any]] = []

            if pre_phase == "blind_select":
                moves_to_exec = [["SelectBlind"]]
            elif pre_phase == "round_eval":
                moves_to_exec = [["CashOut"]]
            elif pre_phase == "selecting_hand":
                obs_for_step = g.player_view(vkey)
                raw_legal = raw_legal_actions(g)
                hand_legal = enumerate_hand_legal(obs_for_step, raw_legal)
                if not hand_legal:
                    raise RuntimeError("No legal PlayHand/Discard actions in selecting_hand")

                if not joint_combat:
                    chosen = frozen_tactics.choose(obs_for_step, hand_legal)
                    moves_to_exec = [_validate_hand_move(chosen, hand_legal)]
                else:
                    can_disc = can_discard_from_obs(obs_for_step, hand_legal)
                    card_f, glob_f, t_jids, b_id = extract_tactics_features(obs_for_step, can_disc)
                    econ_v, j_ids, j_attrs, j_mask, deck_h = extract_structured_state(obs_for_step)
                    raw_batch = {
                        "econ_vec": torch.from_numpy(econ_v).unsqueeze(0).to(device),
                        "j_ids": torch.from_numpy(j_ids).unsqueeze(0).to(device),
                        "j_attrs": torch.from_numpy(j_attrs).unsqueeze(0).to(device),
                        "j_mask": torch.from_numpy(j_mask).unsqueeze(0).to(device),
                        "deck_hand": torch.from_numpy(deck_h).unsqueeze(0).to(device),
                        "card_x": torch.from_numpy(card_f).unsqueeze(0).to(device),
                        "card_mask": torch.ones((1, card_f.shape[0]), dtype=torch.bool, device=device),
                        "glob_x": torch.from_numpy(glob_f).unsqueeze(0).to(device),
                        "t_joker_ids": torch.from_numpy(t_jids.astype(np.int64)).unsqueeze(0).to(device),
                        "boss_id": torch.tensor([b_id], dtype=torch.long, device=device),
                        "can_discard": torch.tensor([can_disc], dtype=torch.bool, device=device),
                    }
                    with torch.no_grad():
                        act_l, cnt_l, card_l, val_t = model.forward_combat_raw(raw_batch)
                        win_move, top_moves, top_bonuses = build_combat_candidates(
                            obs_for_step,
                            can_disc,
                            act_l[0].cpu().numpy(),
                            cnt_l[0].cpu().numpy(),
                            card_l[0].cpu().numpy(),
                            frozen_tactics,
                        )
                        if win_move is not None:
                            moves_to_exec = [_validate_hand_move(win_move, hand_legal)]
                        else:
                            n_cards = card_f.shape[0]
                            k_cands = len(top_moves)
                            c_kind = np.array([1 if m[0] == "Discard" else 0 for m in top_moves], dtype=np.int64)
                            c_cnt = np.array([len(m[1]) - 1 for m in top_moves], dtype=np.int64)
                            c_cards = np.zeros((k_cands, n_cards), dtype=np.float32)
                            c_bonus = np.array(top_bonuses, dtype=np.float32)
                            for ci, m in enumerate(top_moves):
                                for idx_c in m[1]:
                                    c_cards[ci, idx_c] = 1.0
                            c_mask_t = torch.ones((1, k_cands), dtype=torch.bool, device=device)
                            logits = model.score_combat_candidates(
                                act_l, cnt_l, card_l, raw_batch["card_mask"],
                                torch.from_numpy(c_kind).unsqueeze(0).to(device),
                                torch.from_numpy(c_cnt).unsqueeze(0).to(device),
                                torch.from_numpy(c_cards).unsqueeze(0).to(device),
                                c_mask_t,
                                torch.from_numpy(c_bonus).unsqueeze(0).to(device),
                            )
                            probs, log_probs, _, _ = masked_categorical_stats(logits, c_mask_t)
                            if sample:
                                a_idx = int(torch.multinomial(probs[0], num_samples=1).item())
                                feat_c = {
                                    "econ_vec": econ_v,
                                    "j_ids": j_ids,
                                    "j_attrs": j_attrs,
                                    "j_mask": j_mask,
                                    "deck_hand": deck_h,
                                    "card_x": card_f,
                                    "glob_x": glob_f,
                                    "t_joker_ids": t_jids.astype(np.int64),
                                    "boss_id": int(b_id),
                                    "can_discard": bool(can_disc),
                                    "cand_kind": c_kind,
                                    "cand_cnt": c_cnt,
                                    "cand_cards": c_cards,
                                    "cand_bonus": c_bonus,
                                }
                                transitions.append(
                                    S5Transition(
                                        phase=0,
                                        feature=feat_c,
                                        action=a_idx,
                                        old_logp=float(log_probs[0, a_idx].item()),
                                        old_value=float(val_t[0].item()),
                                    )
                                )
                            else:
                                a_idx = int(logits[0].argmax().item())
                            moves_to_exec = [_validate_hand_move(top_moves[a_idx], hand_legal)]

            elif pre_phase in ("shop", "pack_opening"):
                if pre_phase == "shop":
                    first_shop = True
                obs_for_step = g.player_view(vkey)
                raw_legal = raw_legal_actions(g)
                allowed = filter_shop_legal(
                    obs_for_step,
                    raw_legal,
                    bought_keys,
                    sold_keys,
                    shop_visit_steps,
                    max_shop_actions_per_visit=max_shop_actions_per_visit,
                )
                actions, reorder_meta = expand_stage5_shop_actions(
                    obs_for_step,
                    allowed,
                    allow_reorder=allow_reorder,
                    allow_tarot_targets=allow_tarot,
                    reordered_this_shop=reordered_this_shop,
                )
                feat = featurize_stage5_shop(
                    obs_for_step, actions, reorder_meta, use_blocks=model.use_blocks
                )
                batch = collate_shop([feat], device, use_blocks=model.use_blocks)
                with torch.no_grad():
                    logits, val_t = model.forward_shop(batch)
                    probs, log_probs, _, _ = masked_categorical_stats(logits, batch["mask"])
                    if sample:
                        a_idx = int(torch.multinomial(probs[0], num_samples=1).item())
                        transitions.append(
                            S5Transition(
                                phase=1,
                                feature=feat,
                                action=a_idx,
                                old_logp=float(log_probs[0, a_idx].item()),
                                old_value=float(val_t[0].item()),
                            )
                        )
                    else:
                        a_idx = int(logits[0, : len(actions)].argmax().item())

                chosen_act = actions[a_idx]
                if chosen_act[0] == "ReorderJokers":
                    reordered_this_shop = True
                    reorder_count += 1
                    moves_to_exec = perm_to_swaps(tuple(chosen_act[1]))
                else:
                    if allow_tarot and chosen_act[0] in ("PickPackCard", "UseConsumable") and len(chosen_act) >= 3 and isinstance(chosen_act[2], list):
                        tarot_target_count += 1
                    moves_to_exec = [chosen_act]
            else:
                raise RuntimeError(f"Unexpected game phase: {pre_phase!r}")

            # Execute move(s) on engine
            last_move = None
            for mv in moves_to_exec:
                if len(tape) >= max_steps:
                    end_reason = "truncated"
                    break
                if mv[0] in FREE_ACTION_KINDS:
                    if free_in_row >= max_free_moves:
                        end_reason = "truncated"
                        break
                    free_in_row += 1
                    free_actions += 1
                else:
                    free_in_row = 0
                attempted = mv
                g.step(mv)
                tape.append(mv)
                attempted = None
                last_move = mv
            if end_reason == "truncated" and len(tape) >= max_steps:
                break

            post_phase = g.phase.value
            post_ante = int(g.ante)

            if pre_phase == "selecting_hand" and post_phase == "round_eval":
                blinds_beaten += 1
                if transitions:
                    transitions[-1].reward += BLIND_REWARD
                    transitions[-1].blind_reward += BLIND_REWARD

            if last_move is not None:
                if last_move[0] == "PlayHand":
                    play_count += 1
                elif last_move[0] == "Discard":
                    discard_count += 1

            if pre_phase == "shop":
                shop_decisions += 1
            elif pre_phase == "pack_opening":
                pack_decisions += 1

            if pre_phase in ("shop", "pack_opening") and last_move is not None:
                shop_visit_steps += 1
                if obs_for_step is not None:
                    if last_move[0] == "BuyCard":
                        card, _ = bc_pilot.resolve_card(obs_for_step, last_move)
                        ck = bc_pilot.card_key(card)
                        if ck != "__none__":
                            bought_keys.add(ck)
                    elif last_move[0] == "SellCard":
                        card, _ = bc_pilot.resolve_card(obs_for_step, last_move)
                        ck = bc_pilot.card_key(card)
                        if ck != "__none__":
                            sold_keys.add(ck)
                if last_move[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
                    shop_visit_steps = 0
                    reordered_this_shop = False
                    bought_keys.clear()
                    sold_keys.clear()

            if post_phase == "game_over":
                end_reason = "lost"
                break
            if is_win_state(post_phase, post_ante, bool(g.won)):
                end_reason = "won"
                break
    except Exception as exc:
        end_reason = "error"
        error_msg = f"{type(exc).__name__}: {exc}"

    if end_reason == "won" and transitions:
        transitions[-1].reward += WIN_REWARD
        transitions[-1].win_reward += WIN_REWARD

    final_hash = g.state_hash()
    verified = verify_tape(seed_str, tape, final_hash, back=BACK, stake=STAKE) if (verify and end_reason != "error") else False

    record = {
        "format": TAPE_FORMAT,
        "id": rid,
        "engine_version": ENGINE_VERSION,
        "action_version": int(_ACTION_VERSION),
        "track": TRACK,
        "back": BACK,
        "stake": STAKE,
        "seed": seed_str,
        "max_steps": int(max_steps),
        "end_on_win": True,
        "max_free_moves": int(max_free_moves),
        "tape": tape,
        "attempted": attempted,
        "final_state_hash": final_hash,
        "verified": bool(verified),
        "end_reason": end_reason,
        "blinds": int(blinds_beaten),
        "ante": int(g.ante),
        "round": int(g.round),
        "steps": len(tape),
        "first_shop": bool(first_shop),
        "shop_decisions": int(shop_decisions),
        "pack_decisions": int(pack_decisions),
        "reorder_count": int(reorder_count),
        "tarot_target_count": int(tarot_target_count),
        "play_count": int(play_count),
        "discard_count": int(discard_count),
        "free_actions": int(free_actions),
        "final_phase": g.phase.value,
        "g_won": bool(g.won),
        "error": error_msg,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    return record, transitions
