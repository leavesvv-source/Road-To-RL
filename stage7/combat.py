"""Stage 7 A6+ unified combat candidate builder, features, and Amber Acorn public memory.

Strictly public `player_view` only (never reads seed, card ID, face-down identity, or future deck).
At Ante >= 6, expands selecting_hand actions to:
- Top-12 PlayHand (always includes FastTactics top recommendation + scaling/high-score subsets)
- Top-6 Discard (calibrated to FastTactics Play-vs-Discard boundary)
- Top-6 legal UseConsumable + explicit hand targets (capped per hand to prevent loops)
- Top-4 visible-gain Joker Reorders (at most 1 per hand, max_swaps=6, never when all jokers face-down)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

import bc_pilot
from stage2.tactics import (
    _enumerate_candidates,
    _f,
    can_discard_from_obs,
    estimate_play_score,
    extract_features as extract_tactics_features,
)
from stage4 import build as s4_build
from stage5.actions import (
    TAROT_TARGET_SPECS,
    generate_tarot_targets,
    perm_to_swaps,
    topk_joker_reorders,
)
from stage5.env import _score_subsets_fast

COMBAT_STATE_DIM = 40
COMBAT_CAND_DIM = 24
MAX_PRE_BOSS_JOKERS = 8

FINAL_BOSS_KEYS = (
    "bl_final_acorn",
    "bl_final_heart",
    "bl_final_bell",
    "bl_final_vessel",
    "bl_final_leaf",
)

SCALING_PLAY_JOKERS = (
    "j_green_joker",
    "j_square",
    "j_trousers",
    "j_blackboard",
    "j_card_sharp",
    "j_ride_the_bus",
    "j_supernova",
    "j_obelisk",
)

COMBAT_CONSUMABLE_PRIORITY: dict[str, float] = {
    "c_justice": 1.0,
    "c_chariot": 0.95,
    "c_death": 0.95,
    "c_strength": 0.80,
    "c_empress": 0.80,
    "c_heirophant": 0.75,
    "c_magician": 0.70,
    "c_hanged_man": 0.70,
    "c_fool": 0.75,
    "c_emperor": 0.65,
    "c_aura": 0.85,
    "c_cryptid": 0.90,
    "c_deja_vu": 0.85,
    "c_sun": 0.65,
    "c_moon": 0.65,
    "c_star": 0.65,
    "c_world": 0.65,
    "c_lovers": 0.65,
    "c_tower": 0.50,
    "c_devil": 0.45,
}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def capture_public_joker_keys(obs: dict[str, Any]) -> list[str]:
    """Capture currently visible (non-face-down) joker keys for public Amber Acorn memory."""
    out: list[str] = []
    for j in obs.get("jokers") or []:
        if isinstance(j, dict) and not j.get("face_down") and j.get("key"):
            out.append(str(j["key"]))
    return out[:MAX_PRE_BOSS_JOKERS]


def encode_pre_boss_joker_ids(pre_boss_jokers: list[str]) -> np.ndarray:
    """Encode cached public pre-Boss joker set into fixed int64 IDs [MAX_PRE_BOSS_JOKERS]."""
    arr = np.zeros(MAX_PRE_BOSS_JOKERS, dtype=np.int64)
    for i, k in enumerate(pre_boss_jokers[:MAX_PRE_BOSS_JOKERS]):
        arr[i] = 1 + bc_pilot.hbucket("key", k, bc_pilot.KEY_BUCKETS)
    return arr


@torch.no_grad()
def run_frozen_tactics_net(
    tactics_net: torch.nn.Module,
    obs: dict[str, Any],
    can_disc: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen TacticsNet -> (act_logits[2], cnt_logits[2,5], card_logits[N,2], ctx[128])."""
    card_f, glob_f, j_ids, b_id = extract_tactics_features(obs, can_disc)
    card_x = torch.from_numpy(card_f).unsqueeze(0)
    card_mask = torch.ones((1, card_f.shape[0]), dtype=torch.bool)
    glob_x = torch.from_numpy(glob_f).unsqueeze(0)
    joker_ids = torch.from_numpy(j_ids.astype(np.int64)).unsqueeze(0)
    boss_id = torch.tensor([b_id], dtype=torch.long)
    can_d = torch.tensor([can_disc], dtype=torch.bool)

    tn = tactics_net
    j_mask = (joker_ids != 0).unsqueeze(-1).to(glob_x.dtype)
    j_pool = (tn.joker_emb(joker_ids) * j_mask).sum(dim=1) / j_mask.sum(dim=1).clamp(min=1.0)
    b_e = tn.boss_emb(boss_id)
    g_e = tn.global_enc(torch.cat([glob_x, j_pool, b_e], dim=-1))

    n = card_x.size(1)
    h = tn.card_in(torch.cat([card_x, g_e.unsqueeze(1).expand(-1, n, -1)], dim=-1)) * card_mask.unsqueeze(-1).to(card_x.dtype)
    for blk in tn.blocks:
        h = blk(h, card_mask)

    m_f = card_mask.unsqueeze(-1).to(h.dtype)
    h_mean = h.sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
    h_max = h.masked_fill(~card_mask.unsqueeze(-1), -1e4).max(dim=1).values
    h_max = torch.where(card_mask.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))

    ctx = tn.ctx_proj(torch.cat([g_e, h_mean, h_max], dim=-1))
    act_l = tn.act_head(ctx).clone()
    act_l[:, 1] = act_l[:, 1].masked_fill(~can_d, -1e9)
    cnt_l = tn.cnt_head(ctx).view(-1, 2, 5)
    card_l = tn.card_head(torch.cat([h, ctx.unsqueeze(1).expand(-1, n, -1)], dim=-1))
    return (
        act_l[0].numpy().astype(np.float32),
        cnt_l[0].numpy().astype(np.float32),
        card_l[0].numpy().astype(np.float32),
        ctx[0].numpy().astype(np.float32),
    )


def extract_combat_state_vec(
    obs: dict[str, Any],
    *,
    max_est: float,
    reordered_this_hand: bool,
    cons_used_this_hand: int,
    pre_boss_jokers: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compact 40-dim combat state summary + build summary (20-dim from s4_build) for residual head."""
    g = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    blind = obs.get("blind") or {}
    jokers = obs.get("jokers") or []
    hand = obs.get("hand") or []
    cons = obs.get("consumables") or []

    target = max(1.0, _f(blind.get("chips"), 300.0))
    cur_chips = max(0.0, _f(g.get("chips"), 0.0))
    needed = max(0.0, target - cur_chips)
    hands_left = int(_f(cr.get("hands_left"), 1.0))
    discards_left = int(_f(cr.get("discards_left"), 0.0))
    ante = int(_f(g.get("ante"), 1.0))
    boss_key = str(blind.get("key") or "")
    boss_disabled = bool(blind.get("disabled"))
    bod = str(g.get("blind_on_deck") or "")

    n_fd_jokers = sum(1 for j in jokers if isinstance(j, dict) and j.get("face_down"))
    n_debuff_j = sum(1 for j in jokers if isinstance(j, dict) and j.get("debuff"))
    n_forced_h = sum(1 for c in hand if isinstance(c, dict) and c.get("forced"))
    n_glass_h = sum(1 for c in hand if isinstance(c, dict) and c.get("key") == "m_glass")
    n_steel_h = sum(1 for c in hand if isinstance(c, dict) and c.get("key") == "m_steel")
    n_face_down_h = sum(1 for c in hand if isinstance(c, dict) and c.get("face_down"))

    j_keys = {str(j.get("key") or "") for j in jokers if isinstance(j, dict) and not j.get("face_down") and not j.get("debuff")}

    s = np.zeros(COMBAT_STATE_DIM, dtype=np.float32)
    s[0] = _clip(ante / 8.0, 0.0, 2.0)
    s[1] = 1.0 if bod == "Small" else 0.0
    s[2] = 1.0 if bod == "Big" else 0.0
    s[3] = 1.0 if bod == "Boss" else 0.0
    s[4] = _clip(cur_chips / target, 0.0, 2.0)
    s[5] = _clip(needed / target, 0.0, 1.0)
    s[6] = _clip(math.log1p(needed) / 15.0, 0.0, 1.5)
    s[7] = _clip(math.log1p(max(0.0, max_est)) / 15.0, 0.0, 1.5)
    s[8] = _clip(max_est / max(1.0, needed), 0.0, 2.0)
    s[9] = _clip((max_est * max(1, hands_left)) / max(1.0, needed), 0.0, 3.0)
    s[10] = _clip(hands_left / 5.0, 0.0, 2.0)
    s[11] = _clip(discards_left / 4.0, 0.0, 2.0)
    s[12] = 1.0 if hands_left <= 1 else 0.0
    s[13] = 1.0 if hands_left <= 2 else 0.0
    s[14] = _clip(len(hand) / 10.0, 0.0, 1.5)
    s[15] = _clip(len(jokers) / 5.0, 0.0, 2.0)
    s[16] = _clip(len(cons) / 2.0, 0.0, 2.0)
    s[17] = _clip(n_fd_jokers / max(1.0, len(jokers)), 0.0, 1.0)
    s[18] = _clip(n_debuff_j / max(1.0, len(jokers)), 0.0, 1.0)
    s[19] = 1.0 if n_forced_h > 0 else 0.0
    s[20] = _clip(n_glass_h / 5.0, 0.0, 1.5)
    s[21] = _clip(n_steel_h / 5.0, 0.0, 1.5)
    s[22] = _clip(n_face_down_h / max(1.0, len(hand)), 0.0, 1.0)
    s[23] = 1.0 if reordered_this_hand else 0.0
    s[24] = _clip(cons_used_this_hand / 3.0, 0.0, 1.0)
    s[25] = 1.0 if (not boss_disabled and boss_key != "") else 0.0
    for bi, bk in enumerate(FINAL_BOSS_KEYS):
        s[26 + bi] = 1.0 if (not boss_disabled and boss_key == bk) else 0.0
    for ji, jk in enumerate(SCALING_PLAY_JOKERS):
        s[31 + ji] = 1.0 if jk in j_keys else 0.0
    s[39] = 1.0 if (n_fd_jokers > 0 and len(pre_boss_jokers) > 0) else 0.0

    # Compact detached build summary from s4_build (global 11 + top hand stats 9 -> 20 dims)
    b_s, _ = s4_build.features(obs, [["NextRound"]])
    g_start = s4_build.HAND_BLOCK_DIM + s4_build.DECK_BLOCK_DIM + s4_build.MAX_SLOTS * s4_build.SLOT_DIM
    build_global = b_s[g_start : g_start + s4_build.GLOBAL_BLOCK_DIM]  # 11
    # Deck summary: top suit share, face fraction, glass/steel/enhanced/seal fractions
    deck_start = s4_build.HAND_BLOCK_DIM
    deck_tail = b_s[deck_start + 21 : deck_start + 30]  # 9
    build_20 = np.concatenate([build_global, deck_tail], axis=0).astype(np.float32)
    return s, build_20


def build_stage7_combat_candidates(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    hand_legal: list[list[Any]],
    tactics_net: torch.nn.Module,
    fast_tactics: Any,
    *,
    reordered_this_hand: bool,
    cons_used_this_hand: int,
    pre_boss_jokers: list[str],
    max_play: int = 12,
    max_disc: int = 6,
    max_cons: int = 6,
    max_reord: int = 4,
    max_cons_per_hand: int = 3,
) -> tuple[list[Any] | None, dict[str, Any] | None]:
    """Build unified A6+ combat candidates.

    Returns:
      (lethal_or_forced_move, None) if guaranteed lethal PlayHand exists (instant safeguard),
      OR (None, decision_pack) where decision_pack has:
        - actions: list of executable or virtual ReorderJokers moves
        - base_logits: float32 [K] (exact L_BC for shared actions; 0 placeholder for new actions)
        - cand_feats: float32 [K, COMBAT_CAND_DIM]
        - cand_kind: int64 [K] (0=Play, 1=Discard, 2=UseConsumable, 3=ReorderJokers)
        - state_vec: float32 [COMBAT_STATE_DIM]
        - build_vec: float32 [20]
        - tactics_ctx: float32 [128]
        - pre_boss_joker_ids: int64 [MAX_PRE_BOSS_JOKERS]
        - reorder_meta: dict[int, tuple[float, int]]
    """
    hand = obs.get("hand") or []
    n = len(hand)
    can_disc = can_discard_from_obs(obs, hand_legal)
    act_l, cnt_l, card_l, ctx_128 = run_frozen_tactics_net(tactics_net, obs, can_disc)

    forced_idxs = [i for i, c in enumerate(hand) if c.get("forced")]
    blind = obs.get("blind") or {}
    boss_key = str(blind.get("key") or "")
    boss_disabled = bool(blind.get("disabled"))
    exact_five = (not boss_disabled) and (boss_key == "bl_psychic") and (n >= 5)

    play_card_l = card_l[:, 0]
    cands = _enumerate_candidates(n, forced_idxs, exact_five, play_card_l)
    if not cands:
        fb = sorted(set(forced_idxs[:5])) or [0]
        return ["PlayHand", fb], None

    scores = _score_subsets_fast(obs, cands, fast_tactics)
    game = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    needed = max(1.0, _f(blind.get("chips"), 300.0)) - max(0.0, _f(game.get("chips"), 0.0))
    hands_left = int(_f(cr.get("hands_left"), 1.0))

    # Factored log-probs from frozen TacticsNet
    act_max = float(np.max(act_l))
    act_lp = act_l - act_max - math.log(float(np.sum(np.exp(act_l - act_max))))

    pc_l = cnt_l[0]
    pc_max = float(np.max(pc_l))
    pc_lp = pc_l - pc_max - math.log(float(np.sum(np.exp(pc_l - pc_max))))
    lp1 = -np.logaddexp(0.0, -play_card_l)
    lp0 = -np.logaddexp(0.0, play_card_l)
    s_lp0 = float(np.sum(lp0))
    diff_lp = lp1 - lp0

    best_win: tuple[float, float, tuple[int, ...]] | None = None
    scored_play: list[tuple[float, float, float, tuple[int, ...]]] = []
    max_est = 0.0
    for sub, (est, cons, banned) in zip(cands, scores):
        if banned:
            continue
        if est > max_est:
            max_est = est
        nn_lp = float(act_lp[0]) + float(pc_lp[len(sub) - 1]) + s_lp0 + float(sum(diff_lp[i] for i in sub))
        if cons >= needed:
            key = (nn_lp, cons)
            if best_win is None or key > (best_win[0], best_win[1]):
                best_win = (key[0], key[1], sub)
        scored_play.append((est, cons, nn_lp, sub))

    if best_win is not None:
        return ["PlayHand", list(best_win[2])], None

    if not scored_play:
        if can_disc:
            forced_set = set(forced_idxs[:5])
            k_min, k_max = max(1, len(forced_set)), min(5, n)
            rem = sorted([i for i in range(n) if i not in forced_set], key=lambda i: float(card_l[i, 1]), reverse=True)
            best_k = max(range(k_min, k_max + 1), key=lambda k: float(cnt_l[1, k - 1]))
            return ["Discard", sorted(list(forced_set) + rem[: max(0, best_k - len(forced_set))])], None
        return ["PlayHand", list(cands[0])], None

    log_max = math.log1p(max(1.0, max_est))
    score_w = 3.2 if hands_left <= 1 else 2.2

    play_ranked = sorted(
        [(nn_lp + score_w * (math.log1p(max(0.0, est)) / max(1e-6, log_max)), est, cons, nn_lp, sub) for est, cons, nn_lp, sub in scored_play],
        key=lambda x: x[0],
        reverse=True,
    )
    best_play_logit = play_ranked[0][0]

    actions: list[list[Any]] = []
    base_logits: list[float] = []
    cand_kinds: list[int] = []
    cand_feats: list[np.ndarray] = []
    reorder_meta: dict[int, tuple[float, int]] = {}
    seen_acts: set[tuple[Any, ...]] = set()

    j_keys = {str(j.get("key") or "") for j in (obs.get("jokers") or []) if isinstance(j, dict) and not j.get("face_down") and not j.get("debuff")}

    def _hand_subset_feat(kind_id: int, sub: list[int], est: float, cons: float, nn_lp: float, is_top_bc: bool) -> np.ndarray:
        f = np.zeros(COMBAT_CAND_DIM, dtype=np.float32)
        f[kind_id] = 1.0  # 0=Play, 1=Discard
        f[4] = _clip(len(sub) / 5.0, 0.0, 1.0)
        f[5] = _clip(math.log1p(max(0.0, est)) / 15.0, 0.0, 1.5)
        f[6] = _clip(est / max(1.0, max_est), 0.0, 1.0)
        f[7] = _clip(est / max(1.0, needed), 0.0, 2.0)
        f[8] = _clip(cons / max(1.0, needed), 0.0, 2.0)
        f[9] = _clip(nn_lp / 10.0, -3.0, 1.0)
        f[10] = 1.0 if is_top_bc else 0.0
        sub_set = set(sub)
        rem_cards = [hand[i] for i in range(n) if i not in sub_set]
        play_cards = [hand[i] for i in sub]
        # Remaining hand qualities (Steel, Blackboard all-spades/clubs, Gold, Blue seal)
        f[11] = _clip(sum(1 for c in rem_cards if c.get("key") == "m_steel") / 4.0, 0.0, 1.5)
        f[12] = _clip(sum(1 for c in play_cards if c.get("key") == "m_glass") / 4.0, 0.0, 1.5)
        f[13] = _clip(sum(1 for c in play_cards if c.get("seal") == "Red") / 3.0, 0.0, 1.5)
        all_black_rem = bool(rem_cards) and all((not c.get("face_down")) and c.get("suit") in ("Spades", "Clubs") for c in rem_cards)
        f[14] = 1.0 if all_black_rem else 0.0
        f[15] = 1.0 if (len(sub) == 4 and "j_square" in j_keys) else 0.0
        f[16] = _clip(sum(1 for c in play_cards if c.get("rank") in ("Jack", "Queen", "King")) / 5.0, 0.0, 1.0)
        f[17] = _clip(sum(1 for c in rem_cards if c.get("rank") == "King") / 4.0, 0.0, 1.5)
        f[18] = _clip(sum(1 for c in play_cards if c.get("debuff")) / 5.0, 0.0, 1.0)
        f[19] = _clip(sum(1 for c in play_cards if c.get("face_down")) / 5.0, 0.0, 1.0)
        return f

    # 1. PlayHand candidates (Top-12: top-6 coherent, top-4 raw est, top-2 scaling/4-card diversity)
    play_added = 0
    for idx_r, (coh, est, cons, nn_lp, sub) in enumerate(play_ranked):
        if play_added >= 6:
            break
        key = ("PlayHand", sub)
        if key not in seen_acts:
            seen_acts.add(key)
            actions.append(["PlayHand", list(sub)])
            base_logits.append(float(coh))
            cand_kinds.append(0)
            cand_feats.append(_hand_subset_feat(0, list(sub), est, cons, nn_lp, idx_r == 0))
            play_added += 1

    for est, cons, nn_lp, sub in sorted(scored_play, key=lambda x: x[0], reverse=True):
        if play_added >= max_play - 2:
            break
        key = ("PlayHand", sub)
        if key not in seen_acts:
            seen_acts.add(key)
            coh = nn_lp + score_w * (math.log1p(max(0.0, est)) / max(1e-6, log_max))
            actions.append(["PlayHand", list(sub)])
            base_logits.append(float(coh))
            cand_kinds.append(0)
            cand_feats.append(_hand_subset_feat(0, list(sub), est, cons, nn_lp, False))
            play_added += 1

    # Add remaining slots up to max_play (prioritizing 4-card for Square Joker or next best coherent)
    for coh, est, cons, nn_lp, sub in play_ranked:
        if play_added >= max_play:
            break
        key = ("PlayHand", sub)
        if key not in seen_acts:
            seen_acts.add(key)
            actions.append(["PlayHand", list(sub)])
            base_logits.append(float(coh))
            cand_kinds.append(0)
            cand_feats.append(_hand_subset_feat(0, list(sub), est, cons, nn_lp, False))
            play_added += 1

    # 2. Discard candidates (Top-6) calibrated to FastTactics Play-vs-Discard boundary
    if can_disc:
        forced_set = set(forced_idxs[:5])
        k_min, k_max = max(1, len(forced_set)), min(5, n)
        dc_l = cnt_l[1]
        dc_max = float(np.max(dc_l))
        dc_lp = dc_l - dc_max - math.log(float(np.sum(np.exp(dc_l - dc_max))))
        disc_card_l = card_l[:, 1]
        dlp1 = -np.logaddexp(0.0, -disc_card_l)
        dlp0 = -np.logaddexp(0.0, disc_card_l)
        sd_lp0 = float(np.sum(dlp0))
        ddiff = dlp1 - dlp0

        rem = sorted([i for i in range(n) if i not in forced_set], key=lambda i: float(disc_card_l[i]), reverse=True)
        ks_sorted = sorted(range(k_min, k_max + 1), key=lambda k: float(cnt_l[1, k - 1]), reverse=True)

        # Calibrate top discard so (disc_logit - best_play_logit) == (act_lp[1] - act_lp[0]) + lethal_fish_boost
        lethal_fish_boost = 1.26 if (hands_left == 1 and max_est < needed * 0.70) else 0.0
        top_disc_ll = None
        disc_added = 0
        for k in ks_sorted:
            if disc_added >= max_disc:
                break
            chosen = sorted(list(forced_set) + rem[: max(0, k - len(forced_set))])
            key = ("Discard", tuple(chosen))
            if key in seen_acts:
                continue
            dll = float(dc_lp[len(chosen) - 1]) + sd_lp0 + float(sum(ddiff[i] for i in chosen))
            if top_disc_ll is None:
                top_disc_ll = dll
            d_logit = best_play_logit + (float(act_lp[1]) - float(act_lp[0])) + (dll - top_disc_ll) + lethal_fish_boost
            seen_acts.add(key)
            actions.append(["Discard", chosen])
            base_logits.append(float(d_logit))
            cand_kinds.append(1)
            cand_feats.append(_hand_subset_feat(1, chosen, 0.0, 0.0, float(act_lp[1]) + dll, disc_added == 0))
            disc_added += 1

        # Add one extra suit-preserving discard (dump off-suit cards) if slots remain
        if disc_added < max_disc and n >= 5:
            suit_cnt: dict[str, int] = {}
            for c in hand:
                su = c.get("suit")
                if su and not c.get("face_down"):
                    suit_cnt[su] = suit_cnt.get(su, 0) + 1
            if suit_cnt:
                top_s = max(suit_cnt, key=suit_cnt.get)
                off = [i for i in range(n) if i not in forced_set and hand[i].get("suit") != top_s]
                chosen = sorted(list(forced_set) + off[: max(0, 5 - len(forced_set))])
                if 1 <= len(chosen) <= 5 and ("Discard", tuple(chosen)) not in seen_acts:
                    dll = float(dc_lp[len(chosen) - 1]) + sd_lp0 + float(sum(ddiff[i] for i in chosen))
                    d_logit = best_play_logit + (float(act_lp[1]) - float(act_lp[0])) + (dll - (top_disc_ll or dll)) + lethal_fish_boost
                    seen_acts.add(("Discard", tuple(chosen)))
                    actions.append(["Discard", chosen])
                    base_logits.append(float(d_logit))
                    cand_kinds.append(1)
                    cand_feats.append(_hand_subset_feat(1, chosen, 0.0, 0.0, float(act_lp[1]) + dll, False))

    # 3. Legal UseConsumable candidates (Top-6) when under per-hand cap
    if cons_used_this_hand < max_cons_per_hand:
        raw_cons = [a for a in raw_legal if a and a[0] == "UseConsumable"]
        cons_cands: list[tuple[float, list[Any], np.ndarray]] = []
        cons_seen: set[tuple[Any, ...]] = set()
        cons_list = obs.get("consumables") or []
        for act in raw_cons:
            c_idx = int(act[1]) if len(act) > 1 and isinstance(act[1], int) else -1
            card = cons_list[c_idx] if 0 <= c_idx < len(cons_list) else None
            ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
            prio = COMBAT_CONSUMABLE_PRIORITY.get(ck, 0.35)
            is_planet = ck.startswith("c_") and (card or {}).get("set") == "Planet"
            if is_planet:
                prio = 0.60

            if len(act) >= 3 and isinstance(act[2], list) and act[2]:
                tsets = generate_tarot_targets(obs, ck, list(act[2]), max_combos=3)
            else:
                tsets = [None]

            for ti, ts in enumerate(tsets):
                cand_act = ["UseConsumable", act[1], ts] if len(act) >= 3 else list(act)
                ckey = ("UseConsumable", act[1], tuple(ts) if isinstance(ts, list) else None)
                if ckey in cons_seen:
                    continue
                cons_seen.add(ckey)
                f = np.zeros(COMBAT_CAND_DIM, dtype=np.float32)
                f[2] = 1.0  # UseConsumable
                f[20] = prio
                f[21] = 1.0 if ck in ("c_justice", "c_chariot", "c_death", "c_aura", "c_cryptid") else 0.0
                f[22] = 1.0 if is_planet else 0.0
                f[23] = _clip((len(ts) / 3.0) if isinstance(ts, list) else 0.0, 0.0, 1.0)
                cons_cands.append((prio - 0.05 * ti, cand_act, f))

        cons_cands.sort(key=lambda x: x[0], reverse=True)
        for prio, cand_act, f in cons_cands[:max_cons]:
            actions.append(cand_act)
            base_logits.append(float(prio))  # relative bonus within gated new-action family
            cand_kinds.append(2)
            cand_feats.append(f)

    # 4. Dynamic Joker Reorder candidates (Top-4, max 1 per hand, skip if all jokers face-down)
    jokers = obs.get("jokers") or []
    any_visible_j = any(isinstance(j, dict) and not j.get("face_down") for j in jokers)
    if (not reordered_this_hand) and any_visible_j and len(jokers) >= 2:
        for perm, gain, n_swaps in topk_joker_reorders(obs, k=max_reord, max_swaps=6):
            idx = len(actions)
            actions.append(["ReorderJokers", list(perm)])
            base_logits.append(float(_clip(gain, 0.0, 2.0)))
            cand_kinds.append(3)
            f = np.zeros(COMBAT_CAND_DIM, dtype=np.float32)
            f[3] = 1.0  # ReorderJokers
            f[20] = _clip(gain / 2.0, 0.0, 2.0)
            f[21] = _clip(n_swaps / 6.0, 0.0, 1.0)
            cand_feats.append(f)
            reorder_meta[idx] = (gain, n_swaps)

    state_vec, build_vec = extract_combat_state_vec(
        obs,
        max_est=max_est,
        reordered_this_hand=reordered_this_hand,
        cons_used_this_hand=cons_used_this_hand,
        pre_boss_jokers=pre_boss_jokers,
    )
    return None, {
        "actions": actions,
        "base_logits": np.asarray(base_logits, dtype=np.float32),
        "cand_feats": np.stack(cand_feats, axis=0).astype(np.float32),
        "cand_kinds": np.asarray(cand_kinds, dtype=np.int64),
        "state_vec": state_vec,
        "build_vec": build_vec,
        "tactics_ctx": ctx_128,
        "pre_boss_joker_ids": encode_pre_boss_joker_ids(pre_boss_jokers),
        "reorder_meta": reorder_meta,
    }
