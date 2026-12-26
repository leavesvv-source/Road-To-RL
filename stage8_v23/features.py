"""Stage 8 V2.3 Entity Features, Direct All-Subset Combat Builder, and Shop/BlindSelect Builders.

Key V2.3 changes over V2.2:
- ZERO independent free-action PPO timesteps (no ChooseCards, Extend, ArrangeHand, standalone ReorderJokers/SwapHand/SortHand).
- Dynamic ALL-subset PlayHand + Discard generation (e.g., 218+218 for 8 cards) with fast precomputed card arrays
  and exact `c_card_mask` for Transformer card-embedding pooling.
- Conditional joker arrangement plans `p_plans[i]` attached to every commit action (`score(a) = max_p score(a, p)`).
- Lethal Safety Layer:
    * Auto-play certified lethal `(a, p)` whenever NO public farming reason exists.
    * Last-chance joint `(a, p)` protection when `hands_left == 1 and not can_disc`.
- `max_ante_cleared` included in GLOBAL state token [47] so Critic stays strictly Markov under Hieroglyph.
- Unique legal action (single `a` and single `p`) auto-executes without consuming rollout horizon.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

import bc_pilot
from stage2.control import DEFAULT_MAX_FREE_MOVES, FREE_ACTION_KINDS
from stage2.tactics import (
    HAND_TYPES,
    RANK_TO_IDX,
    SUIT_TO_IDX,
    _f,
    can_discard_from_obs,
    estimate_play_score,
)
from stage5.actions import _card_value_score, _joker_order_score, expand_stage5_shop_actions
from stage5.env import _score_subsets_fast
from stage7.combat import COMBAT_CONSUMABLE_PRIORITY
from stage8.features import (
    ECON_JOKERS,
    PLANET_TO_HAND,
    SCALING_JOKERS,
    XMULT_JOKERS,
    _clip,
    _death_features,
    _hand_budget,
    _interest_info,
    _safe_tarot_targets,
    encode_state_tokens,
)
from stage8.hand_order import HandOrder, SwapPlan, _shadow, forced_indices, public_obs
from stage8.mechanics import (
    CAND_NUM_DIM,
    STATE_NUM_DIM,
    active,
    classify,
    describe,
    growth_subsets,
    hand_id,
    outcome,
)
from stage8.vocab import ACTION_KIND_TO_ID, PAD_ID, TOKEN_TYPE_TO_ID, obj_id
from stage8_v23.arrange import JokerPlan, build_joker_plans, has_public_farm_reason
from stage8_v23.model import MAX_HAND_SLOTS


def encode_state_tokens_v23(
    obs: dict[str, Any],
    pre_boss_jokers: list[str],
    *,
    phase_code: int,
    max_ante_cleared: int,
    max_est_score: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode public obs + Markov `max_ante_cleared` + `hand_tok_idx`."""
    s_type, s_obj, s_slot, s_num = encode_state_tokens(
        obs, pre_boss_jokers, phase_code=phase_code, max_est_score=max_est_score
    )
    # Slot 47 of GLOBAL token carries normalized max_ante_cleared (Markov under Hieroglyph!)
    s_num[0, 47] = float(max(0, min(8, int(max_ante_cleared)))) / 8.0
    pc_id = TOKEN_TYPE_TO_ID["PLAYING_CARD"]
    hand_tok_idx = np.nonzero(s_type == pc_id)[0].astype(np.int64)
    return s_type, s_obj, s_slot, s_num, hand_tok_idx


def _enumerate_combat_subsets(n: int, forced_idxs: list[int], max_cap: int = 256) -> list[tuple[int, ...]]:
    """All legal subsets of size 1..5 respecting forced cards. Exact for n<=10 (218 for n=8)."""
    forced_set = set(forced_idxs[:5])
    if len(forced_set) >= 5:
        return [tuple(sorted(forced_set))]
    free = [i for i in range(n) if i not in forced_set]
    min_k = max(1, len(forced_set))
    max_k = min(5, len(forced_set) + len(free))

    if n <= 10:
        out: list[tuple[int, ...]] = []
        for k in range(min_k, max_k + 1):
            rem_k = k - len(forced_set)
            for comb in itertools.combinations(free, rem_k):
                out.append(tuple(sorted(forced_set.union(comb))))
        return out

    # Oversized hand (>10): span overlapping windows, bounded to max_cap
    windows = []
    width = max(1, 9 - len(forced_set))
    for start in range(0, len(free), max(1, width - 4)):
        windows.append(free[start : start + width])
    windows.append(free[-width:])
    seen: set[tuple[int, ...]] = set()
    out = []
    for k in range(min_k, max_k + 1):
        rem_k = k - len(forced_set)
        for w in windows:
            for comb in itertools.combinations(w, rem_k):
                t = tuple(sorted(forced_set.union(comb)))
                if t not in seen:
                    seen.add(t)
                    out.append(t)
                    if len(out) >= max_cap:
                        return out
    return out


def _apply_joker_perm_obs(obs: dict[str, Any], perm: tuple[int, ...]) -> dict[str, Any]:
    js = obs.get("jokers") or []
    if not js or perm == tuple(range(len(js))):
        return obs
    return {**obs, "jokers": [js[p] for p in perm]}


def _card_mask_row(indices: list[int] | tuple[int, ...], n_hand: int) -> np.ndarray:
    m = np.zeros(min(MAX_HAND_SLOTS, max(1, n_hand)), dtype=np.float32)
    for idx in indices:
        if 0 <= idx < m.shape[0]:
            m[idx] = 1.0
    return m


def _pack_p_feats(plans: list[JokerPlan]) -> np.ndarray:
    return np.stack([p.feat for p in plans], axis=0).astype(np.float32)


def build_combat_decision_v23(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    fast_scorer: Any,
    *,
    pre_boss_jokers: list[str],
    max_ante_cleared: int,
    free_in_row: int = 0,
    allow_lethal_bypass: bool = True,
    force_include_action: list[Any] | None = None,
) -> tuple[tuple[list[Any], JokerPlan, SwapPlan | None] | None, dict[str, Any] | None]:
    """Build Direct All-Subset combat decision + conditional joker plans + Lethal Safety Layer.

    Returns:
      - (forced_action, forced_p_plan, forced_hand_plan), None   if auto-executed (lethal safety / unique action)
      - None, decision_pack                                       if neural decision required
    """
    obs = public_obs(obs)
    hand = obs.get("hand") or []
    n = len(hand)
    remaining = max(0, DEFAULT_MAX_FREE_MOVES - free_in_row)
    budget = _hand_budget(raw_legal, n, remaining)
    can_disc = can_discard_from_obs(obs, raw_legal)
    forced_idxs = list(forced_indices(hand))
    bl = obs.get("blind") or {}
    g = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    boss_key = str(bl.get("key") or "")
    boss_disabled = bool(bl.get("disabled"))
    target = max(1.0, float(_f(bl.get("chips"), 300.0)))
    cur_chips = max(0.0, float(_f(g.get("chips"), 0.0)))
    needed = max(1.0, target - cur_chips)
    hands_left = int(_f(cr.get("hands_left"), 1.0))
    j_keys = active(obs)
    cons_room = len(obs.get("consumables") or ()) < int(_f(g.get("consumable_slots"), 2.0))

    subsets = _enumerate_combat_subsets(n, forced_idxs)
    if not subsets:
        fb = sorted(set(forced_idxs[:5])) or [0]
        p_id = build_joker_plans(obs, raw_legal, ["PlayHand", fb], 0)[0]
        return (["PlayHand", fb], p_id, None), None

    # Ensure expert subset is present during pretraining extraction on oversized (>10) hands
    if force_include_action and force_include_action[0] in ("PlayHand", "Discard"):
        fsub = tuple(sorted(int(i) for i in force_include_action[1]))
        if fsub not in subsets:
            subsets.append(fsub)

    # Conditional joker plans shared per action kind
    play_jplans = build_joker_plans(obs, raw_legal, ["PlayHand", list(subsets[0])], remaining)
    disc_jplans = build_joker_plans(obs, raw_legal, ["Discard", list(subsets[0])], remaining) if can_disc else []
    id_jplan = play_jplans[0]

    # Check if a non-identity joker plan increases scoring power (for score(a) = max_p score(a, p))
    best_jp_idx = max(range(len(play_jplans)), key=lambda idx: (play_jplans[idx].score_ratio, -len(play_jplans[idx].swaps)))
    has_better_jp = best_jp_idx != 0 and play_jplans[best_jp_idx].score_ratio > 1.001
    alt_obs = _apply_joker_perm_obs(obs, play_jplans[best_jp_idx].perm) if has_better_jp else None

    # Include any growth subsets before scoring so every candidate is in subsets & score maps
    growth_p, _ = growth_subsets(obs, subsets, j_keys, can_disc)
    sub_set = set(subsets)
    for gs in growth_p:
        if gs not in sub_set:
            sub_set.add(gs)
            subsets.append(gs)

    # Fast score all PlayHand subsets under current joker order (and best joker order if strictly better)
    scores_cur = _score_subsets_fast(obs, subsets, fast_scorer)
    scores_alt = _score_subsets_fast(alt_obs, subsets, fast_scorer) if alt_obs is not None else None
    scores_cur_map = {sub: scores_cur[idx] for idx, sub in enumerate(subsets)}
    scores_alt_map = ({sub: scores_alt[idx] for idx, sub in enumerate(subsets)} if scores_alt is not None else None)

    # Best (est, cons) across p for each subset
    est_by_sub: dict[tuple[int, ...], float] = {}
    cons_by_sub: dict[tuple[int, ...], float] = {}
    best_p_for_sub: dict[tuple[int, ...], int] = {}
    lethal_p_for_sub: dict[tuple[int, ...], set[int]] = {}

    for idx, sub in enumerate(subsets):
        e0, c0, b0 = scores_cur[idx]
        if b0:
            e0, c0 = 0.0, 0.0
        best_e, best_c, best_pi = float(e0), float(c0), 0
        if scores_alt is not None:
            e1, c1, b1 = scores_alt[idx]
            if not b1 and (e1 > best_e + 1e-6 or (c1 >= needed and best_c < needed)):
                best_e = max(best_e, float(e1))
                if c1 > best_c:
                    best_c = float(c1)
                    best_pi = best_jp_idx
                elif e1 > e0 + 1e-6:
                    best_pi = best_jp_idx
        est_by_sub[sub] = best_e
        cons_by_sub[sub] = best_c
        best_p_for_sub[sub] = best_pi

    # HandOrder exact optimization on top-24 + growth + conservative leader + expert
    ranked_subs = sorted(subsets, key=lambda s: (est_by_sub[s], cons_by_sub[s]), reverse=True)
    opt_pool: list[tuple[int, ...]] = list(dict.fromkeys(
        ranked_subs[:24]
        + growth_p
        + [max(subsets, key=lambda s: cons_by_sub[s])]
        + ([tuple(sorted(int(i) for i in force_include_action[1]))] if (force_include_action and force_include_action[0] == "PlayHand") else [])
    ))

    can_certify = not (
        (boss_key == "bl_hook" and not boss_disabled)
        or any(c.get("face_down") for c in hand)
        or any(j.get("face_down") for j in (obs.get("jokers") or ()))
    )

    hand_plans: dict[tuple[int, ...], SwapPlan] = {}
    hand_plans_by_p: dict[tuple[tuple[int, ...], int], SwapPlan] = {}
    planner_cur = HandOrder.create(obs, budget)
    planner_alt = (
        HandOrder.create(alt_obs, max(0, budget - len(play_jplans[best_jp_idx].swaps)))
        if (alt_obs is not None and budget >= len(play_jplans[best_jp_idx].swaps))
        else None
    )

    # Track per-(sub, p_idx) conservative scores for exact joint (a, p) lethal certification
    for sub in opt_pool:
        lset: set[int] = set()
        # Evaluate p=0 (keep)
        if planner_cur is not None:
            o0 = planner_cur.optimize(sub)
            if o0 is not None:
                e0, c0 = float(o0.estimate), float(o0.conservative)
                if o0.plan.left:
                    hand_plans_by_p[(sub, 0)] = o0.plan
            else:
                e0, c0 = est_by_sub[sub], 0.0
        else:
            sc0 = scores_cur_map[sub]
            e0, c0 = (0.0, 0.0) if sc0[2] else (float(sc0[0]), float(sc0[1]))
        if can_certify and c0 >= needed:
            lset.add(0)

        best_e, best_c, best_pi = e0, c0, 0
        best_hp = hand_plans_by_p.get((sub, 0))

        # Evaluate alt best-score joker order if available
        if has_better_jp:
            jp_swaps = len(play_jplans[best_jp_idx].swaps)
            if planner_alt is not None:
                o1 = planner_alt.optimize(sub)
                if o1 is not None:
                    e1, c1 = float(o1.estimate), float(o1.conservative)
                    if o1.plan.left:
                        hand_plans_by_p[(sub, best_jp_idx)] = o1.plan
                else:
                    e1, c1 = 0.0, 0.0
            elif scores_alt_map is not None:
                sc1 = scores_alt_map[sub]
                e1, c1 = (0.0, 0.0) if sc1[2] else (float(sc1[0]), float(sc1[1]))
            else:
                e1, c1 = 0.0, 0.0
            if can_certify and c1 >= needed and jp_swaps + (len(hand_plans_by_p[(sub, best_jp_idx)].left) if (sub, best_jp_idx) in hand_plans_by_p else 0) <= remaining:
                lset.add(best_jp_idx)
            if e1 > best_e + 1e-6 or (c1 >= needed and best_c < needed):
                best_e = max(best_e, e1)
                if c1 > best_c:
                    best_c = c1
                    best_pi = best_jp_idx
                    best_hp = hand_plans_by_p.get((sub, best_jp_idx))
                elif e1 > e0 + 1e-6:
                    best_pi = best_jp_idx
                    best_hp = hand_plans_by_p.get((sub, best_jp_idx))

        # If p=0 is already certified lethal and other plans have score_ratio >= 1.0, check if any other plan is certified lethal on last chance
        if not can_certify:
            best_c = 0.0
        est_by_sub[sub] = best_e
        cons_by_sub[sub] = best_c
        best_p_for_sub[sub] = best_pi
        if best_hp is not None:
            hand_plans[sub] = best_hp
        if lset:
            lethal_p_for_sub[sub] = lset

    # For non-opt_pool subsets (only when planner_cur is None, i.e., no sensitive cards/jokers)
    if planner_cur is None and can_certify:
        for idx, sub in enumerate(subsets):
            if sub in lethal_p_for_sub:
                continue
            lset = set()
            _, c0, b0 = scores_cur[idx]
            if not b0 and c0 >= needed:
                lset.add(0)
            if scores_alt is not None:
                _, c1, b1 = scores_alt[idx]
                if not b1 and c1 >= needed and len(play_jplans[best_jp_idx].swaps) <= remaining:
                    lset.add(best_jp_idx)
            if lset:
                lethal_p_for_sub[sub] = lset

    # --- Lethal Safety Layer ---
    has_certified_lethal = len(lethal_p_for_sub) > 0
    best_lethal_choice: tuple[tuple[int, ...], int, SwapPlan | None] | None = None
    if has_certified_lethal:
        def _lethal_rank(item: tuple[tuple[int, ...], int]) -> tuple[int, int, float]:
            sub, pi = item
            sset = set(sub)
            held_res = sum(
                1 for i, c in enumerate(hand)
                if i not in sset and not c.get("face_down") and not c.get("debuff")
                and (c.get("key") == "m_gold" or (c.get("seal") == "Blue" and cons_room))
            )
            hp = hand_plans_by_p.get((sub, pi))
            tot_sw = len(play_jplans[pi].swaps) + (len(hp.left) if hp is not None else 0)
            return (held_res, -tot_sw, cons_by_sub[sub])

        all_lethal_pairs = [(sub, pi) for sub, lset in lethal_p_for_sub.items() for pi in lset]
        best_sub, best_pi = max(all_lethal_pairs, key=_lethal_rank)
        best_lethal_choice = (best_sub, best_pi, hand_plans_by_p.get((best_sub, best_pi)))

        # Rule 1: Auto-play certified lethal whenever NO public growth/resource farm reason exists!
        if allow_lethal_bypass and force_include_action is None and not has_public_farm_reason(obs, can_disc, best_sub):
            return (["PlayHand", list(best_sub)], play_jplans[best_pi], best_lethal_choice[2]), None

    last_chance_lethal = allow_lethal_bypass and has_certified_lethal and hands_left == 1 and not can_disc and force_include_action is None
    max_est = max(est_by_sub.values(), default=1.0)
    max_est_pos = max(1.0, max_est)

    # Precompute per-card public attributes once for ultra-fast vectorized subset feature building
    card_vals = np.array([_card_value_score(c, obs) for c in hand], dtype=np.float32)
    is_steel = np.array([1.0 if (not c.get("face_down") and c.get("key") == "m_steel") else 0.0 for c in hand], dtype=np.float32)
    is_glass = np.array([1.0 if (not c.get("face_down") and c.get("key") == "m_glass") else 0.0 for c in hand], dtype=np.float32)
    is_red = np.array([1.0 if (not c.get("face_down") and c.get("seal") == "Red") else 0.0 for c in hand], dtype=np.float32)
    is_blue = np.array([1.0 if (not c.get("face_down") and c.get("seal") == "Blue") else 0.0 for c in hand], dtype=np.float32)
    is_gold = np.array([1.0 if (not c.get("face_down") and c.get("key") == "m_gold") else 0.0 for c in hand], dtype=np.float32)
    is_purple = np.array([1.0 if (not c.get("face_down") and c.get("seal") == "Purple") else 0.0 for c in hand], dtype=np.float32)
    is_face = np.array([1.0 if (not c.get("face_down") and c.get("rank") in ("Jack", "Queen", "King")) else 0.0 for c in hand], dtype=np.float32)
    is_king = np.array([1.0 if (not c.get("face_down") and c.get("rank") == "King") else 0.0 for c in hand], dtype=np.float32)
    is_debuff = np.array([1.0 if c.get("debuff") else 0.0 for c in hand], dtype=np.float32)
    is_fd = np.array([1.0 if c.get("face_down") else 0.0 for c in hand], dtype=np.float32)
    is_black = np.array([1.0 if (not c.get("face_down") and c.get("suit") in ("Spades", "Clubs")) else 0.0 for c in hand], dtype=np.float32)
    tot_steel, tot_blue, tot_gold, tot_king, tot_black = (
        float(is_steel.sum()), float(is_blue.sum()), float(is_gold.sum()), float(is_king.sum()), float(is_black.sum())
    )
    tot_cval = float(card_vals.sum())
    has_square = "j_square" in j_keys

    # Precompute rank indices for est_by_sub
    rank_of_sub = {s: ri for ri, s in enumerate(ranked_subs)}
    eval_game = planner_cur.game if planner_cur is not None else None

    actions: list[list[Any]] = []
    c_kinds: list[int] = []
    c_objs: list[int] = []
    c_nums: list[np.ndarray] = []
    c_masks: list[np.ndarray] = []
    p_plans_list: list[list[JokerPlan]] = []
    move_plans: dict[int, SwapPlan] = {}
    move_plans_by_p: dict[tuple[int, int], SwapPlan] = {}

    play_kind_id = ACTION_KIND_TO_ID["PlayHand"]
    disc_kind_id = ACTION_KIND_TO_ID["Discard"]

    # 1. ALL legal PlayHand subsets
    for sub in subsets:
        is_leth = sub in lethal_p_for_sub
        if last_chance_lethal and not is_leth:
            continue
        est = est_by_sub[sub]
        cons = cons_by_sub[sub]
        idx_arr = list(sub)
        k_len = len(sub)
        rem_len = max(0, n - k_len)

        f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
        f[0] = 1.0  # PlayHand
        f[1] = _clip(k_len / 5.0, 0.0, 1.0)
        f[2] = _clip(math.log1p(max(0.0, est)) / 15.0, 0.0, 1.5)
        f[3] = _clip(est / max_est_pos, 0.0, 1.0)
        f[4] = _clip(est / needed, 0.0, 2.0)
        f[5] = _clip(cons / needed, 0.0, 2.0)
        f[6] = 1.0 if is_leth else 0.0
        f[7] = _clip((est * max(1, hands_left)) / needed, 0.0, 3.0)
        f[8] = 1.0 if rank_of_sub[sub] == 0 else 0.0
        f[9] = _clip((tot_steel - float(is_steel[idx_arr].sum())) / 4.0, 0.0, 1.5)
        f[10] = _clip(float(is_glass[idx_arr].sum()) / 4.0, 0.0, 1.5)
        f[11] = _clip(float(is_red[idx_arr].sum()) / 3.0, 0.0, 1.5)
        f[12] = _clip((tot_blue - float(is_blue[idx_arr].sum())) / 2.0, 0.0, 1.5)
        f[13] = _clip((tot_gold - float(is_gold[idx_arr].sum())) / 3.0, 0.0, 1.5)
        f[14] = 1.0 if (rem_len > 0 and (tot_black - float(is_black[idx_arr].sum())) >= rem_len - 0.5) else 0.0
        f[15] = 1.0 if (k_len == 4 and has_square) else 0.0
        f[16] = _clip(float(is_face[idx_arr].sum()) / 5.0, 0.0, 1.0)
        f[17] = _clip((tot_king - float(is_king[idx_arr].sum())) / 4.0, 0.0, 1.5)
        f[18] = _clip(float(is_debuff[idx_arr].sum()) / 5.0, 0.0, 1.0)
        f[19] = _clip(float(is_fd[idx_arr].sum()) / 5.0, 0.0, 1.0)
        f[20] = 1.0 if has_certified_lethal else 0.0
        f[21] = 1.0 if (has_certified_lethal and not is_leth) else 0.0
        f[26] = len(hand_plans[sub].left) / 10.0 if sub in hand_plans else 0.0
        act = ["PlayHand", idx_arr]
        outcome(f, obs, act, j_keys, eval_game)

        a_idx = len(actions)
        if last_chance_lethal:
            # Jointly constrain (a, p) to certified lethal plans ONLY!
            l_indices = sorted(lethal_p_for_sub[sub])
            cand_plans = [play_jplans[pi] for pi in l_indices]
            for new_pi, old_pi in enumerate(l_indices):
                hp = hand_plans_by_p.get((sub, old_pi))
                if hp is not None:
                    move_plans_by_p[(a_idx, new_pi)] = hp
        else:
            cand_plans = play_jplans
            for old_pi in range(len(play_jplans)):
                hp = hand_plans_by_p.get((sub, old_pi))
                if hp is not None:
                    move_plans_by_p[(a_idx, old_pi)] = hp
        if sub in hand_plans:
            move_plans[a_idx] = hand_plans[sub]

        actions.append(act)
        c_kinds.append(play_kind_id)
        c_objs.append(PAD_ID)
        c_nums.append(f)
        c_masks.append(_card_mask_row(sub, n))
        p_plans_list.append(cand_plans)

    # 2. ALL legal Discard subsets (suppressed on last-chance certified lethal)
    if can_disc and not last_chance_lethal:
        for sub in subsets:
            idx_arr = list(sub)
            k_len = len(sub)
            rem_len = max(1, n - k_len)
            disc_val = float(card_vals[idx_arr].sum())
            rem_val = tot_cval - disc_val

            f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
            f[22] = 1.0  # Discard
            f[1] = _clip(k_len / 5.0, 0.0, 1.0)
            f[4] = _clip(max_est / needed, 0.0, 2.0)
            f[9] = _clip((tot_steel - float(is_steel[idx_arr].sum())) / 4.0, 0.0, 1.5)
            f[10] = _clip((float(is_glass.sum()) - float(is_glass[idx_arr].sum())) / 4.0, 0.0, 1.5)
            f[12] = _clip(float(is_purple[idx_arr].sum()) / 2.0, 0.0, 1.5)
            f[20] = 1.0 if has_certified_lethal else 0.0
            f[25] = _clip(rem_val / (rem_len * 2.0), 0.0, 1.5)
            f[26] = _clip(disc_val / (k_len * 2.0), 0.0, 1.5)
            act = ["Discard", idx_arr]
            outcome(f, obs, act, j_keys, eval_game)

            actions.append(act)
            c_kinds.append(disc_kind_id)
            c_objs.append(PAD_ID)
            c_nums.append(f)
            c_masks.append(_card_mask_row(sub, n))
            p_plans_list.append(disc_jplans)

    # 3. Direct legal UseConsumable / DirectedDeath & SellCard in combat (suppressed on last-chance certified lethal)
    if not last_chance_lethal:
        seen_other: set[tuple[Any, ...]] = set()
        cons_list = obs.get("consumables") or []
        for act in raw_legal:
            if not act:
                continue
            k = act[0]
            if k == "UseConsumable":
                c_idx = int(act[1]) if len(act) > 1 and isinstance(act[1], int) else -1
                card = cons_list[c_idx] if 0 <= c_idx < len(cons_list) else None
                ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
                prio = COMBAT_CONSUMABLE_PRIORITY.get(ck, 0.35)
                if ck in PLANET_TO_HAND:
                    prio = 0.65
                expanded = (
                    _safe_tarot_targets(obs, act, ck, budget, max_combos=12 if ck == "c_death" else 10, expert=force_include_action)
                    if (len(act) >= 3 and isinstance(act[2], list) and act[2])
                    else [list(act)]
                )
                for cand_act in expanded:
                    ckey = tuple(tuple(v) if isinstance(v, list) else v for v in cand_act)
                    if ckey in seen_other:
                        continue
                    seen_other.add(ckey)
                    f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
                    f[27] = 1.0
                    f[28] = prio
                    f[29] = 1.0 if ck in ("c_justice", "c_chariot", "c_death", "c_aura", "c_cryptid") else 0.0
                    f[30] = 1.0 if ck in PLANET_TO_HAND else 0.0
                    if cand_act[0] == "DirectedDeath":
                        _death_features(f, obs, cand_act, 9)
                        tidxs = cand_act[2:4]
                    else:
                        tidxs = cand_act[2] if (len(cand_act) >= 3 and isinstance(cand_act[2], list)) else []
                    describe(f, obs, cand_act, j_keys)
                    actions.append(cand_act)
                    c_kinds.append(ACTION_KIND_TO_ID["UseConsumable"])
                    c_objs.append(obj_id(ck))
                    c_nums.append(f)
                    c_masks.append(_card_mask_row(tidxs, n))
                    p_plans_list.append([id_jplan])
            elif k == "SellCard":
                ckey = tuple(act)
                if ckey in seen_other:
                    continue
                seen_other.add(ckey)
                card, _ = bc_pilot.resolve_card(obs, act)
                fd = bool(card and card.get("face_down"))
                ck = "" if (not card or fd) else str(card.get("key") or "")
                f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
                describe(f, obs, act, j_keys)
                actions.append(list(act))
                c_kinds.append(ACTION_KIND_TO_ID["SellCard"])
                c_objs.append(obj_id(ck, face_down=fd))
                c_nums.append(f)
                c_masks.append(_card_mask_row((), n))
                p_plans_list.append([id_jplan])

    if not actions:
        raise RuntimeError("No legal combat actions available")
    # Auto-execute if literally only 1 (a, p) choice exists (e.g., last-chance single certified lethal!)
    if len(actions) == 1 and len(p_plans_list[0]) == 1 and force_include_action is None:
        hp = move_plans_by_p.get((0, 0), move_plans.get(0))
        return (actions[0], p_plans_list[0][0], hp), None

    s_type, s_obj, s_slot, s_num, hand_tok_idx = encode_state_tokens_v23(
        obs, pre_boss_jokers, phase_code=1, max_ante_cleared=max_ante_cleared, max_est_score=max_est
    )
    return None, {
        "phase": "combat",
        "actions": actions,
        "p_plans": p_plans_list,
        "p_feats": [_pack_p_feats(ps) for ps in p_plans_list],
        "move_plans": move_plans,
        "move_plans_by_p": move_plans_by_p,
        "has_certified_lethal": has_certified_lethal,
        "s_type": s_type,
        "s_obj": s_obj,
        "s_slot": s_slot,
        "s_num": s_num,
        "hand_tok_idx": hand_tok_idx,
        "max_ante_cleared": int(max_ante_cleared),
        "c_kind": np.asarray(c_kinds, dtype=np.int64),
        "c_obj": np.asarray(c_objs, dtype=np.int64),
        "c_num": np.stack(c_nums, axis=0).astype(np.float32),
        "c_card_mask": np.stack(c_masks, axis=0).astype(np.float32),
    }


def build_shop_decision_v23(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    *,
    pre_boss_jokers: list[str],
    max_ante_cleared: int,
    free_in_row: int = 0,
    force_include_action: list[Any] | None = None,
) -> tuple[tuple[list[Any], JokerPlan] | None, dict[str, Any] | None]:
    """Build V2.3 shop / pack_opening decision (ZERO free-action loops, conditional p_plans)."""
    obs = public_obs(obs)
    hand = obs.get("hand") or []
    n_hand = len(hand)
    remaining = max(0, DEFAULT_MAX_FREE_MOVES - free_in_row)
    budget = _hand_budget(raw_legal, n_hand, remaining)
    allowed = [a for a in raw_legal if a and a[0] not in FREE_ACTION_KINDS]
    base, _ = expand_stage5_shop_actions(obs, allowed)

    actions: list[list[Any]] = []
    for act in base:
        if act[0] in ("UseConsumable", "PickPackCard", "BuyAndUse") and len(act) > 2 and act[2]:
            card, _ = bc_pilot.resolve_card(obs, act)
            ck = bc_pilot.card_key(card)
            actions.extend(_safe_tarot_targets(
                obs, act, ck, budget, max_combos=12 if ck == "c_death" else 10, expert=force_include_action
            ))
        else:
            actions.append(act)

    # Guarantee expert shop action is present if forced during extraction
    if force_include_action is not None and force_include_action[0] not in FREE_ACTION_KINDS:
        if force_include_action not in actions:
            actions.append(force_include_action)

    # Deduplicate while preserving order
    dedup_actions: list[list[Any]] = []
    seen_a: set[tuple[Any, ...]] = set()
    for a in actions:
        key = tuple(tuple(v) if isinstance(v, list) else v for v in a)
        if key not in seen_a:
            seen_a.add(key)
            dedup_actions.append(a)
    actions = dedup_actions
    if not actions:
        actions = allowed[:1] if allowed else raw_legal[:1]
    if not actions:
        raise RuntimeError("No legal shop actions available")

    p_plans_list = [build_joker_plans(obs, raw_legal, a, remaining) for a in actions]

    if len(actions) == 1 and len(p_plans_list[0]) == 1 and force_include_action is None:
        return (actions[0], p_plans_list[0][0]), None

    g = obs.get("game") or {}
    jokers = obs.get("jokers") or []
    hands_info = obs.get("hands") or {}
    shop = obs.get("shop") or {}
    j_keys = active(obs)
    dollars = float(_f(g.get("dollars"), 0.0))
    cap = max(0.0, float(_f(g.get("interest_cap"), 25.0)))
    amt = max(0.0, float(_f(g.get("interest_amount"), 1.0)))
    rent_rate = max(0.0, float(_f(g.get("rental_rate"), 3.0)))
    bankrupt = float(_f(g.get("bankrupt_at"), 0.0))
    j_slots = float(_f(g.get("joker_slots"), 5.0))
    rent_cnt = sum(1 for j in jokers if isinstance(j, dict) and (j.get("stickers") or {}).get("rental"))
    rent_total = rent_cnt * rent_rate
    int_now, _, _ = _interest_info(dollars - rent_total, cap, amt)
    cur_j_score = max(1.0, _joker_order_score(jokers, tuple(range(len(jokers))))) if jokers else 200.0
    top_hand = max(
        HAND_TYPES,
        key=lambda h: float(_f((hands_info.get(h) or {}).get("level"), 1.0)) * 3.0 + float(_f((hands_info.get(h) or {}).get("played"), 0.0)),
    )
    other_prices = sorted([
        float(_f(c.get("cost"), 99.0))
        for area in ("jokers", "boosters", "vouchers")
        for c in (shop.get(area) or [])
        if isinstance(c, dict)
    ])
    min_shop_price = other_prices[0] if other_prices else 99.0

    n = len(actions)
    c_kind = np.zeros(n, dtype=np.int64)
    c_obj = np.zeros(n, dtype=np.int64)
    c_num = np.zeros((n, CAND_NUM_DIM), dtype=np.float32)
    c_masks = np.zeros((n, max(1, min(MAX_HAND_SLOTS, max(1, n_hand)))), dtype=np.float32)

    for i, raw_act in enumerate(actions):
        act = raw_act
        tidxs: list[int] = []
        if act[0] == "DirectedDeath":
            src = hand[act[3]]
            c_num[i, 28:32] = (
                (RANK_TO_IDX.get(src.get("rank"), -1) + 1) / 13.0,
                src.get("key") == "m_glass",
                src.get("key") == "m_steel",
                src.get("seal") == "Red",
            )
            tidxs = act[2:4]
            act = [act[4], act[1], act[2:4]]
        elif len(act) >= 3 and isinstance(act[2], list):
            tidxs = [t for t in act[2] if isinstance(t, int)]
        for t in tidxs:
            if 0 <= t < c_masks.shape[1]:
                c_masks[i, t] = 1.0

        kind = str(act[0])
        c_kind[i] = ACTION_KIND_TO_ID.get(kind, 0)
        card, price = bc_pilot.resolve_card(obs, act)
        if kind == "PickPackCard":
            price = 0.0
        fd = bool(card and card.get("face_down"))
        ck = "" if (not card or fd) else str(card.get("key") or "")
        c_obj[i] = obj_id(ck, face_down=fd)

        st = (card.get("stickers") or {}) if isinstance(card, dict) else {}
        ed = str(card.get("edition") or "").lower() if isinstance(card, dict) else ""
        sell_v = float(_f(card.get("sell_cost"), 0.0)) if isinstance(card, dict) else 0.0

        if kind == "SellCard":
            post_d = dollars + sell_v
            d_rent = -rent_rate if st.get("rental") else 0.0
        elif kind in ("BuyCard", "BuyAndUse", "RedeemVoucher", "OpenBooster", "Reroll"):
            post_d = dollars - float(price)
            d_rent = rent_rate if (kind == "BuyCard" and st.get("rental")) else 0.0
        else:
            post_d = dollars
            d_rent = 0.0
        if kind == "PickPackCard" and ck.startswith("j_") and st.get("rental"):
            d_rent = rent_rate
        post_ar = post_d - (rent_total + d_rent)
        int_post, _, _ = _interest_info(post_ar, cap, amt)
        d_int = int_post - int_now

        d_j_score_log = 0.0
        if kind in ("BuyCard", "PickPackCard") and ck.startswith("j_") and isinstance(card, dict):
            sim_j = list(jokers) + [card]
            new_sc = max(1.0, _joker_order_score(sim_j, tuple(range(len(sim_j)))))
            d_j_score_log = math.log(new_sc / cur_j_score)
        elif kind == "SellCard" and act[1] == "jokers" and 0 <= act[2] < len(jokers):
            sim_j = [j for idx_j, j in enumerate(jokers) if idx_j != act[2]]
            new_sc = max(1.0, _joker_order_score(sim_j, tuple(range(len(sim_j))))) if sim_j else 200.0
            d_j_score_log = math.log(new_sc / cur_j_score)

        p_hand = PLANET_TO_HAND.get(ck, "")
        p_match = 1.0 if (p_hand and p_hand == top_hand) else 0.0
        t_gain = 0.0
        if kind in ("PickPackCard", "UseConsumable", "BuyAndUse") and tidxs:
            valid_t = [t for t in tidxs if 0 <= t < len(hand)]
            if valid_t:
                vals = [_card_value_score(hand[t], obs) for t in valid_t]
                if ck == "c_death" and len(valid_t) == 2:
                    t_gain = vals[1] - vals[0]
                elif ck == "c_hanged_man":
                    t_gain = 1.0 - sum(vals) / len(vals)
                else:
                    t_gain = sum(vals) / len(vals)

        c_num[i, 1] = _clip(float(price) / 15.0, 0.0, 2.0)
        c_num[i, 2] = _clip(sell_v / 15.0, 0.0, 2.0)
        c_num[i, 3] = _clip(post_d / 50.0, -1.0, 4.0)
        c_num[i, 4] = _clip(post_ar / 50.0, -1.0, 4.0)
        c_num[i, 5] = _clip(d_int / 5.0, -2.0, 2.0)
        c_num[i, 6] = _clip(d_rent / 6.0, -1.0, 1.0)
        c_num[i, 7] = 1.0 if post_ar < bankrupt else 0.0
        c_num[i, 8] = 1.0 if (post_d >= min_shop_price and kind in ("BuyCard", "BuyAndUse", "OpenBooster", "RedeemVoucher")) else 0.0
        c_num[i, 9] = 1.0 if st.get("eternal") else 0.0
        c_num[i, 10] = 1.0 if st.get("perishable") else 0.0
        c_num[i, 11] = 1.0 if st.get("rental") else 0.0
        c_num[i, 12] = _clip(d_j_score_log / 2.0, -2.0, 2.0)
        c_num[i, 14] = 1.0 if (ck in XMULT_JOKERS or ed == "polychrome") else 0.0
        c_num[i, 15] = 1.0 if ck in SCALING_JOKERS else 0.0
        c_num[i, 16] = 1.0 if ck in ECON_JOKERS else 0.0
        c_num[i, 17] = 1.0 if ed == "foil" else 0.0
        c_num[i, 18] = 1.0 if ed == "holo" else 0.0
        c_num[i, 19] = 1.0 if ed == "polychrome" else 0.0
        c_num[i, 20] = 1.0 if ed == "negative" else 0.0
        c_num[i, 21] = p_match
        c_num[i, 22] = _clip(t_gain / 2.0, -2.0, 2.0)
        c_num[i, 23] = _clip((j_slots - len(jokers)) / 5.0, -1.0, 2.0)
        c_num[i, 24] = 1.0 if kind == "NextRound" else 0.0
        c_num[i, 25] = 1.0 if kind == "Reroll" else 0.0
        c_num[i, 26] = 1.0 if kind == "OpenBooster" else 0.0
        c_num[i, 27] = 1.0 if kind == "RedeemVoucher" else 0.0
        describe(c_num[i], obs, raw_act, j_keys)

    s_type, s_obj, s_slot, s_num, hand_tok_idx = encode_state_tokens_v23(
        obs, pre_boss_jokers, phase_code=0, max_ante_cleared=max_ante_cleared
    )
    phase_str = "pack_opening" if obs.get("phase") == "pack_opening" else "shop"
    return None, {
        "phase": phase_str,
        "actions": actions,
        "p_plans": p_plans_list,
        "p_feats": [_pack_p_feats(ps) for ps in p_plans_list],
        "move_plans": {},
        "move_plans_by_p": {},
        "has_certified_lethal": False,
        "s_type": s_type,
        "s_obj": s_obj,
        "s_slot": s_slot,
        "s_num": s_num,
        "hand_tok_idx": hand_tok_idx,
        "max_ante_cleared": int(max_ante_cleared),
        "c_kind": c_kind,
        "c_obj": c_obj,
        "c_num": c_num,
        "c_card_mask": c_masks,
    }


def build_blind_select_decision_v23(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    *,
    pre_boss_jokers: list[str],
    max_ante_cleared: int,
    free_in_row: int = 0,
    force_include_action: list[Any] | None = None,
) -> tuple[tuple[list[Any], JokerPlan] | None, dict[str, Any] | None]:
    """Build V2.3 blind_select / round_eval decision (auto-executes unique action, conditional p_plans)."""
    obs = public_obs(obs)
    cash = obs.get("phase") == "round_eval"
    phase = "round_eval" if cash else "blind_select"
    remaining = max(0, DEFAULT_MAX_FREE_MOVES - free_in_row)
    actions = [a for a in raw_legal if a and a[0] not in FREE_ACTION_KINDS]
    if force_include_action is not None and force_include_action[0] not in FREE_ACTION_KINDS:
        if force_include_action not in actions:
            actions.append(force_include_action)
    if not actions:
        actions = raw_legal[:1]
    if not actions:
        raise RuntimeError("No legal blind_select/round_eval actions available")

    p_plans_list = [build_joker_plans(obs, raw_legal, a, remaining) for a in actions]

    # Auto-execute when unique (a, p) exists (e.g., CashOut with no sell/use actions)
    if len(actions) == 1 and len(p_plans_list[0]) == 1 and force_include_action is None:
        return (actions[0], p_plans_list[0][0]), None

    board = obs.get("blinds") or {}
    current = board.get((obs.get("game") or {}).get("blind_on_deck")) or {}
    j_keys = active(obs)
    n = len(actions)
    c_num = np.zeros((n, CAND_NUM_DIM), dtype=np.float32)
    c_obj = np.zeros(n, dtype=np.int64)
    c_kind = np.zeros(n, dtype=np.int64)
    for i, a in enumerate(actions):
        kind = a[0]
        c_kind[i] = ACTION_KIND_TO_ID.get(kind, 0)
        card, _ = bc_pilot.resolve_card(obs, a)
        if kind == "SelectBlind":
            c_num[i, 0] = 1.0
            c_obj[i] = obj_id(current.get("key"))
        elif kind == "SkipBlind":
            tag = current.get("tag")
            c_num[i, 1:4] = (
                1.0,
                float(tag in ("tag_investment", "tag_negative", "tag_rare", "tag_voucher", "tag_polychrome", "tag_holo")),
                hand_id(current.get("orbital_hand")),
            )
            c_obj[i] = obj_id(tag)
        elif kind == "RerollBoss":
            c_obj[i] = obj_id((board.get("Boss") or {}).get("key"))
            c_num[i, 4:6] = (10.0 / 15.0, float("v_retcon" in (obs.get("vouchers") or ())))
        elif card:
            c_obj[i] = obj_id(card.get("key"), face_down=bool(card.get("face_down")))
        describe(c_num[i], obs, a, j_keys)

    s_type, s_obj, s_slot, s_num, hand_tok_idx = encode_state_tokens_v23(
        obs, pre_boss_jokers, phase_code=3 if cash else 2, max_ante_cleared=max_ante_cleared
    )
    return None, {
        "phase": phase,
        "actions": actions,
        "p_plans": p_plans_list,
        "p_feats": [_pack_p_feats(ps) for ps in p_plans_list],
        "move_plans": {},
        "move_plans_by_p": {},
        "has_certified_lethal": False,
        "s_type": s_type,
        "s_obj": s_obj,
        "s_slot": s_slot,
        "s_num": s_num,
        "hand_tok_idx": hand_tok_idx,
        "max_ante_cleared": int(max_ante_cleared),
        "c_kind": c_kind,
        "c_obj": c_obj,
        "c_num": c_num,
        "c_card_mask": np.zeros((n, 1), dtype=np.float32),
    }
