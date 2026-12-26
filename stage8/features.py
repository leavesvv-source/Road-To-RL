"""BalatroZero V2 unified entity-token feature extractor & engine-computed public action consequences.

Strictly public `player_view` only (NEVER reads seed, card ID, face-down card identity, or future deck order).
Supports ALL decision phases:
  - shop / pack_opening (with Top-4 Joker reorder, explicit legal tarot targets, and public cash/rent/scoring consequences)
  - selecting_hand (ALL Antes 1..8! Fast C++ subset scoring + Discard draws + legal UseConsumable + dynamic ReorderJokers)
  - blind_select and round_eval (boss reroll, tags, inventory and order)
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
from stage4 import build as s4_build
from stage5.actions import (
    _card_value_score,
    _joker_order_score,
    expand_stage5_shop_actions,
    generate_tarot_targets,
    topk_joker_reorders,
)
from stage5.env import _score_subsets_fast
from stage7.combat import COMBAT_CONSUMABLE_PRIORITY, capture_public_joker_keys
from stage8.hand_order import HandOrder, SwapPlan, forced_indices, public_obs
from stage8.vocab import (
    ACTION_KIND_TO_ID,
    FACE_DOWN_ID,
    PAD_ID,
    TOKEN_TYPE_TO_ID,
    obj_id,
)

from stage8.mechanics import (
    STATE_NUM_DIM, CAND_NUM_DIM, complete, growth_subsets, hand_id, runtime,
)

XMULT_JOKERS = frozenset({
    "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_constellation", "j_hologram",
    "j_steel_joker", "j_glass", "j_cavendish", "j_card_sharp", "j_blackboard", "j_baron",
    "j_triboulet", "j_yorick", "j_caino", "j_photograph", "j_stencil", "j_ramen",
    "j_campfire", "j_obelisk", "j_lucky_cat", "j_vampire", "j_throwback", "j_drivers_license",
    "j_acrobat", "j_seeing_double", "j_flower_pot", "j_hit_the_road", "j_loyalty_card",
    "j_baseball", "j_ancient", "j_idol", "j_madness", "j_bloodstone", "j_blueprint", "j_brainstorm",
})
SCALING_JOKERS = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_square", "j_trousers", "j_constellation",
    "j_hologram", "j_red_card", "j_supernova", "j_runner", "j_castle", "j_wee",
    "j_ceremonial", "j_vampire", "j_obelisk", "j_lucky_cat", "j_campfire", "j_flash",
    "j_bull", "j_bootstraps", "j_swashbuckler", "j_glass", "j_steel_joker", "j_madness",
    "j_yorick", "j_caino", "j_throwback", "j_fortune_teller",
})
ECON_JOKERS = frozenset({
    "j_golden", "j_cloud_9", "j_rocket", "j_delayed_grat", "j_business", "j_faceless",
    "j_todo_list", "j_mail", "j_reserved_parking", "j_to_the_moon", "j_credit_card",
    "j_egg", "j_gift", "j_midas_mask", "j_satellite", "j_rough_gem", "j_trading",
    "j_chaos", "j_matador", "j_ticket",
})
PLANET_TO_HAND: dict[str, str] = {
    "c_pluto": "High Card", "c_mercury": "Pair", "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind", "c_saturn": "Straight", "c_jupiter": "Flush",
    "c_earth": "Full House", "c_mars": "Four of a Kind", "c_neptune": "Straight Flush",
    "c_planet_x": "Five of a Kind", "c_ceres": "Flush House", "c_eris": "Flush Five",
}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _interest_info(dollars: float, cap: float, amt: float) -> tuple[float, float, float]:
    """Return (earned_interest, brackets, dist_to_next_bracket)."""
    if cap <= 0.0:
        return 0.0, 0.0, 0.0
    eff = min(max(0.0, dollars), cap)
    br = math.floor(eff / 5.0)
    dist = 0.0 if dollars >= cap else (5.0 - (max(0.0, dollars) % 5.0))
    return br * amt, br, dist


def encode_state_tokens(
    obs: dict[str, Any],
    pre_boss_jokers: list[str],
    *,
    phase_code: int,
    max_est_score: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode public observation into compact entity token sequence:
      s_type: int64 [T]
      s_obj:  int64 [T]
      s_slot: int64 [T]
      s_num:  float32 [T, STATE_NUM_DIM]
    """
    g = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    blinds = obs.get("blinds") or {}
    upcoming = blinds.get("Boss") or {}
    bl = obs.get("blind") or upcoming
    jokers = obs.get("jokers") or []
    cons = obs.get("consumables") or []
    vouchers = obs.get("vouchers") or []
    hand = obs.get("hand") or []
    hands_info = obs.get("hands") or {}
    deck = obs.get("deck") or {}
    deck_cards = deck.get("cards") if isinstance(deck, dict) else (deck if isinstance(deck, list) else [])

    ante = float(_f(g.get("ante"), 1.0))
    rnd = float(_f(g.get("round"), 1.0))
    dollars = float(_f(g.get("dollars"), 0.0))
    cap = max(0.0, float(_f(g.get("interest_cap"), 25.0)))
    amt = max(0.0, float(_f(g.get("interest_amount"), 1.0)))
    rent_rate = max(0.0, float(_f(g.get("rental_rate"), 3.0)))
    bankrupt = float(_f(g.get("bankrupt_at"), 0.0))
    discount = max(0.0, float(_f(g.get("discount_percent"), 0.0)))
    j_slots = max(1.0, float(_f(g.get("joker_slots"), 5.0)))
    c_slots = max(1.0, float(_f(g.get("consumable_slots"), 2.0)))
    bod = str(g.get("blind_on_deck") or "")
    boss_key = str(bl.get("key") or "")
    target = max(1.0, float(_f(bl.get("chips"), 300.0)))
    cur_chips = max(0.0, float(_f(g.get("chips"), 0.0)))
    needed = max(0.0, target - cur_chips)
    hands_left = float(_f(cr.get("hands_left"), 0.0))
    discards_left = float(_f(cr.get("discards_left"), 0.0))
    reroll_cost = float(_f(cr.get("reroll_cost"), 5.0))
    free_rerolls = float(_f(cr.get("free_rerolls"), 0.0))

    rent_cnt = sum(1 for j in jokers if isinstance(j, dict) and (j.get("stickers") or {}).get("rental"))
    rent_total = rent_cnt * rent_rate
    after_rent = dollars - rent_total
    interest_now, br_now, dist_next = _interest_info(dollars, cap, amt)
    interest_ar, _, _ = _interest_info(after_rent, cap, amt)
    xmult_cnt = sum(
        1 for j in jokers
        if isinstance(j, dict) and not j.get("face_down") and (
            str(j.get("key") or "") in XMULT_JOKERS or str(j.get("edition") or "").lower() == "polychrome"
        )
    )
    fd_j_cnt = sum(1 for j in jokers if isinstance(j, dict) and j.get("face_down"))

    # Compact public deck composition stats (never uses draw order!)
    n_deck = max(1, len(deck_cards))
    suit_cnts = [0, 0, 0, 0]
    n_face = n_enh = n_glass = n_steel = n_seal = 0
    for c in deck_cards:
        if not isinstance(c, dict) or c.get("face_down"):
            continue
        si = SUIT_TO_IDX.get(str(c.get("suit") or ""), -1)
        if si >= 0:
            suit_cnts[si] += 1
        if str(c.get("rank") or "") in ("Jack", "Queen", "King"):
            n_face += 1
        ck = str(c.get("key") or "")
        if ck not in ("", "c_base"):
            n_enh += 1
            if ck == "m_glass":
                n_glass += 1
            elif ck == "m_steel":
                n_steel += 1
        if c.get("seal"):
            n_seal += 1
    top_suit_share = max(suit_cnts) / n_deck

    t_types: list[int] = []
    t_objs: list[int] = []
    t_slots: list[int] = []
    t_nums: list[np.ndarray] = []

    # 1. GLOBAL token
    gv = np.zeros(STATE_NUM_DIM, dtype=np.float32)
    gv[0] = float(phase_code == 0)  # shop/pack
    gv[1] = float(phase_code == 1)  # combat
    gv[2] = float(phase_code == 2)  # blind_select
    gv[3] = _clip(ante / 8.0, 0.0, 2.0)
    gv[4] = _clip(rnd / 24.0, 0.0, 2.0)
    gv[5] = 1.0 if bod == "Small" else 0.0
    gv[6] = 1.0 if bod == "Big" else 0.0
    gv[7] = 1.0 if bod == "Boss" else 0.0
    gv[8] = _clip(dollars / 50.0, -1.0, 4.0)
    gv[9] = _clip(after_rent / 50.0, -1.0, 4.0)
    gv[10] = _clip(rent_total / 15.0, 0.0, 2.0)
    gv[11] = _clip(interest_ar / 10.0, 0.0, 3.0)
    gv[12] = _clip(br_now / 10.0, 0.0, 2.0)
    gv[13] = _clip(dist_next / 5.0, 0.0, 1.0)
    gv[14] = _clip(discount / 100.0, 0.0, 1.0)
    gv[15] = _clip(reroll_cost / 15.0, 0.0, 2.0)
    gv[16] = 1.0 if free_rerolls > 0 else 0.0
    gv[17] = _clip(len(jokers) / j_slots, 0.0, 2.0)
    gv[18] = _clip((j_slots - len(jokers)) / 5.0, -1.0, 2.0)
    gv[19] = _clip(len(cons) / c_slots, 0.0, 2.0)
    gv[20] = _clip(cur_chips / target, 0.0, 2.0)
    gv[21] = _clip(math.log1p(needed) / 15.0, 0.0, 1.5)
    gv[22] = _clip(math.log1p(max(0.0, max_est_score)) / 15.0, 0.0, 1.5)
    gv[23] = _clip(max_est_score / max(1.0, needed), 0.0, 2.0)
    gv[24] = _clip(hands_left / 5.0, 0.0, 2.0)
    gv[25] = _clip(discards_left / 4.0, 0.0, 2.0)
    gv[26] = _clip(xmult_cnt / 4.0, 0.0, 2.0)
    gv[27] = 1.0 if fd_j_cnt > 0 else 0.0
    gv[28] = _clip(len(deck_cards) / 52.0, 0.0, 2.0)
    gv[29] = top_suit_share
    gv[30] = _clip((n_glass + n_steel + 0.5 * n_enh) / n_deck, 0.0, 2.0)
    gv[31] = _clip((n_face + n_seal) / n_deck, 0.0, 2.0)
    gv[32:47] = (
        obs.get("phase") == "round_eval", obs.get("phase") == "pack_opening",
        bool(bl.get("disabled")), g.get("boss_rerolled",False), _f(g.get("skips"))/16,
        _f(cr.get("hands_played"))/6, _f(cr.get("discards_used"))/5, _f(cr.get("cash_out"))/25,
        _f(g.get("probabilities_normal"))/4, _f(g.get("hand_size"))/12,
        _f(g.get("unused_discards"))/50, _f(g.get("inflation"))/10,
        _f(g.get("bankrupt_at"))/20, _f(obs.get("deck_size"))/52,
        _f(obs.get("discard_size"))/52,
    )
    t_types.append(TOKEN_TYPE_TO_ID["GLOBAL"])
    t_objs.append(obj_id(boss_key if boss_key else bod))
    t_slots.append(0)
    t_nums.append(gv)

    def token(kind, key, slot=0, values=()):
        f = np.zeros(STATE_NUM_DIM, dtype=np.float32)
        f[:len(values)] = values
        t_types.append(TOKEN_TYPE_TO_ID[kind])
        t_objs.append(obj_id(key))
        t_slots.append(min(slot,15))
        t_nums.append(f)

    for i, name in enumerate(("Small", "Big", "Boss"), 1):
        entry = blinds.get(name) or {}
        if entry:
            token("BLIND", entry.get("key"), i, (
                math.log1p(max(0., _f(entry.get("chips"))))/15, name==bod,
                entry.get("state")=="Upcoming", entry.get("state")=="Skipped",
                entry.get("state")=="Defeated", entry.get("state")=="Select"))
            if entry.get("tag"):
                token("REWARD",entry["tag"],i,(hand_id(entry.get("orbital_hand")),))
    for i, tag in enumerate(obs.get("tags") or (),1):
        token("TAG",tag if isinstance(tag,str) else tag.get("key"),i)
    if g.get("last_tarot_planet"):
        token("LAST_TAROT",g["last_tarot_planet"])
    pack = obs.get("pack") or {}
    if pack:
        token("PACK",pack.get("kind"),0,(_f(pack.get("choices_remaining"))/2,len(pack.get("cards") or ())/5))
    dist = np.zeros(STATE_NUM_DIM,np.float32)
    for c in deck_cards:
        if c.get("face_down"):
            continue
        rk = RANK_TO_IDX.get(c.get("rank"))
        su = SUIT_TO_IDX.get(c.get("suit"))
        if rk is not None:
            dist[rk] += .1
            if c.get("remaining"):
                dist[13+rk] += .1
        if su is not None:
            dist[26+su] += .05
            if c.get("remaining"):
                dist[30+su] += .05
        if c.get("seal") in ("Red","Blue","Gold","Purple"):
            dist[34+("Red","Blue","Gold","Purple").index(c["seal"])] += .1
    token("DECK",None,0,dist)

    # 2. Ordered joker tokens
    for idx, j in enumerate(jokers):
        if not isinstance(j, dict):
            continue
        fd = bool(j.get("face_down"))
        jk = "" if fd else str(j.get("key") or "")
        st = j.get("stickers") or {}
        ed = str(j.get("edition") or "").lower()
        ch, am, xm, sc = (0.0, 0.0, 1.0, 0.0) if (fd or j.get("debuff")) else s4_build._joker_powers(j, active_only=True)
        jv = np.zeros(STATE_NUM_DIM, dtype=np.float32)
        jv[0] = 0.0 if (fd or j.get("debuff")) else 1.0
        jv[1] = _clip(math.log1p(max(0.0, ch)) / 6.0, 0.0, 2.0)
        jv[2] = _clip(math.log1p(max(0.0, am)) / 5.0, 0.0, 2.0)
        jv[3] = _clip(math.log(max(1.0, xm)) / 2.5, 0.0, 2.0)
        jv[4] = _clip(math.log1p(max(0.0, sc)) / 5.0, 0.0, 2.0)
        jv[5] = 1.0 if st.get("eternal") else 0.0
        jv[6] = 1.0 if st.get("rental") else 0.0
        jv[7] = 1.0 if st.get("perishable") else 0.0
        pt = st.get("perish_tally")
        jv[8] = _clip(_f(pt) / 5.0, 0.0, 1.0) if (st.get("perishable") and pt is not None) else 0.0
        jv[9] = _clip(_f(j.get("sell_cost")) / 10.0, 0.0, 3.0)
        jv[10] = 1.0 if ed == "foil" else 0.0
        jv[11] = 1.0 if ed == "holo" else 0.0
        jv[12] = 1.0 if ed == "polychrome" else 0.0
        jv[13] = 1.0 if ed == "negative" else 0.0
        jv[14] = 1.0 if jk in XMULT_JOKERS else 0.0
        jv[15] = 1.0 if jk in SCALING_JOKERS else 0.0
        jv[16] = 1.0 if jk in ECON_JOKERS else 0.0
        jv[17] = 1.0 if fd else 0.0
        if not fd:
            jv[18:] = runtime(j,cr)
        t_types.append(TOKEN_TYPE_TO_ID["JOKER"])
        t_objs.append(obj_id(jk, face_down=fd))
        t_slots.append(min(15, idx + 1))
        t_nums.append(jv)

    # 2b. Amber Acorn public pre-Boss joker set memory (unordered slot=0, ONLY when face-down jokers exist)
    if fd_j_cnt > 0 and pre_boss_jokers:
        for jk in pre_boss_jokers:
            pv = np.zeros(STATE_NUM_DIM, dtype=np.float32)
            pv[14] = 1.0 if jk in XMULT_JOKERS else 0.0
            pv[15] = 1.0 if jk in SCALING_JOKERS else 0.0
            t_types.append(TOKEN_TYPE_TO_ID["PRE_BOSS_JOKER"])
            t_objs.append(obj_id(jk))
            t_slots.append(0)
            t_nums.append(pv)

    # 3. Owned consumables
    for idx, c in enumerate(cons):
        if not isinstance(c, dict):
            continue
        fd = bool(c.get("face_down"))
        ck = "" if fd else str(c.get("key") or "")
        cv = np.zeros(STATE_NUM_DIM, dtype=np.float32)
        cv[0] = _clip(_f(c.get("sell_cost")) / 10.0, 0.0, 2.0)
        cv[1] = COMBAT_CONSUMABLE_PRIORITY.get(ck, 0.3)
        cv[2] = 1.0 if ck in PLANET_TO_HAND else 0.0
        cv[3] = c.get("edition") == "negative"
        t_types.append(TOKEN_TYPE_TO_ID["CONSUMABLE"])
        t_objs.append(obj_id(ck, face_down=fd))
        t_slots.append(min(15, idx + 1))
        t_nums.append(cv)

    # 4. All HAND_TYPE tokens (by level + played count)
    ht_rows: list[tuple[float, str, dict[str, Any]]] = []
    tot_played = max(1.0, sum(float(_f((hands_info.get(h) or {}).get("played"), 0.0)) for h in HAND_TYPES))
    for h in HAND_TYPES:
        info = hands_info.get(h) or {}
        lvl = float(_f(info.get("level"), 1.0))
        pl = float(_f(info.get("played"), 0.0))
        ht_rows.append((lvl * 3.0 + pl, h, info))
    ht_rows.sort(reverse=True)
    for _, h, info in ht_rows:
        lvl = float(_f(info.get("level"), 1.0))
        pl = float(_f(info.get("played"), 0.0))
        ch = float(_f(info.get("chips"), 10.0))
        mu = float(_f(info.get("mult"), 1.0))
        hv = np.zeros(STATE_NUM_DIM, dtype=np.float32)
        hv[0] = _clip((lvl - 1.0) / 10.0, 0.0, 3.0)
        hv[1] = _clip(math.log1p(max(0.0, ch)) / 7.0, 0.0, 2.0)
        hv[2] = _clip(math.log1p(max(0.0, mu)) / 5.0, 0.0, 2.0)
        hv[3] = _clip(pl / tot_played, 0.0, 1.0)
        hv[4] = _clip(math.log1p(pl) / 5.0, 0.0, 2.0)
        hv[5:12] = (g.get("most_played_hand")==h, h in (bl.get("eye_hands") or ()),
                    bl.get("mouth_hand")==h, _f(info.get("played_this_round"))/6,
                    g.get("last_hand_played")==h, info.get("visible",True),
                    pl == max((_f(v.get("played")) for v in hands_info.values()),default=0))
        t_types.append(TOKEN_TYPE_TO_ID["HAND_TYPE"])
        t_objs.append(obj_id(h))
        t_slots.append(0)
        t_nums.append(hv)

    # 5. Visible HAND playing cards (combat & pack_opening)
    if hand:
        for idx, c in enumerate(hand):
            if not isinstance(c, dict):
                continue
            fd = bool(c.get("face_down"))
            rk = -1 if fd else RANK_TO_IDX.get(str(c.get("rank") or ""), -1)
            su = -1 if fd else SUIT_TO_IDX.get(str(c.get("suit") or ""), -1)
            enh = "" if fd else str(c.get("key") or "c_base")
            ed = "" if fd else str(c.get("edition") or "").lower()
            seal = "" if fd else str(c.get("seal") or "")
            pv = np.zeros(STATE_NUM_DIM, dtype=np.float32)
            pv[0] = (rk + 1) / 13.0 if rk >= 0 else 0.0
            if 0 <= su < 4:
                pv[1 + su] = 1.0
            pv[5] = 1.0 if enh == "m_glass" else 0.0
            pv[6] = 1.0 if enh == "m_steel" else 0.0
            pv[7] = 1.0 if enh == "m_mult" else 0.0
            pv[8] = 1.0 if enh == "m_bonus" else 0.0
            pv[9] = 1.0 if enh == "m_stone" else 0.0
            pv[10] = 1.0 if enh == "m_gold" else 0.0
            pv[11] = 1.0 if enh == "m_lucky" else 0.0
            pv[12] = 1.0 if ed == "foil" else 0.0
            pv[13] = 1.0 if ed == "holo" else 0.0
            pv[14] = 1.0 if ed == "polychrome" else 0.0
            pv[15] = 1.0 if seal == "Red" else 0.0
            pv[16] = 1.0 if seal == "Blue" else 0.0
            pv[17] = 1.0 if seal == "Gold" else 0.0
            pv[18] = 1.0 if seal == "Purple" else 0.0
            pv[19] = 1.0 if c.get("forced") else 0.0
            pv[20] = 1.0 if c.get("debuff") else 0.0
            pv[21] = 1.0 if fd else 0.0
            if not fd:
                pv[22:26] = (enh=="m_wild", _f((c.get("ability") or {}).get("perma_bonus"))/50,
                             idx / max(len(hand),1), c.get("key")=="m_stone")
            t_types.append(TOKEN_TYPE_TO_ID["PLAYING_CARD"])
            t_objs.append(obj_id(enh, face_down=fd))
            t_slots.append(min(15, idx + 1))
            t_nums.append(pv)

    # 6. Owned VOUCHER tokens
    if isinstance(vouchers, list):
        for vk in vouchers:
            t_types.append(TOKEN_TYPE_TO_ID["VOUCHER"])
            t_objs.append(obj_id(str(vk)))
            t_slots.append(0)
            t_nums.append(np.zeros(STATE_NUM_DIM, dtype=np.float32))

    return (
        np.asarray(t_types, dtype=np.int64),
        np.asarray(t_objs, dtype=np.int64),
        np.asarray(t_slots, dtype=np.int64),
        np.stack(t_nums, axis=0).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Phase-specific Candidate Builders + Engine-Computed Public Consequences
# ---------------------------------------------------------------------------

def _hand_budget(raw: list[list[Any]], n: int, remaining: int) -> int:
    # No swaps in phases where Jackdaw does not expose hand movement.
    left = {a[1] for a in raw if a and a[0] == "SwapHandLeft"}
    return remaining if all(i in left for i in range(1, n)) else 0


def _safe_tarot_targets(
    obs: dict[str, Any], act: list[Any], card_key: str, budget: int,
    max_combos: int = 5, expert: list[Any] | None = None,
) -> list[list[Any]]:
    """Use raw legality for the item, then enforce target-dependent constraints."""
    if len(act) < 3 or not isinstance(act[2], list) or not act[2]:
        return [act]
    hand = obs.get("hand") or []
    required = set(forced_indices(hand))
    if card_key == "c_death":
        vals = [_card_value_score(c, obs) for c in hand]
        pairs = [(d, s) for d in range(len(hand)) for s in range(len(hand))
                 if d != s and d - s <= budget and required.issubset((d, s))]
        pairs.sort(key=lambda ds: (vals[ds[0]] - vals[ds[1]], max(0, ds[0] - ds[1]), ds))
        # Keep both orientations available even when a single rank dominates.
        keep = pairs[:max_combos]
        for reverse in (True, False):
            if keep and not any((d > s) == reverse for d, s in keep):
                alt = next((p for p in pairs if (p[0] > p[1]) == reverse), None)
                if alt:
                    keep[-1] = alt
        if (expert and expert[0] == "DirectedDeath" and expert[1] == act[1]
                and (expert[4] if len(expert) > 4 else "UseConsumable") == act[0]):
            pair = tuple(expert[2:4])
            if pair in pairs and pair not in keep:
                keep.append(pair)
        return [["DirectedDeath", act[1], d, s, act[0]] for d, s in keep]

    targets = [act[2]] + generate_tarot_targets(obs, card_key, act[2], max_combos=max_combos)
    if expert and expert[:2] == act[:2] and len(expert) > 2 and expert[2]:
        targets.append(expert[2])
    out = []
    for ts in targets:
        if not required.issubset(ts) or any(not 0 <= i < len(hand) for i in ts):
            continue
        if card_key == "c_aura" and any(hand[i].get("edition") or
                (hand[i].get("face_down") and ts != act[2]) for i in ts):
            continue
        cand = [act[0], act[1], list(ts)]
        if cand not in out:
            out.append(cand)
    return out


def _death_features(f: np.ndarray, obs: dict, act: list[Any], start: int) -> None:
    hand = obs["hand"]
    dst, src = act[2:4]
    a, b = hand[dst], hand[src]
    av, bv = _card_value_score(a, obs), _card_value_score(b, obs)
    f[start:start+8] = (av / 4, bv / 4, (bv - av) / 4, max(0, dst - src) / 10,
                        (RANK_TO_IDX.get(b.get("rank"), -1) + 1) / 13,
                        b.get("key") == "m_glass", b.get("key") == "m_steel", b.get("seal") == "Red")


def build_shop_decision(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    *,
    bought_keys: set[str],
    sold_keys: set[str],
    shop_visit_steps: int,
    reordered_this_shop: bool,
    pre_boss_jokers: list[str],
    free_in_row: int = 0,
    force_include_action: list[Any] | None = None,
) -> dict[str, Any]:
    """Build unified V2 feature pack for shop / pack_opening with engine-computed public consequences."""
    obs = public_obs(obs)
    remaining = max(0, DEFAULT_MAX_FREE_MOVES - free_in_row)
    budget = _hand_budget(raw_legal, len(obs.get("hand") or []), remaining)
    # Engine purchases remove their offer. A new copy of a sold key is a distinct offer.
    # The tape limit and engine prices bound repeated rerolls.
    allowed = [a for a in raw_legal if a[0] not in FREE_ACTION_KINDS]
    base, _ = expand_stage5_shop_actions(obs, allowed)
    actions, reorder_meta = [], {}
    for act in base:
        if act[0] in ("UseConsumable", "PickPackCard", "BuyAndUse") and len(act) > 2 and act[2]:
            card, _ = bc_pilot.resolve_card(obs, act)
            ck = bc_pilot.card_key(card)
            actions.extend(_safe_tarot_targets(obs, act, ck, budget, max_combos=8 if ck == "c_death" else 5,
                                                expert=force_include_action))
        else:
            actions.append(act)
    if remaining and not reordered_this_shop and obs.get("phase") == "shop" and any(
        a[0] == "SwapJokersLeft" for a in raw_legal
    ):
        for perm, gain, cost in topk_joker_reorders(obs, k=4, max_swaps=min(8, remaining)):
            reorder_meta[len(actions)] = gain, cost
            actions.append(["ReorderJokers", list(perm)])

    g = obs.get("game") or {}
    jokers = obs.get("jokers") or []
    hands_info = obs.get("hands") or {}
    shop = obs.get("shop") or {}
    dollars = float(_f(g.get("dollars"), 0.0))
    cap = max(0.0, float(_f(g.get("interest_cap"), 25.0)))
    amt = max(0.0, float(_f(g.get("interest_amount"), 1.0)))
    rent_rate = max(0.0, float(_f(g.get("rental_rate"), 3.0)))
    bankrupt = float(_f(g.get("bankrupt_at"), 0.0))
    j_slots = float(_f(g.get("joker_slots"), 5.0))
    rent_cnt = sum(1 for j in jokers if isinstance(j, dict) and (j.get("stickers") or {}).get("rental"))
    rent_total = rent_cnt * rent_rate
    int_now, _, _ = _interest_info(dollars - rent_total, cap, amt)

    # Current visible joker scoring power (for Buy/Sell/Reorder delta consequence!)
    cur_j_score = max(1.0, _joker_order_score(jokers, tuple(range(len(jokers))))) if jokers else 200.0

    # Top played/leveled hand type for Planet synergy
    top_hand = max(
        HAND_TYPES,
        key=lambda h: float(_f((hands_info.get(h) or {}).get("level"), 1.0)) * 3.0 + float(_f((hands_info.get(h) or {}).get("played"), 0.0)),
    )
    # Cheapest other shop item price (for "can still afford a second item" consequence!)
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

    for i, act in enumerate(actions):
        if act[0] == "DirectedDeath":
            # The policy uses the existing underlying item type, with ordered targets.
            src = obs["hand"][act[3]]
            c_num[i, 28:32] = ((RANK_TO_IDX.get(src.get("rank"), -1) + 1) / 13,
                               src.get("key") == "m_glass", src.get("key") == "m_steel",
                               src.get("seal") == "Red")
            act = [act[4], act[1], act[2:4]]
        kind = str(act[0])
        c_kind[i] = ACTION_KIND_TO_ID.get(kind, 0)
        if kind == "ReorderJokers":
            gain, n_swaps = reorder_meta.get(i, (0.0, 0))
            c_obj[i] = PAD_ID
            c_num[i, 0] = 1.0  # is_reorder
            c_num[i, 12] = _clip(gain / 2.0, 0.0, 2.0)  # delta_joker_score_log
            c_num[i, 13] = _clip(n_swaps / 8.0, 0.0, 1.0)
            continue

        card, price = bc_pilot.resolve_card(obs, act)
        if kind == "PickPackCard":
            price = 0.0
        fd = bool(card and card.get("face_down"))
        ck = "" if (not card or fd) else str(card.get("key") or "")
        c_obj[i] = obj_id(ck, face_down=fd)

        st = (card.get("stickers") or {}) if isinstance(card, dict) else {}
        ed = str(card.get("edition") or "").lower() if isinstance(card, dict) else ""
        sell_v = float(_f(card.get("sell_cost"), 0.0)) if isinstance(card, dict) else 0.0

        # Engine-computed public economic consequences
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

        # Engine-computed visible joker scoring consequence for BuyCard / SellCard
        d_j_score_log = 0.0
        if kind in ("BuyCard","PickPackCard") and ck.startswith("j_"):
            sim_j = list(jokers) + [card]
            new_sc = max(1.0, _joker_order_score(sim_j, tuple(range(len(sim_j)))))
            d_j_score_log = math.log(new_sc / cur_j_score)
        elif kind == "SellCard" and act[1] == "jokers" and 0 <= act[2] < len(jokers):
            sim_j = [j for idx_j, j in enumerate(jokers) if idx_j != act[2]]
            new_sc = max(1.0, _joker_order_score(sim_j, tuple(range(len(sim_j))))) if sim_j else 200.0
            d_j_score_log = math.log(new_sc / cur_j_score)

        # Planet / Tarot consequences
        p_hand = PLANET_TO_HAND.get(ck, "")
        p_match = 1.0 if (p_hand and p_hand == top_hand) else 0.0
        t_gain = 0.0
        if kind in ("PickPackCard", "UseConsumable", "BuyAndUse") and len(act) >= 3 and isinstance(act[2], list) and act[2]:
            hand = obs.get("hand") or []
            tidxs = [t for t in act[2] if isinstance(t, int) and 0 <= t < len(hand)]
            if tidxs:
                vals = [_card_value_score(hand[t], obs) for t in tidxs]
                if ck == "c_death" and len(tidxs) == 2:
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

    s_type, s_obj, s_slot, s_num = encode_state_tokens(obs, pre_boss_jokers, phase_code=0)
    return complete({
        "phase": "shop",
        "actions": actions,
        "s_type": s_type,
        "s_obj": s_obj,
        "s_slot": s_slot,
        "s_num": s_num,
        "c_kind": c_kind,
        "c_obj": c_obj,
        "c_num": c_num,
    },obs,raw_legal,free_in_row)


def _enumerate_all_hand_subsets(n: int, forced_idxs: list[int], exact_five: bool) -> list[tuple[int, ...]]:
    """Enumerate the scoring shortlist, spanning all slots of oversized hands."""
    forced_set = set(forced_idxs[:5])
    if len(forced_set) >= 5:
        return [tuple(sorted(forced_set))]
    free = [i for i in range(n) if i not in forced_set]
    # For oversized hands span overlapping windows; manual selection is uncapped.
    if n > 10:
        windows = []
        width = 9 - len(forced_set)
        for start in range(0, len(free), max(1,width-4)):
            windows.append(free[start:start+width])
        windows.append(free[-width:])
    else:
        windows = [free]
    out: list[tuple[int, ...]] = []
    min_k = 5 if exact_five else max(1, len(forced_set))
    max_k = min(5, len(forced_set) + len(free))
    for k in range(min_k, max_k + 1):
        rem_k = k - len(forced_set)
        for window in windows:
            for comb in itertools.combinations(window, rem_k):
                out.append(tuple(sorted(forced_set.union(comb))))
    return list(dict.fromkeys(out)) if len(windows)>1 else out


def build_combat_decision(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    hand_legal: list[list[Any]],
    fast_scorer: Any,
    *,
    reordered_this_hand: bool,
    cons_used_this_hand: int,
    pre_boss_jokers: list[str],
    free_in_row: int = 0,
    max_play: int = 10,
    max_disc: int = 6,
    max_cons: int = 6,
    max_reord: int = 3,
    force_include_action: list[Any] | None = None,
) -> tuple[list[Any] | None, dict[str, Any] | None]:
    """Build unified V2 combat candidates across ALL Antes (1..8) with C++ fast_score consequences.

    No frozen tactics.pt required! Pure public engine consequences + C++ subset scorer.
    Only bypass the policy for a public final-hand finish with no discards.
    """
    obs = public_obs(obs)
    hand = obs.get("hand") or []
    n = len(hand)
    remaining = max(0, DEFAULT_MAX_FREE_MOVES - free_in_row)
    budget = _hand_budget(raw_legal, n, remaining)
    can_disc = can_discard_from_obs(obs, hand_legal)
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

    # Psychic/Eye/Mouth suppress scoring, not the legal action itself.
    subsets = _enumerate_all_hand_subsets(n, forced_idxs, False)
    if not subsets:
        fb = sorted(set(forced_idxs[:5])) or [0]
        return ["PlayHand", fb], None

    scores = _score_subsets_fast(obs, subsets, fast_scorer)
    j_keys = {str(j.get("key") or "") for j in (obs.get("jokers") or []) if isinstance(j, dict) and not j.get("face_down") and not j.get("debuff")}

    growth, disc_growth = growth_subsets(obs,subsets,j_keys,can_disc)
    scored_play = [(0.,0.,sub) if banned else (est,cons,sub)
                   for sub,(est,cons,banned) in zip(subsets,scores)]
    by_sub = {x[2]: x for x in scored_play}
    for sub in growth:
        if sub not in by_sub:
            e,c,_,banned = estimate_play_score(obs,sub)
            by_sub[sub] = (0.,0.,sub) if banned else (e,c,sub)
            scored_play.append(by_sub[sub])
    scored_play.sort(key=lambda x: (x[0], x[1]), reverse=True)
    plans: dict[tuple[int, ...], SwapPlan] = {}
    planner = HandOrder.create(obs, budget)
    if planner is not None:
        # Include scaling/small-hand diversity and the old conservative leader
        # BEFORE pruning. Never auto-fire an unverified, pre-order estimate.
        pool = {x[2]: x for x in scored_play[:max(max_play, 6)]}
        for pred in (lambda s: len(s) == 4, lambda s: len(s) <= 2):
            extra = next((x for x in scored_play[6:] if pred(x[2])), None)
            if extra:
                pool[extra[2]] = extra
        for sub in growth:
            pool[sub] = by_sub[sub]
        old_best = max(scored_play, key=lambda x: x[1])
        pool[old_best[2]] = old_best
        if force_include_action and force_include_action[0] == "PlayHand":
            sub = tuple(sorted(force_include_action[1]))
            if sub not in pool:
                pool[sub] = (0., 0., sub)
        scored_play = []
        for est, _, sub in pool.values():
            ordered = planner.optimize(sub)
            if ordered is None:
                scored_play.append((est, 0., sub))
                continue
            if ordered.plan.left:
                plans[sub] = ordered.plan
            scored_play.append((ordered.estimate, ordered.conservative, sub))
        scored_play.sort(key=lambda x: (x[0], x[1]), reverse=True)
    # "low" bounds chance rolls, not The Hook's random discard choice.
    # Hidden identities also cannot certify a deterministic finishing move.
    if ((boss_key == "bl_hook" and not boss_disabled) or any(c.get("face_down") for c in hand)
            or any(j.get("face_down") for j in obs.get("jokers") or ())):
        scored_play = [(e, 0., sub) for e, _, sub in scored_play]
    max_est = scored_play[0][0]
    _, cons, best = max(scored_play, key=lambda x: (x[1], -len(x[2])))
    # No early exit on farmable rounds. Only auto-finish on the last play
    # with no remaining discard, after a bounded public preview.
    if (cons >= needed and force_include_action is None and hands_left == 1
            and not can_disc and planner is not None):
        if best in plans:
            return ["OrderedPlay", list(best), plans[best]], None
        return ["PlayHand", list(best)], None
    move_plans: dict[int, SwapPlan] = {}
    actions: list[list[Any]] = []
    c_kinds: list[int] = []
    c_objs: list[int] = []
    c_nums: list[np.ndarray] = []
    seen: set[tuple[Any, ...]] = set()

    def _play_feat(sub: tuple[int, ...], est: float, cons: float, rank_idx: int) -> np.ndarray:
        f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
        f[0] = 1.0  # PlayHand
        f[1] = _clip(len(sub) / 5.0, 0.0, 1.0)
        f[2] = _clip(math.log1p(max(0.0, est)) / 15.0, 0.0, 1.5)
        f[3] = _clip(est / max(1.0, max_est), 0.0, 1.0)
        f[4] = _clip(est / needed, 0.0, 2.0)
        f[5] = _clip(cons / needed, 0.0, 2.0)
        f[6] = 1.0 if cons >= needed else 0.0
        f[7] = _clip((est * max(1, hands_left)) / needed, 0.0, 3.0)
        f[8] = 1.0 if rank_idx == 0 else 0.0
        sset = set(sub)
        play_c = [hand[i] for i in sub]
        rem_c = [hand[i] for i in range(n) if i not in sset]
        f[9] = _clip(sum(1 for c in rem_c if c.get("key") == "m_steel") / 4.0, 0.0, 1.5)
        f[10] = _clip(sum(1 for c in play_c if c.get("key") == "m_glass") / 4.0, 0.0, 1.5)
        f[11] = _clip(sum(1 for c in play_c if c.get("seal") == "Red") / 3.0, 0.0, 1.5)
        f[12] = _clip(sum(1 for c in rem_c if c.get("seal") == "Blue") / 2.0, 0.0, 1.5)
        f[13] = _clip(sum(1 for c in rem_c if c.get("key") == "m_gold") / 3.0, 0.0, 1.5)
        f[14] = 1.0 if (rem_c and all((not c.get("face_down")) and c.get("suit") in ("Spades", "Clubs") for c in rem_c)) else 0.0
        f[15] = 1.0 if (len(sub) == 4 and "j_square" in j_keys) else 0.0
        f[16] = _clip(sum(1 for c in play_c if c.get("rank") in ("Jack", "Queen", "King")) / 5.0, 0.0, 1.0)
        f[17] = _clip(sum(1 for c in rem_c if c.get("rank") == "King") / 4.0, 0.0, 1.5)
        f[18] = _clip(sum(1 for c in play_c if c.get("debuff")) / 5.0, 0.0, 1.0)
        f[19] = _clip(sum(1 for c in play_c if c.get("face_down")) / 5.0, 0.0, 1.0)
        # Same-suit count & rank-pair density in played subset
        s_cnts = {}
        r_cnts = {}
        for c in play_c:
            if not c.get("face_down"):
                su = c.get("suit"); rk = c.get("rank")
                if su: s_cnts[su] = s_cnts.get(su, 0) + 1
                if rk: r_cnts[rk] = r_cnts.get(rk, 0) + 1
        f[20] = (max(s_cnts.values()) / 5.0) if s_cnts else 0.0
        f[21] = (max(r_cnts.values()) / 5.0) if r_cnts else 0.0
        f[26] = len(plans[sub].left)/10 if sub in plans else 0.
        return f

    # 1. PlayHand candidates: Top-6 by est_score + diverse scaling/steel/4-card/small-hand subsets up to max_play
    def _add_play(sub: tuple[int, ...], est: float, cons: float, r_idx: int) -> None:
        key = ("PlayHand", sub)
        if key not in seen:
            seen.add(key)
            if sub in plans:
                move_plans[len(actions)] = plans[sub]
            actions.append(["PlayHand", list(sub)])
            c_kinds.append(ACTION_KIND_TO_ID["PlayHand"])
            c_objs.append(PAD_ID)
            c_nums.append(_play_feat(sub, est, cons, r_idx))

    for ri, (est, cons, sub) in enumerate(scored_play[:6]):
        _add_play(sub, est, cons, ri)

    # Diversity: best 4-card (Square), best 1-2 card (High Card/Pair preserving held cards), best Blackboard-preserving
    best_4 = next((x for x in scored_play if len(x[2]) == 4 and ("PlayHand", x[2]) not in seen), None)
    if best_4 is not None and len(actions) < max_play:
        _add_play(best_4[2], best_4[0], best_4[1], 6)
    best_small = next((x for x in scored_play if len(x[2]) <= 2 and ("PlayHand", x[2]) not in seen), None)
    if best_small is not None and len(actions) < max_play:
        _add_play(best_small[2], best_small[0], best_small[1], 7)
    for ri, (est, cons, sub) in enumerate(scored_play[6:], start=6):
        if len(actions) >= max_play:
            break
        _add_play(sub, est, cons, ri)

    # Keep lethal and trigger hands even when they are below the damage cut.
    useful = set(growth)
    if cons >= needed:
        useful.add(best)
    for ri,(e,c,sub) in enumerate(scored_play):
        if sub in useful:
            _add_play(sub,e,c,ri)

    # Ensure expert action is present during pretraining extraction if PlayHand
    if force_include_action is not None and force_include_action[0] == "PlayHand":
        fsub = tuple(sorted(int(i) for i in force_include_action[1]))
        if ("PlayHand", fsub) not in seen:
            override = next((x for x in scored_play if x[2] == fsub), None)
            if override:
                est, cons = override[:2]
            else:
                est, cons, _, _ = estimate_play_score(obs, fsub)
            _add_play(fsub, float(est), float(cons), len(actions))

    # 2. Discard candidates (engine-generated strategic draws: flush draw, rank-pair draw, low-card dump, high-count dump)
    if can_disc:
        forced_set = set(forced_idxs[:5])
        free = [i for i in range(n) if i not in forced_set]
        card_vals = [(_card_value_score(hand[i], obs), i) for i in free]
        low_first = [i for _, i in sorted(card_vals)]

        suit_cnt: dict[str, int] = {}
        rank_cnt: dict[str, int] = {}
        for c in hand:
            if not c.get("face_down"):
                su = c.get("suit"); rk = c.get("rank")
                if su: suit_cnt[su] = suit_cnt.get(su, 0) + 1
                if rk: rank_cnt[rk] = rank_cnt.get(rk, 0) + 1
        top_suit = max(suit_cnt, key=suit_cnt.get) if suit_cnt else ""
        top_rank = max(rank_cnt, key=rank_cnt.get) if rank_cnt else ""

        disc_proposals: list[tuple[str, list[int]]] = []
        # A. Keep top suit (flush fishing)
        if top_suit:
            off_s = [i for i in low_first if hand[i].get("suit") != top_suit]
            if off_s:
                disc_proposals.append(("flush", off_s[: max(0, 5 - len(forced_set))]))
        # B. Keep top rank / paired ranks (Pair/3oak/Full House fishing)
        if top_rank:
            non_r = [i for i in low_first if rank_cnt.get(str(hand[i].get("rank") or ""), 0) < 2]
            if non_r:
                disc_proposals.append(("rank", non_r[: max(0, 5 - len(forced_set))]))
        # C. Keep Steel / Gold / Blue-seal / High cards, dump lowest 5, 4, 3, 2
        for k_dump in (5, 4, 3, 2, 1):
            take = max(0, k_dump - len(forced_set))
            if take > 0 or forced_set:
                disc_proposals.append((f"low{k_dump}", low_first[:take]))
        # D. Keep face cards / Kings (Baron / Photograph / Triboulet fishing)
        non_face = [i for i in low_first if hand[i].get("rank") not in ("Jack", "Queen", "King")]
        if non_face:
            disc_proposals.append(("face", non_face[: max(0, 5 - len(forced_set))]))

        for t in disc_growth:
            disc_proposals.append(("growth", [i for i in t if i not in forced_set]))
        if force_include_action is not None and force_include_action[0] == "Discard":
            disc_proposals.append(("expert", [i for i in force_include_action[1] if i not in forced_set]))

        disc_added = 0
        for tag, pick in disc_proposals:
            if disc_added >= max_disc and tag not in ("expert","growth"):
                continue
            chosen = sorted(list(forced_set) + [i for i in pick if i not in forced_set])[:5]
            if not chosen:
                continue
            key = ("Discard", tuple(chosen))
            if key in seen:
                continue
            seen.add(key)
            sset = set(chosen)
            rem_c = [hand[i] for i in range(n) if i not in sset]
            disc_c = [hand[i] for i in chosen]
            f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
            f[22] = 1.0  # Discard
            f[1] = _clip(len(chosen) / 5.0, 0.0, 1.0)
            f[4] = _clip(max_est / needed, 0.0, 2.0)  # current best play vs needed
            f[9] = _clip(sum(1 for c in rem_c if c.get("key") == "m_steel") / 4.0, 0.0, 1.5)
            f[10] = _clip(sum(1 for c in rem_c if c.get("key") == "m_glass") / 4.0, 0.0, 1.5)
            f[12] = _clip(sum(1 for c in disc_c if c.get("seal") == "Purple") / 2.0, 0.0, 1.5)
            f[23] = 1.0 if tag == "flush" else 0.0
            f[24] = 1.0 if tag == "rank" else 0.0
            f[25] = _clip(sum(_card_value_score(c, obs) for c in rem_c) / max(1.0, len(rem_c) * 2.0), 0.0, 1.5)
            f[26] = _clip(sum(_card_value_score(c, obs) for c in disc_c) / max(1.0, len(disc_c) * 2.0), 0.0, 1.5)
            actions.append(["Discard", chosen])
            c_kinds.append(ACTION_KIND_TO_ID["Discard"])
            c_objs.append(PAD_ID)
            c_nums.append(f)
            disc_added += 1

    # 3. Consumable shortcuts. complete() also exposes every item and target menu.
    if obs.get("consumables"):
        raw_cons = [a for a in raw_legal if a and a[0] == "UseConsumable"]
        cons_list = obs.get("consumables") or []
        c_proposals: list[tuple[float, list[Any], int, np.ndarray]] = []
        for act in raw_cons:
            c_idx = int(act[1]) if len(act) > 1 and isinstance(act[1], int) else -1
            card = cons_list[c_idx] if 0 <= c_idx < len(cons_list) else None
            ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
            prio = COMBAT_CONSUMABLE_PRIORITY.get(ck, 0.35)
            if ck in PLANET_TO_HAND:
                prio = 0.65
            expanded = (
                _safe_tarot_targets(obs, act, ck, budget, max_combos=6 if ck == "c_death" else 3, expert=force_include_action)
                if (len(act) >= 3 and isinstance(act[2], list) and act[2])
                else [list(act)]
            )
            for ti, cand_act in enumerate(expanded):
                ckey = tuple(tuple(v) if isinstance(v, list) else v for v in cand_act)
                if ckey in seen:
                    continue
                seen.add(ckey)
                f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
                f[27] = 1.0  # UseConsumable
                f[28] = prio
                f[29] = 1.0 if ck in ("c_justice", "c_chariot", "c_death", "c_aura", "c_cryptid") else 0.0
                f[30] = 1.0 if ck in PLANET_TO_HAND else 0.0
                if cand_act[0] == "DirectedDeath":
                    _death_features(f, obs, cand_act, 9)
                c_proposals.append((prio - 0.05 * ti, cand_act, obj_id(ck), f))
        c_proposals.sort(key=lambda x: x[0], reverse=True)
        for ci, (_, cand_act, cid, f) in enumerate(c_proposals):
            if ci >= max_cons and cand_act != force_include_action:
                continue
            actions.append(cand_act)
            c_kinds.append(ACTION_KIND_TO_ID["UseConsumable"])
            c_objs.append(cid)
            c_nums.append(f)

    # 4. Damage-ranked shortcuts, in addition to all legal adjacent moves.
    jokers = obs.get("jokers") or []
    if (remaining and not reordered_this_hand and len(jokers) >= 2
            and any(a[0] == "SwapJokersLeft" for a in raw_legal)
            and any(not j.get("face_down") for j in jokers)):
        for perm, gain, n_swaps in topk_joker_reorders(obs, k=max_reord, max_swaps=min(6, remaining)):
            f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
            f[31] = 1.0  # ReorderJokers
            f[12] = _clip(gain / 2.0, 0.0, 2.0)
            f[13] = _clip(n_swaps / 6.0, 0.0, 1.0)
            actions.append(["ReorderJokers", list(perm)])
            c_kinds.append(ACTION_KIND_TO_ID["ReorderJokers"])
            c_objs.append(PAD_ID)
            c_nums.append(f)

    s_type, s_obj, s_slot, s_num = encode_state_tokens(obs, pre_boss_jokers, phase_code=1, max_est_score=max_est)
    return None, complete({
        "phase": "combat",
        "move_plans": move_plans,
        "physical_scores": by_sub,  # worker-local, never sent to the GPU
        "physical_top": max(v[0] for v in by_sub.values()),
        "actions": actions,
        "s_type": s_type,
        "s_obj": s_obj,
        "s_slot": s_slot,
        "s_num": s_num,
        "c_kind": np.asarray(c_kinds, dtype=np.int64),
        "c_obj": np.asarray(c_objs, dtype=np.int64),
        "c_num": np.stack(c_nums, axis=0).astype(np.float32),
    },obs,raw_legal,free_in_row,planner.game if planner else None)


def build_blind_select_decision(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    *,
    pre_boss_jokers: list[str],
    free_in_row: int = 0,
) -> tuple[list[Any] | None, dict[str, Any] | None]:
    """Both inter-round screens have legal inventory and positioning actions."""
    obs = public_obs(obs)
    cash = obs["phase"] == "round_eval"
    phase = "round_eval" if cash else "blind_select"
    board = obs.get("blinds") or {}
    current = board.get(obs["game"].get("blind_on_deck")) or {}
    actions = [a for a in raw_legal if a[0] not in FREE_ACTION_KINDS]
    if len(raw_legal) == 1 and actions:
        return actions[0], None
    n = len(actions)
    c_num = np.zeros((n,CAND_NUM_DIM),dtype=np.float32)
    c_obj = np.zeros(n,dtype=np.int64)
    for i,a in enumerate(actions):
        kind = a[0]
        card,_ = bc_pilot.resolve_card(obs,a)
        if kind == "SelectBlind":
            c_num[i,0] = 1
            c_obj[i] = obj_id(current.get("key"))
        elif kind == "SkipBlind":
            tag = current.get("tag")
            c_num[i,1:4] = (1, tag in ("tag_investment","tag_negative","tag_rare","tag_voucher",
                                        "tag_polychrome","tag_holo"), hand_id(current.get("orbital_hand")))
            c_obj[i] = obj_id(tag)
        elif kind == "RerollBoss":
            c_obj[i] = obj_id((board.get("Boss") or {}).get("key"))
            c_num[i,4:6] = (10/15, "v_retcon" in (obs.get("vouchers") or ()))
        elif card:
            c_obj[i] = obj_id(card.get("key"),face_down=bool(card.get("face_down")))
    st, so, ss, sn = encode_state_tokens(obs,pre_boss_jokers,phase_code=3 if cash else 2)
    return None, complete({
        "phase":phase, "actions":actions, "s_type":st,"s_obj":so,"s_slot":ss,"s_num":sn,
        "c_kind":np.asarray([ACTION_KIND_TO_ID[a[0]] for a in actions],dtype=np.int64),
        "c_obj":c_obj,"c_num":c_num,
    },obs,raw_legal,free_in_row)
