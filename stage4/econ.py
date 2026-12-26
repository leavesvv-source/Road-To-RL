"""Economy feature block for Stage 4 Blue Deck Gold Stake 2x2 ablation.

Exposes:
    STATE_DIM: int (extra state feature dimensions only)
    CAND_DIM: int (extra candidate feature dimensions only)
    features(obs, actions) -> (state_extra, cand_extra) float32 arrays

Uses strictly public player_view fields. Never reads seed, id, face-down card
identities, or future deck order. Does not encode hand levels, deck stats, or
tactical combat synergies.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from bc_pilot import resolve_card

# Fixed binary vocabulary of all 32 Jackdaw 1.3.0 vouchers (canonical order).
VOUCHER_VOCAB: tuple[str, ...] = (
    "v_overstock_norm",
    "v_overstock_plus",
    "v_clearance_sale",
    "v_liquidation",
    "v_hone",
    "v_glow_up",
    "v_reroll_surplus",
    "v_reroll_glut",
    "v_crystal_ball",
    "v_omen_globe",
    "v_telescope",
    "v_observatory",
    "v_grabber",
    "v_nacho_tong",
    "v_wasteful",
    "v_recyclomancy",
    "v_tarot_merchant",
    "v_tarot_tycoon",
    "v_planet_merchant",
    "v_planet_tycoon",
    "v_seed_money",
    "v_money_tree",
    "v_blank",
    "v_antimatter",
    "v_magic_trick",
    "v_illusion",
    "v_hieroglyph",
    "v_petroglyph",
    "v_directors_cut",
    "v_retcon",
    "v_paint_brush",
    "v_palette",
)
VOUCHER_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(VOUCHER_VOCAB)}

ECON_JOKERS: frozenset[str] = frozenset({
    "j_golden",
    "j_cloud_9",
    "j_rocket",
    "j_to_the_moon",
    "j_credit_card",
    "j_chaos",
    "j_egg",
    "j_gift",
    "j_delayed_grat",
    "j_business",
    "j_faceless",
    "j_todo_list",
    "j_midas_mask",
    "j_reserved_parking",
    "j_mail",
    "j_trading",
    "j_rough_gem",
    "j_matador",
    "j_satellite",
    "j_ticket",
    "j_diet_cola",
    "j_riff_raff",
    "j_bull",
    "j_bootstraps",
})
ECON_VOUCHERS: frozenset[str] = frozenset({
    "v_clearance_sale",
    "v_liquidation",
    "v_reroll_surplus",
    "v_reroll_glut",
    "v_seed_money",
    "v_money_tree",
})
ECON_CONSUMABLES: frozenset[str] = frozenset({
    "c_hermit",
    "c_temperance",
    "c_devil",
    "c_immolate",
})

PURCHASE_ACTIONS: frozenset[str] = frozenset({
    "BuyCard",
    "BuyAndUse",
    "RedeemVoucher",
    "OpenBooster",
    "Reroll",
})

MAX_SLOTS = 5
SLOT_DIM = 6
CORE_DIM = 18
STATE_DIM = CORE_DIM + MAX_SLOTS * SLOT_DIM + len(VOUCHER_VOCAB)  # 18 + 30 + 32 = 80
CAND_DIM = 16


def _f(v: Any, default: float = 0.0) -> float:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else default
    return default


def _clip(x: float, lo: float, hi: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return lo if x < lo else (hi if x > hi else x)


def _interest_brackets(money: float, cap: float) -> float:
    if cap <= 0.0 or money < 5.0:
        return 0.0
    return float(math.floor(min(money, cap) / 5.0))


def _approx_interest(money: float, cap: float, per_bracket: float) -> float:
    return _interest_brackets(money, cap) * max(0.0, per_bracket)


def _rem_to_next_bracket(money: float, cap: float) -> float:
    if cap <= 0.0 or money >= cap:
        return 0.0
    if money < 0.0:
        return min(25.0, 5.0 - money)
    rem = 5.0 - (money % 5.0)
    return 5.0 if rem <= 1e-9 else rem


def _extract_owned_vouchers(obs: dict[str, Any]) -> set[str]:
    raw = obs.get("vouchers")
    owned: set[str] = set()
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v and isinstance(k, str):
                owned.add(k)
    elif isinstance(raw, (list, tuple, set)):
        for item in raw:
            if isinstance(item, str):
                owned.add(item)
            elif isinstance(item, dict):
                k = item.get("key")
                if isinstance(k, str):
                    owned.add(k)
    return owned


def _is_sellable(card: dict[str, Any]) -> bool:
    if "sellable" in card and isinstance(card["sellable"], bool):
        return card["sellable"]
    st = card.get("stickers") or {}
    return not bool(st.get("eternal"))


def _visible_key(card: dict[str, Any] | None) -> str:
    if not isinstance(card, dict) or card.get("face_down"):
        return ""
    k = card.get("key")
    return str(k) if isinstance(k, str) else ""


def features(obs: dict[str, Any], actions: list[list[Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute economy-only extra state and candidate features from public obs."""
    g = obs.get("game") or {}
    jokers = obs.get("jokers") or []
    consumables = obs.get("consumables") or []

    dollars = _f(g.get("dollars"), 0.0)
    bankrupt_at = _f(g.get("bankrupt_at"), 0.0)
    interest_cap = max(0.0, _f(g.get("interest_cap"), 25.0))
    interest_amount = max(0.0, _f(g.get("interest_amount"), 1.0))
    rental_rate = max(0.0, _f(g.get("rental_rate"), 3.0))
    discount_pct = max(0.0, _f(g.get("discount_percent"), 0.0))

    # Count visible active economy jokers & rental exposure across all owned jokers.
    rental_count = 0
    sellable_jokers = 0
    total_sellable_value = 0.0
    econ_joker_count = 0
    to_the_moon_count = 0
    credit_card_count = 0

    for j in jokers:
        if not isinstance(j, dict):
            continue
        st = j.get("stickers") or {}
        if st.get("rental"):
            rental_count += 1
        sellable = _is_sellable(j)
        if sellable:
            sellable_jokers += 1
            total_sellable_value += max(0.0, _f(j.get("sell_cost"), 0.0))
        vk = _visible_key(j)
        if vk and not j.get("debuff"):
            if vk in ECON_JOKERS:
                econ_joker_count += 1
            if vk == "j_to_the_moon":
                to_the_moon_count += 1
            if vk == "j_credit_card":
                credit_card_count += 1

    for c in consumables:
        if isinstance(c, dict) and _is_sellable(c):
            total_sellable_value += max(0.0, _f(c.get("sell_cost"), 0.0))

    # Approximate effective per-$5 interest payout (game.interest_amount + active To the Moon).
    eff_interest_amt = interest_amount + float(to_the_moon_count)
    max_brackets = math.floor(interest_cap / 5.0) if interest_cap > 0.0 else 0
    cur_brackets = _interest_brackets(dollars, interest_cap)
    cur_interest = _approx_interest(dollars, interest_cap, eff_interest_amt)
    rem_next = _rem_to_next_bracket(dollars, interest_cap)

    rental_exposure = float(rental_count) * rental_rate
    after_rent_dollars = dollars - rental_exposure
    after_rent_interest = _approx_interest(after_rent_dollars, interest_cap, eff_interest_amt)
    rent_interest_drop = max(0.0, cur_interest - after_rent_interest)

    s = np.zeros(STATE_DIM, dtype=np.float32)
    s[0] = _clip(dollars / 50.0, -1.0, 4.0)
    s[1] = _clip(interest_cap / 100.0, 0.0, 2.0)
    s[2] = _clip(eff_interest_amt / 5.0, 0.0, 2.0)
    s[3] = _clip(cur_brackets / 20.0, 0.0, 2.0)
    s[4] = _clip(cur_interest / 20.0, 0.0, 3.0)
    s[5] = 1.0 if (max_brackets > 0 and cur_brackets >= max_brackets) else 0.0
    s[6] = _clip(rem_next / 5.0, 0.0, 2.0)
    s[7] = _clip((dollars - bankrupt_at) / 50.0, -1.0, 4.0)
    s[8] = _clip(rental_exposure / 15.0, 0.0, 2.0)
    s[9] = _clip(after_rent_dollars / 50.0, -1.0, 4.0)
    s[10] = _clip(after_rent_interest / 20.0, 0.0, 3.0)
    s[11] = _clip(rent_interest_drop / 10.0, 0.0, 2.0)
    s[12] = 1.0 if after_rent_dollars < bankrupt_at else 0.0
    s[13] = _clip(discount_pct / 100.0, 0.0, 1.0)
    s[14] = _clip(total_sellable_value / 30.0, 0.0, 3.0)
    s[15] = _clip(float(econ_joker_count) / 5.0, 0.0, 2.0)
    s[16] = _clip(float(to_the_moon_count) / 3.0, 0.0, 2.0)
    s[17] = _clip(float(sellable_jokers) / 5.0, 0.0, 2.0)

    # Per-slot joker sticker/economy state (5 slots x 6 dims = 30 dims).
    slot_base = CORE_DIM
    for idx in range(min(MAX_SLOTS, len(jokers))):
        j = jokers[idx]
        if not isinstance(j, dict):
            continue
        st = j.get("stickers") or {}
        off = slot_base + idx * SLOT_DIM
        eternal = bool(st.get("eternal"))
        rental = bool(st.get("rental"))
        perishable = bool(st.get("perishable"))
        pt = st.get("perish_tally")
        perish_rem = _clip(_f(pt, 0.0) / 5.0, 0.0, 1.0) if (perishable and pt is not None) else 0.0
        sellable = _is_sellable(j)
        debuff = bool(j.get("debuff"))
        sell_cost = max(0.0, _f(j.get("sell_cost"), 0.0)) if sellable else 0.0
        s[off + 0] = 1.0 if eternal else 0.0
        s[off + 1] = 1.0 if rental else 0.0
        s[off + 2] = perish_rem
        s[off + 3] = 1.0 if sellable else 0.0
        s[off + 4] = 1.0 if debuff else 0.0
        s[off + 5] = _clip(sell_cost / 10.0, 0.0, 3.0)

    # Fixed binary vocabulary of owned vouchers (32 dims).
    v_base = CORE_DIM + MAX_SLOTS * SLOT_DIM
    for vk in _extract_owned_vouchers(obs):
        vi = VOUCHER_TO_IDX.get(vk)
        if vi is not None:
            s[v_base + vi] = 1.0

    # Per-action candidate economy features (approximate immediate & next-rent effects).
    n_act = len(actions)
    c_out = np.zeros((n_act, CAND_DIM), dtype=np.float32)
    for i, act in enumerate(actions):
        if not act:
            continue
        kind = str(act[0])
        card, resolved_price = resolve_card(obs, act)
        vk = _visible_key(card)
        st = (card.get("stickers") or {}) if isinstance(card, dict) else {}

        # Avoid double discount (card['cost'] is already discounted) and never treat
        # PickPackCard as a purchase.
        if kind in PURCHASE_ACTIONS:
            imm_cost = max(0.0, _f(resolved_price, 0.0))
            imm_gain = 0.0
        elif kind == "SellCard":
            imm_cost = 0.0
            imm_gain = max(0.0, _f(card.get("sell_cost"), 0.0)) if isinstance(card, dict) else 0.0
        else:
            imm_cost = 0.0
            imm_gain = 0.0

        # Approximate next rental exposure delta when acquiring/selling a rental joker.
        delta_rental = 0.0
        if kind in ("BuyCard", "PickPackCard") and isinstance(card, dict):
            is_joker_card = vk.startswith("j_") or (kind == "BuyCard" and not vk.startswith(("c_", "p_", "v_")))
            if is_joker_card and bool(st.get("rental")):
                delta_rental = rental_rate
        elif kind == "SellCard" and len(act) >= 2 and act[1] == "jokers" and bool(st.get("rental")):
            delta_rental = -rental_rate

        # Approximate interest cap / payout / bankruptcy threshold changes for known econ items.
        next_cap = interest_cap
        next_amt = eff_interest_amt
        next_bankrupt = bankrupt_at
        if kind == "RedeemVoucher":
            if vk == "v_seed_money":
                next_cap = max(next_cap, 50.0)
            elif vk == "v_money_tree":
                next_cap = max(next_cap, 100.0)
        elif kind in ("BuyCard", "PickPackCard"):
            if vk == "j_to_the_moon" and not bool(card.get("debuff") if isinstance(card, dict) else False):
                next_amt += 1.0
            elif vk == "j_credit_card" and not bool(card.get("debuff") if isinstance(card, dict) else False):
                next_bankrupt = min(next_bankrupt, -20.0)
        elif kind == "SellCard" and len(act) >= 2 and act[1] == "jokers":
            if vk == "j_to_the_moon" and not bool(card.get("debuff") if isinstance(card, dict) else False):
                next_amt = max(interest_amount, next_amt - 1.0)
            elif vk == "j_credit_card" and credit_card_count <= 1 and bankrupt_at < 0.0:
                next_bankrupt = 0.0

        post_dollars = dollars - imm_cost + imm_gain
        post_rental = max(0.0, rental_exposure + delta_rental)
        post_after_rent = post_dollars - post_rental

        post_interest = _approx_interest(post_dollars, next_cap, next_amt)
        post_after_rent_interest = _approx_interest(post_after_rent, next_cap, next_amt)
        delta_interest = post_interest - cur_interest
        delta_after_rent_interest = post_after_rent_interest - after_rent_interest

        resale_val = 0.0
        if kind in ("BuyCard", "PickPackCard") and isinstance(card, dict) and not card.get("face_down"):
            if not bool(st.get("eternal")):
                resale_val = max(0.0, _f(card.get("sell_cost"), 0.0))

        is_econ_item = (
            vk in ECON_JOKERS
            or (kind == "RedeemVoucher" and vk in ECON_VOUCHERS)
            or vk in ECON_CONSUMABLES
        )

        c_out[i, 0] = _clip(imm_cost / 20.0, 0.0, 3.0)
        c_out[i, 1] = _clip(imm_gain / 20.0, 0.0, 3.0)
        c_out[i, 2] = _clip((imm_gain - imm_cost) / 20.0, -3.0, 3.0)
        c_out[i, 3] = _clip(post_dollars / 50.0, -1.0, 4.0)
        c_out[i, 4] = _clip(delta_rental / 6.0, -1.0, 1.0)
        c_out[i, 5] = _clip(post_rental / 15.0, 0.0, 2.0)
        c_out[i, 6] = _clip(post_after_rent / 50.0, -1.0, 4.0)
        c_out[i, 7] = _clip(delta_interest / 10.0, -2.0, 2.0)
        c_out[i, 8] = _clip(delta_after_rent_interest / 10.0, -2.0, 2.0)
        c_out[i, 9] = 1.0 if delta_interest < -1e-6 else 0.0
        c_out[i, 10] = 1.0 if delta_after_rent_interest < -1e-6 else 0.0
        c_out[i, 11] = 1.0 if post_dollars < next_bankrupt else 0.0
        c_out[i, 12] = 1.0 if post_after_rent < next_bankrupt else 0.0
        c_out[i, 13] = 1.0 if (next_cap > 0.0 and post_dollars >= next_cap) else 0.0
        c_out[i, 14] = _clip(resale_val / 10.0, 0.0, 3.0)
        c_out[i, 15] = 1.0 if is_econ_item else 0.0

    return s, c_out
