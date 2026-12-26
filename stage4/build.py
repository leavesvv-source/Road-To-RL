"""Build / deck-synergy feature block for Stage 4 Blue Deck Gold Stake 2x2 ablation.

Exposes:
    STATE_DIM: int (extra state feature dimensions only)
    CAND_DIM: int (extra candidate feature dimensions only)
    features(obs, actions) -> (state_extra, cand_extra) float32 arrays

Uses strictly public player_view fields. Completely invariant to public deck
card ordering. Never reads seed, id, face-down identities, held vouchers,
rent/cash/interest, discount, or sticker states other than active/debuff.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from bc_pilot import resolve_card

HAND_TYPES: tuple[str, ...] = (
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
)
HAND_TO_IDX: dict[str, int] = {h: i for i, h in enumerate(HAND_TYPES)}

RANKS: tuple[str, ...] = (
    "2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace",
)
RANK_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(RANKS)}
FACE_RANKS: frozenset[str] = frozenset({"Jack", "Queen", "King"})
EVEN_RANKS: frozenset[str] = frozenset({"2", "4", "6", "8", "10"})
ODD_RANKS: frozenset[str] = frozenset({"3", "5", "7", "9", "Ace"})
FIB_RANKS: frozenset[str] = frozenset({"Ace", "2", "3", "5", "8"})
HACK_RANKS: frozenset[str] = frozenset({"2", "3", "4", "5"})

SUITS: tuple[str, ...] = ("Spades", "Hearts", "Diamonds", "Clubs")
SUIT_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SUITS)}

ENHANCEMENTS: tuple[str, ...] = (
    "m_bonus", "m_mult", "m_wild", "m_glass",
    "m_steel", "m_stone", "m_gold", "m_lucky",
)
ENH_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(ENHANCEMENTS)}

PLANET_TO_HAND: dict[str, str] = {
    "c_pluto": "High Card",
    "c_mercury": "Pair",
    "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind",
    "c_saturn": "Straight",
    "c_jupiter": "Flush",
    "c_earth": "Full House",
    "c_mars": "Four of a Kind",
    "c_neptune": "Straight Flush",
    "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House",
    "c_eris": "Flush Five",
}

# Which poker hands contain a given required sub-hand (e.g. Full House contains Pair).
HAND_CONTAINS: dict[str, frozenset[str]] = {
    "Pair": frozenset({"Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five"}),
    "Two Pair": frozenset({"Two Pair", "Full House", "Flush House"}),
    "Three of a Kind": frozenset({"Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five"}),
    "Straight": frozenset({"Straight", "Straight Flush"}),
    "Flush": frozenset({"Flush", "Straight Flush", "Flush House", "Flush Five"}),
    "Four of a Kind": frozenset({"Four of a Kind", "Five of a Kind", "Flush Five"}),
}

# Conditional poker-hand synergy jokers -> target hand type.
JOKER_HAND_SYNERGY: dict[str, str] = {
    "j_jolly": "Pair",
    "j_sly": "Pair",
    "j_duo": "Pair",
    "j_mad": "Two Pair",
    "j_clever": "Two Pair",
    "j_trousers": "Two Pair",
    "j_zany": "Three of a Kind",
    "j_wily": "Three of a Kind",
    "j_trio": "Three of a Kind",
    "j_crazy": "Straight",
    "j_devious": "Straight",
    "j_order": "Straight",
    "j_runner": "Straight",
    "j_shortcut": "Straight",
    "j_droll": "Flush",
    "j_crafty": "Flush",
    "j_tribe": "Flush",
    "j_smeared": "Flush",
    "j_four_fingers": "Flush",
    "j_family": "Four of a Kind",
    "j_superposition": "Straight",
    "j_seance": "Straight Flush",
}

# Suit-focused jokers -> suit name or "black"/"all".
JOKER_SUIT_SYNERGY: dict[str, str] = {
    "j_wrathful_joker": "Spades",
    "j_arrowhead": "Spades",
    "j_lusty_joker": "Hearts",
    "j_bloodstone": "Hearts",
    "j_greedy_joker": "Diamonds",
    "j_rough_gem": "Diamonds",
    "j_gluttenous_joker": "Clubs",
    "j_onyx_agate": "Clubs",
    "j_blackboard": "black",
    "j_flower_pot": "all",
    "j_ancient": "all",
    "j_castle": "all",
    "j_seeing_double": "Clubs",
}

# Rank / face / enhancement synergy jokers -> rank-group tag.
JOKER_RANK_SYNERGY: dict[str, str] = {
    "j_baron": "king",
    "j_shoot_the_moon": "queen",
    "j_triboulet": "kq",
    "j_photograph": "face",
    "j_scary_face": "face",
    "j_smiley": "face",
    "j_sock_and_buskin": "face",
    "j_pareidolia": "face",
    "j_business": "face",
    "j_faceless": "face",
    "j_reserved_parking": "face",
    "j_midas_mask": "face",
    "j_even_steven": "even",
    "j_odd_todd": "odd",
    "j_scholar": "ace",
    "j_walkie_talkie": "10_4",
    "j_fibonacci": "fib",
    "j_hack": "hack",
    "j_wee": "2",
    "j_raised_fist": "rank",
    "j_steel_joker": "steel",
    "j_glass": "glass",
    "j_lucky_cat": "lucky",
    "j_stone": "stone",
    "j_mime": "steel",
    "j_hanging_chad": "face",
}

SCALING_JOKERS: frozenset[str] = frozenset({
    "j_green_joker",
    "j_ride_the_bus",
    "j_supernova",
    "j_trousers",
    "j_square",
    "j_runner",
    "j_wee",
    "j_castle",
    "j_constellation",
    "j_hologram",
    "j_vampire",
    "j_lucky_cat",
    "j_glass",
    "j_steel_joker",
    "j_madness",
    "j_campfire",
    "j_obelisk",
    "j_yorick",
    "j_canio",
    "j_red_card",
    "j_flash",
    "j_ceremonial",
    "j_fortune_teller",
    "j_throwback",
    "j_hit_the_road",
    "j_drivers_license",
    "j_hiker",
})

RULE_BENDER_JOKERS: frozenset[str] = frozenset({
    "j_four_fingers",
    "j_shortcut",
    "j_smeared",
    "j_splash",
    "j_pareidolia",
    "j_hanging_chad",
    "j_mime",
    "j_sock_and_buskin",
    "j_blueprint",
    "j_brainstorm",
})

# Static fallback hints for jokers whose dynamic ability fields stay 0/1 in shop display.
KNOWN_XMULT_JOKERS: dict[str, float] = {
    "j_duo": 2.0,
    "j_trio": 3.0,
    "j_family": 4.0,
    "j_order": 3.0,
    "j_tribe": 2.0,
    "j_cavendish": 3.0,
    "j_card_sharp": 3.0,
    "j_blackboard": 3.0,
    "j_photograph": 2.0,
    "j_baron": 1.5,
    "j_triboulet": 2.0,
    "j_acrobat": 3.0,
    "j_flower_pot": 3.0,
    "j_seeing_double": 2.0,
    "j_drivers_license": 3.0,
    "j_baseball": 1.5,
    "j_bloodstone": 1.5,
    "j_ancient": 1.5,
    "j_idol": 2.0,
    "j_ramen": 2.0,
    "j_constellation": 1.2,
    "j_hologram": 1.25,
    "j_vampire": 1.2,
    "j_lucky_cat": 1.25,
    "j_glass": 1.5,
    "j_steel_joker": 1.2,
    "j_madness": 1.5,
    "j_campfire": 1.25,
    "j_obelisk": 1.2,
    "j_yorick": 2.0,
    "j_canio": 2.0,
    "j_stencil": 2.0,
    "j_throwback": 1.25,
    "j_blueprint": 2.0,
    "j_brainstorm": 2.0,
}

KNOWN_ADDMULT_JOKERS: dict[str, float] = {
    "j_joker": 4.0,
    "j_gros_michel": 15.0,
    "j_jolly": 8.0,
    "j_zany": 12.0,
    "j_mad": 10.0,
    "j_crazy": 12.0,
    "j_droll": 10.0,
    "j_half": 20.0,
    "j_mystic_summit": 15.0,
    "j_abstract": 12.0,
    "j_fibonacci": 8.0,
    "j_even_steven": 4.0,
    "j_smiley": 5.0,
    "j_lusty_joker": 3.0,
    "j_greedy_joker": 3.0,
    "j_wrathful_joker": 3.0,
    "j_gluttenous_joker": 3.0,
    "j_onyx_agate": 7.0,
    "j_shoot_the_moon": 13.0,
    "j_raised_fist": 10.0,
    "j_misprint": 11.0,
    "j_popcorn": 20.0,
    "j_swashbuckler": 10.0,
    "j_green_joker": 4.0,
    "j_ride_the_bus": 4.0,
    "j_supernova": 5.0,
    "j_trousers": 4.0,
    "j_red_card": 6.0,
    "j_flash": 4.0,
    "j_fortune_teller": 4.0,
    "j_ceremonial": 8.0,
    "j_erosion": 8.0,
    "j_bootstraps": 6.0,
}

KNOWN_CHIPS_JOKERS: dict[str, float] = {
    "j_stuntman": 250.0,
    "j_sly": 50.0,
    "j_wily": 100.0,
    "j_clever": 80.0,
    "j_devious": 100.0,
    "j_crafty": 80.0,
    "j_banner": 60.0,
    "j_ice_cream": 100.0,
    "j_blue_joker": 100.0,
    "j_scary_face": 30.0,
    "j_odd_todd": 31.0,
    "j_arrowhead": 50.0,
    "j_scholar": 20.0,
    "j_walkie_talkie": 10.0,
    "j_square": 16.0,
    "j_runner": 15.0,
    "j_wee": 16.0,
    "j_castle": 15.0,
    "j_bull": 40.0,
    "j_stone": 25.0,
}

BUILD_VOUCHERS: frozenset[str] = frozenset({
    "v_telescope",
    "v_observatory",
    "v_planet_merchant",
    "v_planet_tycoon",
    "v_tarot_merchant",
    "v_tarot_tycoon",
    "v_grabber",
    "v_nacho_tong",
    "v_wasteful",
    "v_recyclomancy",
    "v_paint_brush",
    "v_palette",
    "v_antimatter",
    "v_hone",
    "v_glow_up",
    "v_crystal_ball",
    "v_omen_globe",
    "v_magic_trick",
    "v_illusion",
    "v_directors_cut",
    "v_retcon",
    "v_overstock_norm",
    "v_overstock_plus",
})

BUILD_CONSUMABLES: frozenset[str] = frozenset({
    "c_death",
    "c_hanged_man",
    "c_strength",
    "c_empress",
    "c_heirophant",
    "c_hierophant",
    "c_chariot",
    "c_justice",
    "c_tower",
    "c_magician",
    "c_sun",
    "c_moon",
    "c_star",
    "c_world",
    "c_lovers",
    "c_wheel_of_fortune",
    "c_black_hole",
    "c_soul",
    "c_familiar",
    "c_grim",
    "c_incantation",
    "c_talisman",
    "c_aura",
    "c_wraith",
    "c_sigil",
    "c_ouija",
    "c_ectoplasm",
    "c_ankh",
    "c_deja_vu",
    "c_hex",
    "c_trance",
    "c_medium",
    "c_cryptid",
})

MAX_SLOTS = 5
SLOT_DIM = 6
HAND_BLOCK_DIM = len(HAND_TYPES) * 4  # 48
DECK_BLOCK_DIM = 13 + 4 + 8 + 5       # 30
GLOBAL_BLOCK_DIM = 11
STATE_DIM = HAND_BLOCK_DIM + DECK_BLOCK_DIM + MAX_SLOTS * SLOT_DIM + GLOBAL_BLOCK_DIM  # 119
CAND_DIM = 18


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


def _visible_key(card: dict[str, Any] | None) -> str:
    if not isinstance(card, dict) or card.get("face_down"):
        return ""
    k = card.get("key")
    return str(k) if isinstance(k, str) else ""


def _joker_powers(card: dict[str, Any], *, active_only: bool = True) -> tuple[float, float, float, float]:
    """Estimate (chips, add_mult, x_mult, scaling_progress) for a visible joker."""
    if not isinstance(card, dict) or card.get("face_down"):
        return 0.0, 0.0, 1.0, 0.0
    if active_only and card.get("debuff"):
        return 0.0, 0.0, 1.0, 0.0
    vk = _visible_key(card)
    ab = card.get("ability") or {}
    extra = ab.get("extra")

    chips = max(0.0, _f(ab.get("t_chips")) + _f(ab.get("bonus")))
    add_mult = max(0.0, _f(ab.get("mult")) + _f(ab.get("t_mult")) + _f(ab.get("h_mult")))
    x_mult = max(1.0, _f(ab.get("x_mult"), 1.0), _f(ab.get("h_x_mult"), 1.0))

    scaling = 0.0
    if isinstance(extra, dict):
        chips = max(chips, _f(extra.get("chips"), 0.0))
        add_mult = max(add_mult, _f(extra.get("mult"), 0.0))
        x_mult = max(x_mult, _f(extra.get("Xmult"), 1.0), _f(extra.get("x_mult"), 1.0))
    elif isinstance(extra, (int, float)) and not isinstance(extra, bool) and math.isfinite(extra):
        if vk in ("j_square", "j_runner", "j_wee", "j_castle", "j_ice_cream", "j_blue_joker"):
            chips = max(chips, float(extra))
        elif vk in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_popcorn", "j_red_card", "j_flash"):
            add_mult = max(add_mult, float(extra))
        elif vk in ("j_constellation", "j_hologram", "j_vampire", "j_lucky_cat", "j_glass", "j_madness", "j_campfire", "j_obelisk", "j_yorick", "j_canio", "j_ramen"):
            x_mult = max(x_mult, float(extra))

    ed = str(card.get("edition") or "").lower()
    if ed == "foil":
        chips += 50.0
    elif ed == "holo":
        add_mult += 10.0
    elif ed == "polychrome":
        x_mult = max(1.0, x_mult) * 1.5

    # Fallback static hints if dynamic ability fields are neutral (common for shop candidates).
    if chips <= 0.0 and vk in KNOWN_CHIPS_JOKERS:
        chips = KNOWN_CHIPS_JOKERS[vk]
    if add_mult <= 0.0 and vk in KNOWN_ADDMULT_JOKERS:
        add_mult = KNOWN_ADDMULT_JOKERS[vk]
    if x_mult <= 1.0 and vk in KNOWN_XMULT_JOKERS:
        x_mult = KNOWN_XMULT_JOKERS[vk]

    if vk in SCALING_JOKERS:
        # Measure observed scaling progress from live ability fields.
        live_mult = _f(ab.get("mult"), 0.0)
        live_x = max(_f(ab.get("x_mult"), 1.0), _f(extra.get("Xmult"), 1.0) if isinstance(extra, dict) else 1.0)
        live_chips = _f(extra.get("chips"), 0.0) if isinstance(extra, dict) else (
            float(extra) if (isinstance(extra, (int, float)) and not isinstance(extra, bool) and vk in ("j_square", "j_runner", "j_wee", "j_castle")) else 0.0
        )
        scaling = _clip(
            max(
                live_mult / 20.0,
                max(0.0, live_x - 1.0) / 2.0,
                live_chips / 100.0,
            ),
            0.0,
            2.0,
        )

    return chips, add_mult, x_mult, scaling


def _rank_group_share(tag: str, rank_shares: np.ndarray, enh_shares: np.ndarray, has_pareidolia: bool) -> float:
    if tag == "face":
        return 1.0 if has_pareidolia else float(rank_shares[9] + rank_shares[10] + rank_shares[11])
    if tag == "king":
        return float(rank_shares[11])
    if tag == "queen":
        return float(rank_shares[10])
    if tag == "kq":
        return float(rank_shares[10] + rank_shares[11])
    if tag == "ace":
        return float(rank_shares[12])
    if tag == "2":
        return float(rank_shares[0])
    if tag == "10_4":
        return float(rank_shares[2] + rank_shares[8])
    if tag == "even":
        return float(rank_shares[0] + rank_shares[2] + rank_shares[4] + rank_shares[6] + rank_shares[8])
    if tag == "odd":
        return float(rank_shares[1] + rank_shares[3] + rank_shares[5] + rank_shares[7] + rank_shares[12])
    if tag == "fib":
        return float(rank_shares[12] + rank_shares[0] + rank_shares[1] + rank_shares[3] + rank_shares[6])
    if tag == "hack":
        return float(rank_shares[0] + rank_shares[1] + rank_shares[2] + rank_shares[3])
    if tag == "steel":
        return float(enh_shares[ENH_TO_IDX["m_steel"]])
    if tag == "glass":
        return float(enh_shares[ENH_TO_IDX["m_glass"]])
    if tag == "lucky":
        return float(enh_shares[ENH_TO_IDX["m_lucky"]])
    if tag == "stone":
        return float(enh_shares[ENH_TO_IDX["m_stone"]])
    return float(rank_shares.max()) if rank_shares.size else 0.0


def _suit_tag_share(tag: str, suit_shares: np.ndarray, has_smeared: bool) -> float:
    if tag == "black":
        return float(min(1.0, suit_shares[0] + suit_shares[3]))
    if tag == "all":
        return float(suit_shares.max()) if suit_shares.size else 0.0
    si = SUIT_TO_IDX.get(tag)
    if si is None:
        return 0.0
    if has_smeared:
        pair_idx = 3 if si == 0 else (0 if si == 3 else (2 if si == 1 else 1))
        return float(min(1.0, suit_shares[si] + suit_shares[pair_idx]))
    return float(suit_shares[si])


def features(obs: dict[str, Any], actions: list[list[Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute build/tactical-synergy extra state and candidate features."""
    hands = obs.get("hands") or {}
    deck = obs.get("deck") or []
    jokers = obs.get("jokers") or []
    g = obs.get("game") or {}

    s = np.zeros(STATE_DIM, dtype=np.float32)

    # 1. Hand type levels, chips, mult, and play frequencies (48 dims).
    levels = np.ones(len(HAND_TYPES), dtype=np.float32)
    played_counts = np.zeros(len(HAND_TYPES), dtype=np.float32)
    for hi, hname in enumerate(HAND_TYPES):
        hd = hands.get(hname) or {}
        levels[hi] = max(1.0, _f(hd.get("level"), 1.0))
        played_counts[hi] = max(0.0, _f(hd.get("played"), 0.0))
    total_played = float(played_counts.sum())
    play_shares = played_counts / total_played if total_played > 0.0 else np.zeros_like(played_counts)

    for hi, hname in enumerate(HAND_TYPES):
        hd = hands.get(hname) or {}
        chips = max(0.0, _f(hd.get("chips"), 0.0))
        mult = max(0.0, _f(hd.get("mult"), 0.0))
        off = hi * 4
        s[off + 0] = _clip((float(levels[hi]) - 1.0) / 10.0, 0.0, 3.0)
        s[off + 1] = _clip(math.log1p(chips) / 7.0, 0.0, 2.0)
        s[off + 2] = _clip(math.log1p(mult) / 5.0, 0.0, 2.0)
        s[off + 3] = _clip(float(play_shares[hi]), 0.0, 1.0)

    # 2. Public deck composition histograms (strictly order-invariant, 30 dims).
    rank_counts = np.zeros(13, dtype=np.float32)
    suit_counts = np.zeros(4, dtype=np.float32)
    enh_counts = np.zeros(8, dtype=np.float32)
    ed_count = 0
    seal_count = 0
    for card in deck:
        if not isinstance(card, dict) or card.get("face_down"):
            continue
        ck = str(card.get("key") or "")
        ei = ENH_TO_IDX.get(ck)
        if ei is not None:
            enh_counts[ei] += 1.0
        if ck != "m_stone":
            ri = RANK_TO_IDX.get(str(card.get("rank") or ""))
            if ri is not None:
                rank_counts[ri] += 1.0
            if ck == "m_wild":
                suit_counts += 1.0
            else:
                si = SUIT_TO_IDX.get(str(card.get("suit") or ""))
                if si is not None:
                    suit_counts[si] += 1.0
        if card.get("edition"):
            ed_count += 1
        if card.get("seal"):
            seal_count += 1

    deck_n = float(max(1, len(deck)))
    rank_shares = np.clip(rank_counts / deck_n, 0.0, 1.0)
    suit_shares = np.clip(suit_counts / deck_n, 0.0, 1.0)
    enh_shares = np.clip(enh_counts / deck_n, 0.0, 1.0)
    face_ratio = float(rank_shares[9] + rank_shares[10] + rank_shares[11])

    d_off = HAND_BLOCK_DIM
    s[d_off : d_off + 13] = rank_shares
    s[d_off + 13 : d_off + 17] = suit_shares
    s[d_off + 17 : d_off + 25] = enh_shares
    s[d_off + 25] = _clip(float(len(deck)) / 52.0, 0.0, 2.0)
    s[d_off + 26] = _clip(face_ratio, 0.0, 1.0)
    s[d_off + 27] = _clip(float(ed_count) / deck_n, 0.0, 1.0)
    s[d_off + 28] = _clip(float(seal_count) / deck_n, 0.0, 1.0)
    s[d_off + 29] = _clip(float(suit_shares.max()), 0.0, 1.0)

    # 3. Active held jokers, slot-order growth/abilities, and +Mult->XMult ordering (30 + 11 dims).
    active_keys: list[str] = []
    active_add_mult_slots: list[tuple[int, float]] = []
    active_xmult_slots: list[tuple[int, float]] = []
    active_hand_targets: dict[str, int] = {}
    active_suit_tags: list[str] = []
    active_rank_tags: list[str] = []
    rule_bender_count = 0

    j_off = HAND_BLOCK_DIM + DECK_BLOCK_DIM
    for idx, j in enumerate(jokers):
        if not isinstance(j, dict):
            continue
        vk = _visible_key(j)
        active = bool(vk) and not bool(j.get("debuff"))
        chips, add_mult, x_mult, scaling = _joker_powers(j, active_only=True)
        chips_p = _clip(math.log1p(chips) / 6.0, 0.0, 2.0) if active else 0.0
        add_p = _clip(math.log1p(add_mult) / 4.0, 0.0, 2.0) if active else 0.0
        x_p = _clip(math.log2(max(1.0, x_mult)) / 3.0, 0.0, 2.0) if active else 0.0
        has_cond = active and (
            vk in JOKER_HAND_SYNERGY or vk in JOKER_SUIT_SYNERGY or vk in JOKER_RANK_SYNERGY
        )

        if idx < MAX_SLOTS:
            so = j_off + idx * SLOT_DIM
            s[so + 0] = 1.0 if active else 0.0
            s[so + 1] = chips_p
            s[so + 2] = add_p
            s[so + 3] = x_p
            s[so + 4] = 1.0 if has_cond else 0.0
            s[so + 5] = scaling if active else 0.0

        if active:
            active_keys.append(vk)
            if add_mult > 0.0:
                active_add_mult_slots.append((idx, add_p))
            if x_mult > 1.01:
                active_xmult_slots.append((idx, x_p))
            ht = JOKER_HAND_SYNERGY.get(vk)
            if ht is not None:
                active_hand_targets[ht] = active_hand_targets.get(ht, 0) + 1
            st_tag = JOKER_SUIT_SYNERGY.get(vk)
            if st_tag is not None:
                active_suit_tags.append(st_tag)
            rk_tag = JOKER_RANK_SYNERGY.get(vk)
            if rk_tag is not None:
                active_rank_tags.append(rk_tag)
            if vk in RULE_BENDER_JOKERS:
                rule_bender_count += 1

    has_smeared = "j_smeared" in active_keys
    has_pareidolia = "j_pareidolia" in active_keys

    # Estimate slot-order interaction: +Mult to the left of XMult is favorable.
    good_order_w = 0.0
    bad_order_w = 0.0
    for i_add, w_add in active_add_mult_slots:
        for i_x, w_x in active_xmult_slots:
            if i_add == i_x:
                continue
            w = w_add * w_x
            if i_add < i_x:
                good_order_w += w
            else:
                bad_order_w += w
    total_order_w = good_order_w + bad_order_w
    ordered_ratio = good_order_w / total_order_w if total_order_w > 1e-8 else 0.0
    misordered_ratio = bad_order_w / total_order_w if total_order_w > 1e-8 else 0.0

    # Aggregate active conditional synergies with current hand levels/frequencies & deck.
    active_hand_syn = 0.0
    for ht, cnt in active_hand_targets.items():
        hi = HAND_TO_IDX.get(ht)
        if hi is not None:
            lvl_sig = _clip((float(levels[hi]) - 1.0) / 5.0, 0.0, 1.5)
            freq_sig = float(play_shares[hi])
            active_hand_syn += float(cnt) * (0.25 + lvl_sig + freq_sig)
    active_suit_syn = sum(_suit_tag_share(tag, suit_shares, has_smeared) for tag in active_suit_tags)
    active_rank_syn = sum(_rank_group_share(tag, rank_shares, enh_shares, has_pareidolia) for tag in active_rank_tags)

    max_lvl = float(levels.max())
    top_level_hands = {HAND_TYPES[i] for i in range(len(HAND_TYPES)) if levels[i] >= max_lvl - 1e-6 and max_lvl > 1.0}
    most_played_hand = str(g.get("most_played_hand") or "")
    if not most_played_hand and total_played > 0.0:
        most_played_hand = HAND_TYPES[int(np.argmax(played_counts))]

    g_off = HAND_BLOCK_DIM + DECK_BLOCK_DIM + MAX_SLOTS * SLOT_DIM
    s[g_off + 0] = _clip(float(len(active_keys)) / 5.0, 0.0, 2.0)
    s[g_off + 1] = _clip(float(len(active_add_mult_slots)) / 5.0, 0.0, 2.0)
    s[g_off + 2] = _clip(float(len(active_xmult_slots)) / 5.0, 0.0, 2.0)
    s[g_off + 3] = _clip(ordered_ratio, 0.0, 1.0)
    s[g_off + 4] = _clip(misordered_ratio, 0.0, 1.0)
    s[g_off + 5] = _clip((max_lvl - 1.0) / 10.0, 0.0, 3.0)
    s[g_off + 6] = _clip(float(play_shares.max()), 0.0, 1.0)
    s[g_off + 7] = _clip(active_hand_syn / 3.0, 0.0, 2.0)
    s[g_off + 8] = _clip(active_suit_syn / 2.0, 0.0, 2.0)
    s[g_off + 9] = _clip(active_rank_syn / 2.0, 0.0, 2.0)
    s[g_off + 10] = _clip(float(rule_bender_count) / 3.0, 0.0, 1.0)

    # 4. Candidate build/synergy features (18 dims).
    n_act = len(actions)
    c_out = np.zeros((n_act, CAND_DIM), dtype=np.float32)
    has_active_add_mult = len(active_add_mult_slots) > 0
    has_active_xmult = len(active_xmult_slots) > 0
    top_suit_idx = int(np.argmax(suit_shares)) if suit_shares.size else 0

    for i, act in enumerate(actions):
        if not act:
            continue
        kind = str(act[0])
        card, _ = resolve_card(obs, act)
        vk = _visible_key(card)

        # Planet card synergy (BuyCard, BuyAndUse, PickPackCard, UseConsumable)
        planet_hand = PLANET_TO_HAND.get(vk)
        if planet_hand is not None:
            hi = HAND_TO_IDX[planet_hand]
            c_out[i, 0] = 1.0
            c_out[i, 1] = _clip((float(levels[hi]) - 1.0) / 10.0, 0.0, 3.0)
            c_out[i, 2] = _clip(float(play_shares[hi]), 0.0, 1.0)
            # Synergy with currently active jokers (exact target = 1.0, sub-hand containment = 0.25)
            p_syn = 0.0
            for j_ht, cnt in active_hand_targets.items():
                if j_ht == planet_hand:
                    p_syn += float(cnt) * 1.0
                elif planet_hand in HAND_CONTAINS.get(j_ht, ()):
                    p_syn += float(cnt) * 0.25
            if "j_constellation" in active_keys:
                p_syn += 0.5
            c_out[i, 3] = _clip(p_syn / 2.0, 0.0, 2.0)
            if planet_hand == most_played_hand or planet_hand in top_level_hands:
                c_out[i, 17] = 1.0

        # Joker candidate (shop BuyCard, pack PickPackCard, or owned SellCard)
        if vk.startswith("j_") and isinstance(card, dict):
            is_sell = kind == "SellCard"
            chips, add_mult, x_mult, _ = _joker_powers(card, active_only=is_sell)
            chips_p = _clip(math.log1p(chips) / 6.0, 0.0, 2.0)
            add_p = _clip(math.log1p(add_mult) / 4.0, 0.0, 2.0)
            x_p = _clip(math.log2(max(1.0, x_mult)) / 3.0, 0.0, 2.0)

            c_out[i, 4] = 1.0
            c_out[i, 5] = chips_p
            c_out[i, 6] = add_p
            c_out[i, 7] = x_p
            c_out[i, 8] = 1.0 if vk in SCALING_JOKERS else 0.0

            ht = JOKER_HAND_SYNERGY.get(vk)
            if ht is not None:
                hi = HAND_TO_IDX.get(ht)
                if hi is not None:
                    h_syn = 0.2 + _clip((float(levels[hi]) - 1.0) / 5.0, 0.0, 1.5) + float(play_shares[hi])
                    if active_hand_targets.get(ht, 0) > 0:
                        h_syn += 0.5
                    c_out[i, 9] = _clip(h_syn / 2.0, 0.0, 2.0)
                    if ht == most_played_hand or ht in top_level_hands:
                        c_out[i, 17] = 1.0

            st_tag = JOKER_SUIT_SYNERGY.get(vk)
            if st_tag is not None:
                c_out[i, 10] = _clip(_suit_tag_share(st_tag, suit_shares, has_smeared), 0.0, 1.0)

            rk_tag = JOKER_RANK_SYNERGY.get(vk)
            if rk_tag is not None:
                c_out[i, 11] = _clip(_rank_group_share(rk_tag, rank_shares, enh_shares, has_pareidolia), 0.0, 1.0)

            if kind in ("BuyCard", "PickPackCard"):
                # New jokers are appended to the rightmost slot.
                order_delta = 0.0
                if x_mult > 1.01 and has_active_add_mult:
                    order_delta += x_p
                if add_mult > 0.0 and x_mult <= 1.01 and has_active_xmult:
                    order_delta -= add_p
                c_out[i, 12] = _clip(order_delta, -1.0, 1.0)
            elif is_sell:
                active_sell = not bool(card.get("debuff"))
                if active_sell:
                    loss = chips_p + add_p + 2.0 * x_p + (0.5 if ht else 0.0)
                    c_out[i, 16] = _clip(loss / 4.0, 0.0, 2.0)
                    # Selling a misplaced +Mult after XMult can slightly reduce disorder, selling XMult hurts.
                    if x_mult > 1.01 and has_active_add_mult:
                        c_out[i, 12] = -_clip(x_p, 0.0, 1.0)

        # Build-oriented voucher candidate (candidate only; never encodes held vouchers).
        if kind == "RedeemVoucher" and vk in BUILD_VOUCHERS:
            c_out[i, 13] = 1.0

        # Booster pack candidate categories.
        if kind == "OpenBooster" and vk.startswith("p_"):
            if "celestial" in vk or "buffoon" in vk:
                c_out[i, 14] = 1.0
            elif "arcana" in vk or "spectral" in vk or "standard" in vk:
                c_out[i, 14] = 0.5

        # Playing card or build consumable candidate (Standard / Arcana / Spectral packs & consumables).
        if isinstance(card, dict) and not card.get("face_down"):
            if card.get("rank") or card.get("suit"):
                card_syn = 0.0
                c_suit = str(card.get("suit") or "")
                c_rank = str(card.get("rank") or "")
                if c_suit in SUIT_TO_IDX and SUIT_TO_IDX[c_suit] == top_suit_idx and suit_shares[top_suit_idx] > 0.30:
                    card_syn += 0.4
                for st_tag in active_suit_tags:
                    if st_tag == c_suit or (st_tag == "black" and c_suit in ("Spades", "Clubs")):
                        card_syn += 0.5
                for rk_tag in active_rank_tags:
                    if (
                        (rk_tag == "face" and (c_rank in FACE_RANKS or has_pareidolia))
                        or (rk_tag == "king" and c_rank == "King")
                        or (rk_tag == "queen" and c_rank == "Queen")
                        or (rk_tag == "kq" and c_rank in ("King", "Queen"))
                        or (rk_tag == "ace" and c_rank == "Ace")
                        or (rk_tag == "2" and c_rank == "2")
                        or (rk_tag == "even" and c_rank in EVEN_RANKS)
                        or (rk_tag == "odd" and c_rank in ODD_RANKS)
                        or (rk_tag == "fib" and c_rank in FIB_RANKS)
                        or (rk_tag == "hack" and c_rank in HACK_RANKS)
                    ):
                        card_syn += 0.5
                if vk in ENH_TO_IDX:
                    card_syn += 0.3
                if card.get("edition") or card.get("seal"):
                    card_syn += 0.4
                c_out[i, 15] = _clip(card_syn / 2.0, 0.0, 1.0)
            elif vk in BUILD_CONSUMABLES:
                c_out[i, 15] = 0.75 if vk in ("c_black_hole", "c_soul", "c_death", "c_hanged_man", "c_deja_vu") else 0.5

    return s, c_out
