"""Stage 5 feature blocks (compact econ + slot-structured build) and expanded actions:
- Top-K visible-score joker reorderings translated to valid SwapJokersLeft/Right sequences
- Legal tarot/spectral hand-target combinations for PickPackCard / UseConsumable
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

import bc_pilot
from stage4 import build as s4_build
from stage4 import econ as s4_econ

# Dimensions
COMPACT_ECON_DIM = 14
JOKER_SLOT_COUNT = 5
JOKER_SLOT_ATTR_DIM = 10
DECK_HAND_DIM = s4_build.HAND_BLOCK_DIM + s4_build.DECK_BLOCK_DIM + s4_build.GLOBAL_BLOCK_DIM  # 48+30+11 = 89
EXTRA_ACTION_CAND_DIM = 12  # features for ReorderJokers & explicit Tarot targets (0 for normal actions)

# Compact base dims from Stage 4 build checkpoint (compatibility with build/policy_1000000.pt)
S4_STATE_DIM = 20 + s4_econ.STATE_DIM + s4_build.STATE_DIM  # 219
S4_CAND_DIM = 17 + s4_econ.CAND_DIM + s4_build.CAND_DIM     # 51

# Tarot/Spectral card target specs: key -> (exact_or_max_count, exact_only, mode)
TAROT_TARGET_SPECS: dict[str, tuple[int, bool, str]] = {
    "c_death": (2, True, "death"),
    "c_hanged_man": (2, False, "destroy"),
    "c_strength": (2, False, "upgrade"),
    "c_empress": (2, False, "enhance"),
    "c_heirophant": (2, False, "enhance"),
    "c_magician": (2, False, "enhance"),
    "c_chariot": (1, True, "enhance"),
    "c_justice": (1, True, "enhance"),
    "c_devil": (1, True, "enhance"),
    "c_tower": (1, True, "stone"),
    "c_lovers": (1, True, "enhance"),
    "c_sun": (3, False, "suit:Hearts"),
    "c_moon": (3, False, "suit:Clubs"),
    "c_star": (3, False, "suit:Diamonds"),
    "c_world": (3, False, "suit:Spades"),
    "c_deja_vu": (1, True, "seal"),
    "c_talisman": (1, True, "seal"),
    "c_trance": (1, True, "seal"),
    "c_medium": (1, True, "seal"),
    "c_aura": (1, True, "edition"),
    "c_cryptid": (1, True, "copy"),
}

RANK_ORDER = {r: i for i, r in enumerate(s4_build.RANKS)}


def _f(v: Any, default: float = 0.0) -> float:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return default


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def compact_econ_features(obs: dict[str, Any]) -> np.ndarray:
    """14-dim clean core economy summary (pruned of noisy/spurious short-term deltas)."""
    g = obs.get("game") or {}
    jokers = obs.get("jokers") or []
    dollars = _f(g.get("dollars"))
    cap = max(0.0, _f(g.get("interest_cap"), 25.0))
    amt = max(0.0, _f(g.get("interest_amount"), 1.0))
    rent_rate = max(0.0, _f(g.get("rental_rate"), 3.0))
    bankrupt = _f(g.get("bankrupt_at"), 0.0)
    discount = max(0.0, _f(g.get("discount_percent"), 0.0))

    rent_cnt = sum(1 for j in jokers if isinstance(j, dict) and (j.get("stickers") or {}).get("rental"))
    sellable_val = sum(
        max(0.0, _f(j.get("sell_cost")))
        for j in jokers
        if isinstance(j, dict) and not (j.get("stickers") or {}).get("eternal")
    )
    sellable_cnt = sum(
        1 for j in jokers if isinstance(j, dict) and not (j.get("stickers") or {}).get("eternal")
    )
    rent_total = rent_cnt * rent_rate
    after_rent = dollars - rent_total
    cur_br = math.floor(min(max(0.0, dollars), cap) / 5.0) if cap > 0 else 0.0
    ar_br = math.floor(min(max(0.0, after_rent), cap) / 5.0) if cap > 0 else 0.0
    max_br = math.floor(cap / 5.0) if cap > 0 else 0.0
    rem_next = 0.0 if (cap <= 0 or dollars >= cap) else (5.0 - (max(0.0, dollars) % 5.0))
    vouchers = set(obs.get("vouchers") or []) if isinstance(obs.get("vouchers"), list) else set()
    econ_v = sum(1 for v in vouchers if v in s4_econ.ECON_VOUCHERS)

    out = np.zeros(COMPACT_ECON_DIM, dtype=np.float32)
    out[0] = _clip(dollars / 50.0, -1.0, 4.0)
    out[1] = _clip(cap / 100.0, 0.0, 2.0)
    out[2] = _clip(cur_br / 10.0, 0.0, 2.0)
    out[3] = 1.0 if (max_br > 0 and cur_br >= max_br) else 0.0
    out[4] = _clip(rem_next / 5.0, 0.0, 1.0)
    out[5] = _clip(rent_total / 15.0, 0.0, 2.0)
    out[6] = _clip(after_rent / 50.0, -1.0, 4.0)
    out[7] = _clip((ar_br * amt) / 10.0, 0.0, 3.0)
    out[8] = _clip(((cur_br - ar_br) * amt) / 5.0, 0.0, 2.0)
    out[9] = _clip(discount / 100.0, 0.0, 1.0)
    out[10] = _clip(sellable_val / 30.0, 0.0, 3.0)
    out[11] = _clip(sellable_cnt / 5.0, 0.0, 2.0)
    out[12] = 1.0 if after_rent < bankrupt else 0.0
    out[13] = _clip(econ_v / 4.0, 0.0, 1.0)
    return out


def extract_structured_state(
    obs: dict[str, Any],
    build_s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return structured blocks for SharedBuildEncoder:
    (econ_14, joker_ids[5], joker_attrs[5,10], joker_mask[5], deck_hand_89).
    """
    if build_s is None:
        build_s, _ = s4_build.features(obs, [["NextRound"]])
    econ_vec = compact_econ_features(obs)

    # Concatenate hand(48) + deck(30) + global(11) = 89
    hd_end = s4_build.HAND_BLOCK_DIM + s4_build.DECK_BLOCK_DIM
    g_start = hd_end + s4_build.MAX_SLOTS * s4_build.SLOT_DIM
    deck_hand = np.concatenate([build_s[:hd_end], build_s[g_start:]], axis=0).astype(np.float32)

    jokers = obs.get("jokers") or []
    j_ids = np.zeros(JOKER_SLOT_COUNT, dtype=np.int64)
    j_attrs = np.zeros((JOKER_SLOT_COUNT, JOKER_SLOT_ATTR_DIM), dtype=np.float32)
    j_mask = np.zeros(JOKER_SLOT_COUNT, dtype=np.bool_)

    for idx in range(min(JOKER_SLOT_COUNT, len(jokers))):
        j = jokers[idx]
        if not isinstance(j, dict):
            continue
        j_mask[idx] = True
        ck = bc_pilot.card_key(j)
        j_ids[idx] = 0 if ck == "__none__" else 1 + bc_pilot.hbucket("key", ck, bc_pilot.KEY_BUCKETS)
        # First 6 attrs from build slot features (active, chips, add_mult, x_mult, cond_syn, scaling)
        b_so = hd_end + idx * s4_build.SLOT_DIM
        j_attrs[idx, :6] = build_s[b_so : b_so + 6]
        # Next 4 attrs: eternal, rental, perish_rem, sell_cost
        st = j.get("stickers") or {}
        pt = st.get("perish_tally")
        j_attrs[idx, 6] = 1.0 if st.get("eternal") else 0.0
        j_attrs[idx, 7] = 1.0 if st.get("rental") else 0.0
        j_attrs[idx, 8] = _clip(_f(pt) / 5.0, 0.0, 1.0) if (st.get("perishable") and pt is not None) else 0.0
        j_attrs[idx, 9] = _clip(_f(j.get("sell_cost")) / 10.0, 0.0, 3.0)

    return econ_vec, j_ids, j_attrs, j_mask, deck_hand


# ---------------------------------------------------------------------------
# Visible-only Joker Reordering: Top-K candidate permutations + exact swaps
# ---------------------------------------------------------------------------

def _joker_order_score(jokers: list[dict[str, Any]], perm: tuple[int, ...]) -> float:
    """Fast visible-only expected scoring multiplier for a joker ordering `perm`.

    Simulates left-to-right chips / +Mult / XMult evaluation including Blueprint
    (copies joker to its right) and Brainstorm (copies leftmost joker).
    """
    n = len(perm)
    ordered = [jokers[i] for i in perm]
    # Pre-extract per-slot (chips, add_mult, x_mult, key, active)
    props: list[tuple[float, float, float, str, bool]] = []
    for j in ordered:
        vk = "" if j.get("face_down") else str(j.get("key") or "")
        active = bool(vk) and not bool(j.get("debuff"))
        if active:
            ch, am, xm, _ = s4_build._joker_powers(j, active_only=True)
        else:
            ch, am, xm = 0.0, 0.0, 1.0
        props.append((ch, am, xm, vk, active))

    # Resolve Blueprint / Brainstorm copies (up to 2 hops)
    def resolve_props(pos: int, depth: int = 0) -> tuple[float, float, float]:
        if depth > 3 or pos < 0 or pos >= n:
            return 0.0, 0.0, 1.0
        ch, am, xm, vk, active = props[pos]
        if not active:
            return 0.0, 0.0, 1.0
        if vk == "j_blueprint":
            return resolve_props(pos + 1, depth + 1) if pos + 1 < n else (0.0, 0.0, 1.0)
        if vk == "j_brainstorm":
            return resolve_props(0, depth + 1) if pos > 0 else (0.0, 0.0, 1.0)
        return ch, am, xm

    # Representative mid-game base hand: 40 chips, 5 mult
    chips = 40.0
    mult = 5.0
    for pos in range(n):
        ch, am, xm = resolve_props(pos)
        chips += ch
        mult += am
        if xm > 1.0:
            mult *= xm
        # Small tie-breaker favoring +Mult strictly before XMult
        ed = str(ordered[pos].get("edition") or "").lower()
        if ed == "holo":
            mult += 2.0
        elif ed == "polychrome":
            mult *= 1.05
    return chips * mult


def perm_to_swaps(perm: tuple[int, ...]) -> list[list[Any]]:
    """Convert target permutation `perm` (new_pos -> old_idx) into shortest adjacent swaps.

    Returns Jackdaw actions `[["SwapJokersLeft", i], ...]` transforming `[0,1,...,n-1]`
    into `list(perm)` in minimum (inversion-count) steps.
    """
    cur = list(range(len(perm)))
    swaps: list[list[Any]] = []
    for target_pos, desired_old in enumerate(perm):
        idx = cur.index(desired_old)
        while idx > target_pos:
            swaps.append(["SwapJokersLeft", idx])
            cur[idx - 1], cur[idx] = cur[idx], cur[idx - 1]
            idx -= 1
    return swaps


def topk_joker_reorders(
    obs: dict[str, Any],
    *,
    k: int = 4,
    max_swaps: int = 8,
) -> list[tuple[tuple[int, ...], float, int]]:
    """Return up to `k` distinct non-identity joker permutations scored by visible order heuristic.

    Each entry is `(perm, log_gain_ratio, n_swaps)`. Only permutations with `1 <= n_swaps <= max_swaps`
    and non-negative estimated gain are returned (keeping identity implicit via not picking ReorderJokers).
    """
    jokers = obs.get("jokers") or []
    n = len(jokers)
    if n < 2 or n > 6:
        return []
    identity = tuple(range(n))
    base_score = max(1.0, _joker_order_score(jokers, identity))

    # For n <= 5 (<= 120 perms), evaluate all; for n == 6, only consider pairwise/adjacent & sorted heuristic
    if n <= 5:
        perms = itertools.permutations(range(n))
    else:
        # Sort by (is_xmult, is_blueprint_left_of_best) heuristic + adjacent swaps
        cands_set: set[tuple[int, ...]] = set()
        for i in range(n - 1):
            lst = list(range(n))
            lst[i], lst[i + 1] = lst[i + 1], lst[i]
            cands_set.add(tuple(lst))
        # Also add pure (chips/+Mult first, XMult last) sort
        def _rank_key(idx: int) -> tuple[int, float]:
            ch, am, xm, _ = s4_build._joker_powers(jokers[idx], active_only=True)
            return (1 if xm > 1.01 and am <= 0.0 else 0, xm)
        cands_set.add(tuple(sorted(range(n), key=_rank_key)))
        perms = iter(cands_set)

    scored: list[tuple[float, int, tuple[int, ...]]] = []
    for p in perms:
        if p == identity:
            continue
        # Inversion count == exact minimum adjacent swaps
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        if inv > max_swaps:
            continue
        sc = _joker_order_score(jokers, p)
        gain = math.log(max(1.0, sc) / base_score)
        if gain > 1e-4:
            scored.append((gain, -inv, p))

    if not scored:
        return []
    scored.sort(reverse=True)
    # Deduplicate by score-effect diversity while taking top-k
    out: list[tuple[tuple[int, ...], float, int]] = []
    for gain, neg_inv, p in scored[:k]:
        out.append((p, gain, -neg_inv))
    return out


# ---------------------------------------------------------------------------
# Tarot / Spectral Hand-Target Expansion & Candidate Features
# ---------------------------------------------------------------------------

def _card_value_score(card: dict[str, Any], obs: dict[str, Any]) -> float:
    """Quick visible heuristic value of a hand card for generating diverse tarot targets."""
    if card.get("face_down"):
        return 0.0
    rk = RANK_ORDER.get(str(card.get("rank") or ""), 0)
    val = rk / 12.0
    ck = str(card.get("key") or "")
    if ck != "c_base" and ck != "":
        val += 0.6
    if card.get("edition"):
        val += 0.8
    if card.get("seal"):
        val += 0.8
    # Synergy with active rank/suit jokers
    for j in obs.get("jokers") or []:
        if not isinstance(j, dict) or j.get("debuff") or j.get("face_down"):
            continue
        jk = str(j.get("key") or "")
        if jk == "j_baron" and card.get("rank") == "King":
            val += 1.0
        elif jk == "j_triboulet" and card.get("rank") in ("King", "Queen"):
            val += 1.0
        elif jk in ("j_photograph", "j_scary_face", "j_smiley", "j_sock_and_buskin") and card.get("rank") in ("Jack", "Queen", "King"):
            val += 0.5
        elif s4_build.JOKER_SUIT_SYNERGY.get(jk) == card.get("suit"):
            val += 0.5
    return val


def generate_tarot_targets(
    obs: dict[str, Any],
    card_key: str,
    default_targets: list[int],
    *,
    max_combos: int = 5,
) -> list[list[int]]:
    """Generate up to `max_combos` diverse, legal 0-based hand target lists for a tarot/spectral card."""
    hand = obs.get("hand") or []
    n = len(hand)
    if n == 0:
        return [default_targets]
    spec = TAROT_TARGET_SPECS.get(card_key)
    if spec is None:
        return [default_targets]

    max_k, exact_only, mode = spec
    k = min(max_k, n)
    if exact_only and n < max_k:
        return [default_targets]

    vals = [(_card_value_score(c, obs), i) for i, c in enumerate(hand)]
    by_high = [i for _, i in sorted(vals, reverse=True)]
    by_low = [i for _, i in sorted(vals)]

    combos: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(idxs: list[int]) -> None:
        if not idxs or len(idxs) > max_k or (exact_only and len(idxs) != max_k):
            return
        if len(set(idxs)) != len(idxs) or any(i < 0 or i >= n for i in idxs):
            return
        if mode == "edition" and any(hand[i].get("edition") for i in idxs):
            return
        t = tuple(sorted(idxs))
        if t not in seen:
            seen.add(t)
            combos.append(list(t))

    # Always include original default target first (preserves fallback compatibility)
    if default_targets:
        _add(list(default_targets))

    if mode == "death" and n >= 2:
        # Jackdaw c_death turns left card (smaller idx) into right card (larger idx)!
        # Best pairs: low-value left idx < high-value right idx
        pair_scores: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                gain = vals[j][0] - vals[i][0]
                pair_scores.append((gain, i, j))
        pair_scores.sort(reverse=True)
        for _, i, j in pair_scores[: max_combos]:
            _add([i, j])
    elif mode == "destroy":
        # Hanged Man: destroy lowest-value cards (2 cards, or 1 if n==1)
        _add(by_low[:k])
        if len(by_low) >= k + 1:
            _add([by_low[0], by_low[min(2, n - 1)]])
        # Also target off-suit cards if flush build
        suit_counts = {}
        for c in hand:
            s = c.get("suit")
            if s:
                suit_counts[s] = suit_counts.get(s, 0) + 1
        if suit_counts:
            top_s = max(suit_counts, key=suit_counts.get)
            off = [i for i in by_low if hand[i].get("suit") != top_s]
            if len(off) >= k:
                _add(off[:k])
    elif mode.startswith("suit:"):
        target_suit = mode.split(":", 1)[1]
        non_target = [i for i in by_high if hand[i].get("suit") != target_suit]
        if non_target:
            _add(non_target[:k])
            if len(non_target) > k:
                _add(non_target[1 : k + 1])
        _add(by_high[:k])
    elif mode == "upgrade":
        # Strength: promote cards that create/match pairs or Q->K / 10->J / K->A
        rank_counts: dict[str, int] = {}
        for c in hand:
            r = str(c.get("rank") or "")
            if r:
                rank_counts[r] = rank_counts.get(r, 0) + 1
        prom_scores = []
        for i, c in enumerate(hand):
            ri = RANK_ORDER.get(str(c.get("rank") or ""), -1)
            next_r = s4_build.RANKS[(ri + 1) % 13] if ri >= 0 else ""
            sc = 1.5 * rank_counts.get(next_r, 0) + (0.6 if next_r in ("King", "Ace") else 0.0) + vals[i][0] * 0.3
            prom_scores.append((sc, i))
        prom_scores.sort(reverse=True)
        top_p = [i for _, i in prom_scores]
        _add(top_p[:k])
        if len(top_p) > k:
            _add([top_p[0], top_p[k]])
    elif mode == "stone":
        # Tower: turn lowest-value unenhanced card into Stone
        unenh = [i for i in by_low if hand[i].get("key") in ("c_base", None, "")]
        if unenh:
            _add(unenh[:1])
        _add(by_low[:1])
    elif mode == "edition":
        # Aura: only cards WITHOUT an existing edition are legal targets!
        valid_no_ed = [i for i in by_high if not hand[i].get("edition")]
        for i in valid_no_ed[:max_combos]:
            _add([i])
    else:
        # Enhance / seal / copy: prioritize highest-value cards (and unenhanced high cards)
        unenh_hi = [i for i in by_high if hand[i].get("key") in ("c_base", None, "")]
        _add(by_high[:k])
        if unenh_hi:
            _add(unenh_hi[:k])
        # Single top card / second-best high cards for diversity
        for start in range(1, min(3, n)):
            if start + k <= n:
                _add(by_high[start : start + k])

    return combos[:max_combos] if combos else [default_targets]


def expand_stage5_shop_actions(
    obs: dict[str, Any],
    allowed: list[list[Any]],
    *,
    allow_reorder: bool = False,
    allow_tarot_targets: bool = False,
    reordered_this_shop: bool = False,
) -> tuple[list[list[Any]], dict[int, tuple[float, int]]]:
    """Build Stage 5 deduplicated candidate action list directly executable by Stage 5 controller.

    Returns:
        actions: list of canonical actions (either real Jackdaw actions, explicit-target
                 PickPackCard/UseConsumable actions, or virtual `["ReorderJokers", list(perm)]`)
        reorder_meta: map from action index -> (log_gain, n_swaps) for ReorderJokers candidates.
    """
    seen: set[tuple[Any, ...]] = set()
    actions: list[list[Any]] = []
    reorder_meta: dict[int, tuple[float, int]] = {}

    for act in allowed:
        if not act:
            continue
        kind = act[0]
        if allow_tarot_targets and kind in ("PickPackCard", "UseConsumable") and len(act) >= 3 and isinstance(act[2], list) and act[2]:
            card, _ = bc_pilot.resolve_card(obs, act)
            ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
            target_sets = generate_tarot_targets(obs, ck, list(act[2]))
            for tset in target_sets:
                cand = [kind, act[1], tset]
                key = (kind, act[1], tuple(tset))
                if key not in seen:
                    seen.add(key)
                    actions.append(cand)
            continue

        # Standard deduplication matching bc_pilot.canon_action
        ckey = bc_pilot.canon_action(act)
        if ckey not in seen:
            seen.add(ckey)
            actions.append(list(act))

    if allow_reorder and obs.get("phase") == "shop" and not reordered_this_shop:
        for perm, gain, n_swaps in topk_joker_reorders(obs, k=4, max_swaps=8):
            idx = len(actions)
            actions.append(["ReorderJokers", list(perm)])
            reorder_meta[idx] = (gain, n_swaps)

    return actions, reorder_meta


def extract_extra_action_features(
    obs: dict[str, Any],
    actions: list[list[Any]],
    reorder_meta: dict[int, tuple[float, int]],
) -> np.ndarray:
    """12-dim candidate features for ReorderJokers and explicit Tarot hand-target actions.

    Zero for standard shop actions so S5-B / S5-C remain smoothly aligned at init.
    """
    hand = obs.get("hand") or []
    n_hand = len(hand)
    out = np.zeros((len(actions), EXTRA_ACTION_CAND_DIM), dtype=np.float32)

    for i, act in enumerate(actions):
        if not act:
            continue
        kind = act[0]
        if kind == "ReorderJokers" and i in reorder_meta:
            gain, n_swaps = reorder_meta[i]
            out[i, 0] = 1.0
            out[i, 1] = _clip(gain / 2.0, 0.0, 2.0)
            out[i, 2] = _clip(n_swaps / 8.0, 0.0, 1.0)
            continue

        if kind in ("PickPackCard", "UseConsumable") and len(act) >= 3 and isinstance(act[2], list) and act[2] and n_hand > 0:
            tidxs = [t for t in act[2] if isinstance(t, int) and 0 <= t < n_hand]
            if not tidxs:
                continue
            card, _ = bc_pilot.resolve_card(obs, act)
            ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
            spec = TAROT_TARGET_SPECS.get(ck)
            mode = spec[2] if spec else ""
            t_cards = [hand[t] for t in tidxs]
            t_vals = [_card_value_score(c, obs) for c in t_cards]
            mean_v = sum(t_vals) / len(t_vals)
            mean_rank = sum(RANK_ORDER.get(str(c.get("rank") or ""), 0) / 12.0 for c in t_cards) / len(t_cards)
            has_enh = sum(1.0 for c in t_cards if c.get("key") not in ("c_base", None, "")) / len(t_cards)
            has_ed_seal = sum(1.0 for c in t_cards if c.get("edition") or c.get("seal")) / len(t_cards)
            is_default = 1.0 if tidxs == list(range(len(tidxs))) else 0.0

            out[i, 3] = 1.0
            out[i, 4] = _clip(len(tidxs) / 3.0, 0.0, 1.0)
            out[i, 5] = _clip(mean_v / 3.0, 0.0, 2.0)
            out[i, 6] = _clip(mean_rank, 0.0, 1.0)
            out[i, 7] = has_enh
            out[i, 8] = has_ed_seal
            out[i, 9] = is_default

            if mode == "death" and len(tidxs) == 2:
                # Positive when right card (copied source) is much stronger than left card (overwritten)
                lo, hi = min(tidxs), max(tidxs)
                out[i, 10] = _clip((_card_value_score(hand[hi], obs) - _card_value_score(hand[lo], obs)) / 2.0, -2.0, 2.0)
            elif mode == "destroy":
                # Higher when destroying low-value cards
                out[i, 10] = _clip(1.0 - mean_v, -1.0, 1.0)
            elif mode.startswith("suit:"):
                tsuit = mode.split(":", 1)[1]
                off_frac = sum(1.0 for c in t_cards if c.get("suit") != tsuit) / len(t_cards)
                out[i, 10] = off_frac
            else:
                out[i, 10] = _clip(mean_v / 2.0, 0.0, 2.0)

            out[i, 11] = _clip(sum(tidxs) / max(1.0, len(tidxs) * max(1, n_hand - 1)), 0.0, 1.0)

    return out


def featurize_stage5_shop(
    obs: dict[str, Any],
    actions: list[list[Any]],
    reorder_meta: dict[int, tuple[float, int]],
    *,
    use_blocks: bool,
) -> dict[str, Any]:
    """Featurize a Stage 5 shop/pack decision into compact numpy arrays for batching."""
    g = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    shop = obs.get("shop") or {}
    pack = obs.get("pack") or {}
    jokers = obs.get("jokers") or []
    cons = obs.get("consumables") or []
    phase = str(obs.get("phase") or "shop")

    dollars = float(g.get("dollars", 0))
    j_slots = float(g.get("joker_slots", 5))
    c_slots = float(g.get("consumable_slots", 2))
    st_cnt = lambda k: sum(1 for j in jokers if (j.get("stickers") or {}).get(k))

    s_base = np.array([
        float(phase == "pack_opening"), dollars / 20.0, float(g.get("ante", 1)) / 8.0, float(g.get("round", 1)) / 24.0,
        len(jokers) / 5.0, j_slots / 5.0, (j_slots - len(jokers)) / 5.0, len(cons) / 2.0, c_slots / 2.0,
        float(cr.get("reroll_cost", 5)) / 10.0, float((cr.get("free_rerolls") or 0) > 0), len(shop.get("jokers") or []) / 4.0,
        len(shop.get("boosters") or []) / 2.0, len(shop.get("vouchers") or []) / 2.0, float(pack.get("choices_remaining", 0)) / 2.0,
        st_cnt("eternal") / 5.0, st_cnt("perishable") / 5.0, st_cnt("rental") / 5.0,
        sum(1 for j in jokers if j.get("edition")) / 5.0, sum(float(j.get("sell_cost", 0)) for j in jokers) / 20.0,
    ], dtype=np.float32)

    pack_id = bc_pilot.hbucket("pack", str(pack.get("kind") or "none"), bc_pilot.PACK_BUCKETS)
    owned = np.array([1 + bc_pilot.hbucket("key", bc_pilot.card_key(j), bc_pilot.KEY_BUCKETS) for j in jokers] or [0], dtype=np.int64)

    n = len(actions)
    c_base = np.zeros((n, 17), dtype=np.float32)
    c_kind = np.zeros(n, dtype=np.int64)
    c_key = np.zeros(n, dtype=np.int64)
    for i, act in enumerate(actions):
        kstr = str(act[0])
        c_kind[i] = bc_pilot.hbucket("kind", kstr, bc_pilot.KIND_BUCKETS)
        if kstr == "ReorderJokers":
            c, price = None, 0.0
        else:
            c, price = bc_pilot.resolve_card(obs, act)
        ck = bc_pilot.card_key(c)
        c_key[i] = 0 if ck == "__none__" else 1 + bc_pilot.hbucket("key", ck, bc_pilot.KEY_BUCKETS)
        st = (c.get("stickers") or {}) if c else {}
        ed = str(c.get("edition") or "").lower() if c else ""
        pt = st.get("perish_tally")
        idx_val = float(act[-1]) / 10.0 if len(act) > 1 and isinstance(act[-1], int) else -0.1
        c_base[i] = [
            price / 10.0, (float(c.get("sell_cost", 0)) if c else 0.0) / 10.0, float(price <= dollars), (dollars - price) / 20.0,
            idx_val, float(c is not None), float(bool(st.get("eternal"))), float(bool(st.get("perishable"))),
            float(pt) / 5.0 if isinstance(pt, (int, float)) else 0.0, float(bool(st.get("rental"))), float(bool(st.get("pinned"))),
            float(bool(c and c.get("debuff"))), float(ed == "foil"), float(ed == "holo"), float(ed == "polychrome"),
            float(ed == "negative"), float(bool(c and c.get("seal"))),
        ]

    # Build features (econ slot stays zero in base build tensor so build@1000000 weights align bit-for-bit!)
    b_s, b_c = s4_build.features(obs, actions)
    e_s_zero = np.zeros(s4_econ.STATE_DIM, dtype=np.float32)
    e_c_zero = np.zeros((n, s4_econ.CAND_DIM), dtype=np.float32)
    s_num = np.concatenate([s_base, e_s_zero, b_s], axis=0)
    c_num = np.concatenate([c_base, e_c_zero, b_c], axis=1)

    feat: dict[str, Any] = {
        "phase_id": 1,  # shop / pack
        "s_num": s_num,
        "pack_id": pack_id,
        "owned": owned,
        "c_num": c_num,
        "c_kind": c_kind,
        "c_key": c_key,
    }
    if use_blocks:
        econ_vec, j_ids, j_attrs, j_mask, deck_hand = extract_structured_state(obs, build_s=b_s)
        feat["econ_vec"] = econ_vec
        feat["j_ids"] = j_ids
        feat["j_attrs"] = j_attrs
        feat["j_mask"] = j_mask
        feat["deck_hand"] = deck_hand
        feat["extra_cand"] = extract_extra_action_features(obs, actions, reorder_meta)
    return feat
