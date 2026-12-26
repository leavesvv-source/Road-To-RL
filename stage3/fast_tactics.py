"""Drop-in semantically identical native C++17 accelerated Tactics subclass.

Build native library (Linux or macOS):
    g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC stage3/fast_score.cpp -o stage3/libfast_score.so

Use via BALATRO_FAST=1 or directly instantiate stage3.fast_tactics.FastTactics.
Falls back to stage2.tactics.Tactics automatically if the native library is
unavailable or on unusual states (e.g. hand size > 64 or active jokers > 64).
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

from stage2.tactics import (
    DEFAULT_HAND_BASE,
    HAND_TYPES,
    RANK_CHIPS,
    RANK_TO_IDX,
    SUIT_TO_IDX,
    Tactics,
    _STRAIGHT_WINS_CACHE,
    _f,
    _select_discard_indices,
    can_discard_from_obs,
)

MAX_HAND = 64
MAX_JOKERS = 64
MAX_SUBSETS = 800
MAX_STRAIGHT_WINS = 256

# Joker opcodes matching stage3/fast_score.cpp
OP_NONE = 0
OP_CONST = 1
OP_COND_PAIR = 2
OP_COND_THREE = 3
OP_COND_TWO_PAIR = 4
OP_COND_FOUR = 5
OP_COND_STRAIGHT = 6
OP_COND_FLUSH = 7
OP_COND_HALF = 8
OP_SUPERNOVA = 9
OP_CARD_SHARP = 10
OP_BLACKBOARD = 11
OP_RAISED_FIST = 12

# Joker bitmask flags matching stage3/fast_score.cpp
_JOKER_FLAG_MAP: dict[str, int] = {
    "j_four_fingers": 1 << 0,
    "j_shortcut": 1 << 1,
    "j_smeared": 1 << 2,
    "j_splash": 1 << 3,
    "j_hanging_chad": 1 << 4,
    "j_photograph": 1 << 5,
    "j_baron": 1 << 6,
    "j_mime": 1 << 7,
    "j_sock_and_buskin": 1 << 8,
    "j_hack": 1 << 9,
    "j_scary_face": 1 << 10,
    "j_smiley": 1 << 11,
    "j_even_steven": 1 << 12,
    "j_odd_todd": 1 << 13,
    "j_scholar": 1 << 14,
    "j_walkie_talkie": 1 << 15,
    "j_fibonacci": 1 << 16,
    "j_triboulet": 1 << 17,
    "j_pareidolia": 1 << 18,
    "j_arrowhead": 1 << 19,
    "j_onyx_agate": 1 << 20,
    "j_lusty_joker": 1 << 21,
    "j_greedy_joker": 1 << 22,
    "j_wrathful_joker": 1 << 23,
    "j_gluttenous_joker": 1 << 24,
    "j_shoot_the_moon": 1 << 25,
}
_JF_SMEARED = 1 << 2

# Static conditional / constant joker op specs: key -> (op, dc, dm, dx)
_STATIC_JOKER_OPS: dict[str, tuple[int, float, float, float]] = {
    "j_joker": (OP_CONST, 0.0, 4.0, 1.0),
    "j_gros_michel": (OP_CONST, 0.0, 15.0, 1.0),
    "j_cavendish": (OP_CONST, 0.0, 0.0, 3.0),
    "j_stuntman": (OP_CONST, 250.0, 0.0, 1.0),
    "j_jolly": (OP_COND_PAIR, 0.0, 8.0, 1.0),
    "j_zany": (OP_COND_THREE, 0.0, 12.0, 1.0),
    "j_mad": (OP_COND_TWO_PAIR, 0.0, 10.0, 1.0),
    "j_crazy": (OP_COND_STRAIGHT, 0.0, 12.0, 1.0),
    "j_droll": (OP_COND_FLUSH, 0.0, 10.0, 1.0),
    "j_sly": (OP_COND_PAIR, 50.0, 0.0, 1.0),
    "j_wily": (OP_COND_THREE, 100.0, 0.0, 1.0),
    "j_clever": (OP_COND_TWO_PAIR, 80.0, 0.0, 1.0),
    "j_devious": (OP_COND_STRAIGHT, 100.0, 0.0, 1.0),
    "j_crafty": (OP_COND_FLUSH, 80.0, 0.0, 1.0),
    "j_half": (OP_COND_HALF, 0.0, 20.0, 1.0),
    "j_duo": (OP_COND_PAIR, 0.0, 0.0, 2.0),
    "j_trio": (OP_COND_THREE, 0.0, 0.0, 3.0),
    "j_family": (OP_COND_FOUR, 0.0, 0.0, 4.0),
    "j_order": (OP_COND_STRAIGHT, 0.0, 0.0, 3.0),
    "j_tribe": (OP_COND_FLUSH, 0.0, 0.0, 2.0),
    "j_supernova": (OP_SUPERNOVA, 0.0, 0.0, 1.0),
    "j_card_sharp": (OP_CARD_SHARP, 0.0, 0.0, 1.0),
    "j_blackboard": (OP_BLACKBOARD, 0.0, 0.0, 1.0),
    "j_raised_fist": (OP_RAISED_FIST, 0.0, 0.0, 1.0),
}

_UNCOND_MULT_JOKERS = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash",
    "j_popcorn", "j_trousers", "j_ceremonial", "j_swashbuckler",
    "j_fortune_teller", "j_erosion",
})

_UNCOND_XMULT_JOKERS = frozenset({
    "j_ramen", "j_hologram", "j_constellation", "j_steel_joker",
    "j_lucky_cat", "j_vampire", "j_campfire", "j_canio",
    "j_yorick", "j_obelisk", "j_madness", "j_throwback",
    "j_glass", "j_hit_the_road",
})

_DEFAULT_HAND_BASES_LIST: tuple[tuple[str, float, float], ...] = tuple(
    (hname, float(DEFAULT_HAND_BASE[hname][0]), float(DEFAULT_HAND_BASE[hname][1]))
    for hname in HAND_TYPES
)


class _CardInfo(ctypes.Structure):
    _fields_ = [
        ("add_chips", ctypes.c_double),
        ("add_mult", ctypes.c_double),
        ("c_xmult", ctypes.c_double),
        ("ed_xmult", ctypes.c_double),
        ("rank", ctypes.c_int8),
        ("suit_mask", ctypes.c_uint8),
        ("face_down", ctypes.c_uint8),
        ("debuff", ctypes.c_uint8),
        ("is_stone", ctypes.c_uint8),
        ("is_active_stone", ctypes.c_uint8),
        ("is_red_seal", ctypes.c_uint8),
        ("is_steel", ctypes.c_uint8),
        ("is_glass", ctypes.c_uint8),
        ("is_gold_or_blue", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


class _JokerOp(ctypes.Structure):
    _fields_ = [
        ("dc", ctypes.c_double),
        ("dm", ctypes.c_double),
        ("dx", ctypes.c_double),
        ("op", ctypes.c_int32),
        ("ed_foil", ctypes.c_uint8),
        ("ed_holo", ctypes.c_uint8),
        ("ed_poly", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class _EvalContext(ctypes.Structure):
    _fields_ = [
        ("cards", _CardInfo * MAX_HAND),
        ("jokers", _JokerOp * MAX_JOKERS),
        ("hand_chips", ctypes.c_double * 12),
        ("hand_mult", ctypes.c_double * 12),
        ("hand_played_plus1", ctypes.c_double * 12),
        ("hand_played_this_round", ctypes.c_uint8 * 12),
        ("joker_flags", ctypes.c_uint32),
        ("banned_hand_mask", ctypes.c_uint32),
        ("n_cards", ctypes.c_int32),
        ("n_jokers", ctypes.c_int32),
        ("boss_psychic", ctypes.c_uint8),
        ("boss_eye_or_mouth", ctypes.c_uint8),
        ("boss_arm", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class _SelectResult(ctypes.Structure):
    _fields_ = [
        ("max_est", ctypes.c_double),
        ("n_cands", ctypes.c_int32),
        ("has_win", ctypes.c_int32),
        ("any_unbanned", ctypes.c_int32),
        ("win_len", ctypes.c_int32),
        ("win_sub", ctypes.c_int32 * 5),
        ("play_len", ctypes.c_int32),
        ("play_sub", ctypes.c_int32 * 5),
    ]


_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_INIT_DONE = False
_NATIVE_LOCK = threading.Lock()


def _load_native_lib() -> ctypes.CDLL | None:
    global _NATIVE_LIB, _NATIVE_INIT_DONE
    if _NATIVE_INIT_DONE:
        return _NATIVE_LIB
    with _NATIVE_LOCK:
        if _NATIVE_INIT_DONE:
            return _NATIVE_LIB
        here = Path(__file__).resolve().parent
        if sys.platform == "darwin":
            names = ("libfast_score.so", "libfast_score.dylib")
        else:
            names = ("libfast_score.so", "libfast_score.dylib")
        lib: ctypes.CDLL | None = None
        for name in names:
            cand = here / name
            if not cand.exists():
                continue
            try:
                loaded = ctypes.CDLL(str(cand))
                loaded.check_struct_sizes.argtypes = [
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ]
                loaded.check_struct_sizes.restype = ctypes.c_int32
                ok = loaded.check_struct_sizes(
                    ctypes.sizeof(_CardInfo),
                    ctypes.sizeof(_JokerOp),
                    ctypes.sizeof(_EvalContext),
                    ctypes.sizeof(_SelectResult),
                )
                if not ok:
                    continue

                loaded.init_straight_windows.argtypes = [
                    ctypes.c_int32, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int32,
                ]
                loaded.init_straight_windows.restype = None

                loaded.eval_single_subset.argtypes = [
                    ctypes.POINTER(_EvalContext),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                loaded.eval_single_subset.restype = None

                loaded.eval_and_select.argtypes = [
                    ctypes.POINTER(_EvalContext),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(_SelectResult),
                ]
                loaded.eval_and_select.restype = None

                # Populate exact reversed straight windows from stage2.tactics
                for mode, key in (
                    (0, (False, 5)),
                    (1, (False, 4)),
                    (2, (True, 5)),
                    (3, (True, 4)),
                ):
                    wins_rev = list(reversed(_STRAIGHT_WINS_CACHE[key]))
                    if len(wins_rev) > MAX_STRAIGHT_WINS:
                        loaded = None
                        break
                    arr = (ctypes.c_uint16 * len(wins_rev))()
                    for wi, win in enumerate(wins_rev):
                        m = 0
                        for r in win:
                            m |= (1 << r)
                        arr[wi] = m
                    loaded.init_straight_windows(mode, arr, len(wins_rev))

                if loaded is not None:
                    lib = loaded
                    break
            except OSError:
                continue

        _NATIVE_LIB = lib
        _NATIVE_INIT_DONE = True
        return _NATIVE_LIB


class _ThreadBufs(threading.local):
    def __init__(self) -> None:
        self.ctx = _EvalContext()
        self.res = _SelectResult()
        self.forced = (ctypes.c_int32 * 5)()
        self.rem_pool = (ctypes.c_int32 * 10)()
        self.play_cnt_lp = (ctypes.c_double * 5)()
        self.log_diff = (ctypes.c_double * MAX_HAND)()


_TLS = _ThreadBufs()


def _pack_context(obs: dict[str, Any], ctx: _EvalContext) -> bool:
    """Pack obs into ctx in-place. Returns False if unusual state requires Python fallback."""
    hand = obs.get("hand") or []
    n = len(hand)
    if n > MAX_HAND:
        return False

    all_jokers = obs.get("jokers") or []
    joker_flags = 0
    active_jokers: list[dict[str, Any]] = []
    for j in all_jokers:
        if not isinstance(j, dict):
            continue
        if j.get("debuff") or j.get("face_down"):
            continue
        active_jokers.append(j)
        k = j.get("key")
        if isinstance(k, str):
            bit = _JOKER_FLAG_MAP.get(k)
            if bit is not None:
                joker_flags |= bit

    n_jokers = len(active_jokers)
    if n_jokers > MAX_JOKERS:
        return False

    smeared = (joker_flags & _JF_SMEARED) != 0

    blind = obs.get("blind") or {}
    boss_key = str(blind.get("key") or "")
    boss_disabled = bool(blind.get("disabled"))
    is_psychic = (not boss_disabled) and (boss_key == "bl_psychic")
    is_flint = (not boss_disabled) and (boss_key == "bl_flint")
    is_arm = (not boss_disabled) and (boss_key == "bl_arm")
    is_eye_or_mouth = (not boss_disabled) and (boss_key == "bl_eye" or boss_key == "bl_mouth")

    banned_hand_mask = 0
    if not boss_disabled:
        if boss_key == "bl_eye":
            eye_set = set(blind.get("eye_hands") or [])
            if eye_set:
                for hi, hname in enumerate(HAND_TYPES):
                    if hname in eye_set:
                        banned_hand_mask |= (1 << hi)
        elif boss_key == "bl_mouth":
            mh = blind.get("mouth_hand")
            if mh is not None:
                for hi, hname in enumerate(HAND_TYPES):
                    if hname != mh:
                        banned_hand_mask |= (1 << hi)

    # Pack hand base chips/mult + played counts
    hands_info = obs.get("hands") or {}
    h_chips = ctx.hand_chips
    h_mult = ctx.hand_mult
    h_played1 = ctx.hand_played_plus1
    h_ptr = ctx.hand_played_this_round
    for hi, (hname, dc, dm) in enumerate(_DEFAULT_HAND_BASES_LIST):
        hd = hands_info.get(hname)
        if hd:
            ch = _f(hd.get("chips"), dc)
            mu = _f(hd.get("mult"), dm)
            h_played1[hi] = _f(hd.get("played"), 0.0) + 1.0
            h_ptr[hi] = 1 if _f(hd.get("played_this_round"), 0.0) >= 1.0 else 0
        else:
            ch = dc
            mu = dm
            h_played1[hi] = 1.0
            h_ptr[hi] = 0
        if is_flint:
            ch = max(1.0, math.floor(ch * 0.5 + 0.5))
            mu = max(1.0, math.floor(mu * 0.5 + 0.5))
        h_chips[hi] = ch
        h_mult[hi] = mu

    # Pack cards
    cards_arr = ctx.cards
    for i in range(n):
        c = hand[i]
        ci = cards_arr[i]
        fd = bool(c.get("face_down"))
        db = bool(c.get("debuff"))
        k = str(c.get("key") or "")
        is_stone = (k == "m_stone")
        is_active_stone = (not fd) and is_stone and (not db)
        r = RANK_TO_IDX.get(c.get("rank"))
        r_i = -1 if r is None else r

        if fd or is_active_stone:
            sm = 0
        elif k == "m_wild" and not db:
            sm = 15
        else:
            si = SUIT_TO_IDX.get(c.get("suit"))
            if si is None:
                sm = 0
            elif smeared:
                sm = 9 if (si == 0 or si == 3) else 6
            else:
                sm = 1 << si

        ci.face_down = 1 if fd else 0
        ci.debuff = 1 if db else 0
        ci.is_stone = 1 if is_stone else 0
        ci.is_active_stone = 1 if is_active_stone else 0
        ci.rank = r_i
        ci.suit_mask = sm

        if fd or db:
            ci.is_red_seal = 0
            ci.is_steel = 0
            ci.is_glass = 0
            ci.is_gold_or_blue = 0
            ci.add_chips = 0.0
            ci.add_mult = 0.0
            ci.c_xmult = 1.0
            ci.ed_xmult = 1.0
        else:
            seal = str(c.get("seal") or "")
            ci.is_red_seal = 1 if seal == "Red" else 0
            ci.is_steel = 1 if k == "m_steel" else 0
            ci.is_glass = 1 if k == "m_glass" else 0
            ci.is_gold_or_blue = 1 if (k == "m_gold" or seal == "Blue") else 0

            ab = c.get("ability") or {}
            c_chips = 50.0 if is_stone else (float(RANK_CHIPS[r_i]) if r_i >= 0 else 0.0)
            c_chips += _f(ab.get("perma_bonus"))
            if k == "m_bonus":
                c_chips += 30.0
            elif not is_stone:
                c_chips += _f(ab.get("bonus"))

            c_mult = 4.0 if k == "m_mult" else 0.0
            ed = str(c.get("edition") or "").lower()
            ed_chips = 50.0 if ed == "foil" else 0.0
            ed_mult = 10.0 if ed == "holo" else 0.0

            ci.add_chips = c_chips + ed_chips
            ci.add_mult = c_mult + ed_mult
            ci.c_xmult = 2.0 if k == "m_glass" else 1.0
            ci.ed_xmult = 1.5 if ed == "polychrome" else 1.0

    # Pack active jokers in left-to-right order
    if n_jokers > 0:
        cr = obs.get("current_round") or {}
        game = obs.get("game") or {}
        discards_left = _f(cr.get("discards_left"), 0.0)
        dollars = _f(game.get("dollars"), 0.0)
        hands_left_f = _f(cr.get("hands_left"), 1.0)
        jokers_arr = ctx.jokers
        for ji, j in enumerate(active_jokers):
            jo = jokers_arr[ji]
            jk = str(j.get("key") or "")
            ed = str(j.get("edition") or "").lower()
            jo.ed_foil = 1 if ed == "foil" else 0
            jo.ed_holo = 1 if ed == "holo" else 0
            jo.ed_poly = 1 if ed == "polychrome" else 0

            spec = _STATIC_JOKER_OPS.get(jk)
            if spec is not None:
                jo.op, jo.dc, jo.dm, jo.dx = spec
                continue

            # Dynamic subset-independent jokers
            op = OP_NONE
            dc = 0.0
            dm = 0.0
            dx = 1.0
            if jk == "j_mystic_summit":
                if discards_left == 0:
                    op, dm = OP_CONST, 15.0
            elif jk == "j_banner":
                op, dc = OP_CONST, 30.0 * discards_left
            elif jk == "j_bull":
                op, dc = OP_CONST, max(0.0, 2.0 * dollars)
            elif jk == "j_bootstraps":
                op, dm = OP_CONST, max(0.0, 2.0 * math.floor(dollars / 5.0))
            elif jk == "j_abstract":
                op, dm = OP_CONST, 3.0 * len(all_jokers)
            elif jk == "j_blue_joker":
                op, dc = OP_CONST, 2.0 * _f(obs.get("deck_size"), 0.0)
            elif jk == "j_acrobat":
                if hands_left_f <= 1.0:
                    op, dx = OP_CONST, 3.0
            elif jk == "j_stencil":
                slots = max(1, int(_f(game.get("joker_slots"), 5)))
                non_st = sum(1 for jj in all_jokers if isinstance(jj, dict) and jj.get("key") != "j_stencil")
                op, dx = OP_CONST, max(1.0, float(slots - non_st))
            else:
                ab = j.get("ability") or {}
                ex = ab.get("extra")
                if jk == "j_square" or jk == "j_castle" or jk == "j_ice_cream":
                    if isinstance(ex, dict):
                        op, dc = OP_CONST, max(0.0, _f(ex.get("chips")))
                elif jk == "j_runner":
                    op, dc = OP_CONST, max(0.0, _f(ex.get("chips")) if isinstance(ex, dict) else 0.0)
                elif jk in _UNCOND_MULT_JOKERS:
                    m_val = _f(ab.get("mult"))
                    if m_val > 0:
                        op, dm = OP_CONST, m_val
                elif jk in _UNCOND_XMULT_JOKERS:
                    xm_val = _f(ab.get("x_mult"), 1.0)
                    if xm_val > 1.0:
                        op, dx = OP_CONST, xm_val

            jo.op = op
            jo.dc = dc
            jo.dm = dm
            jo.dx = dx

    ctx.joker_flags = joker_flags
    ctx.banned_hand_mask = banned_hand_mask
    ctx.n_cards = n
    ctx.n_jokers = n_jokers
    ctx.boss_psychic = 1 if is_psychic else 0
    ctx.boss_eye_or_mouth = 1 if is_eye_or_mouth else 0
    ctx.boss_arm = 1 if is_arm else 0
    return True


def estimate_play_score_fast(
    obs: dict[str, Any],
    idxs: tuple[int, ...] | list[int],
) -> tuple[float, float, str, bool]:
    """Native single-subset scorer matching stage2.tactics.estimate_play_score (for testing)."""
    lib = _load_native_lib()
    if lib is None:
        from stage2.tactics import estimate_play_score
        return estimate_play_score(obs, tuple(idxs))
    ctx = _TLS.ctx
    if not _pack_context(obs, ctx):
        from stage2.tactics import estimate_play_score
        return estimate_play_score(obs, tuple(idxs))
    sub_len = len(idxs)
    sub_arr = (ctypes.c_int32 * max(1, sub_len))()
    for i, v in enumerate(idxs):
        sub_arr[i] = int(v)
    out_est = ctypes.c_double(0.0)
    out_cons = ctypes.c_double(0.0)
    out_htype = ctypes.c_int32(0)
    out_banned = ctypes.c_int32(0)
    lib.eval_single_subset(
        ctypes.byref(ctx),
        sub_arr,
        sub_len,
        ctypes.byref(out_est),
        ctypes.byref(out_cons),
        ctypes.byref(out_htype),
        ctypes.byref(out_banned),
    )
    return float(out_est.value), float(out_cons.value), HAND_TYPES[int(out_htype.value)], bool(out_banned.value)


class FastTactics(Tactics):
    """Drop-in semantically identical C++17-accelerated subclass of stage2.tactics.Tactics."""

    def __init__(self, ckpt_path: str | Path | None = None, *, require_native: bool = False) -> None:
        super().__init__(ckpt_path=ckpt_path)
        self._lib = _load_native_lib()
        self.native_loaded: bool = self._lib is not None
        if require_native and not self.native_loaded:
            raise RuntimeError(
                "FastTactics native library libfast_score.so not found or failed to load. "
                "Build with: g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC "
                "stage3/fast_score.cpp -o stage3/libfast_score.so"
            )

    def choose(self, obs: dict[str, Any], legal: list[list[Any]]) -> list[Any]:
        """Choose a valid ['PlayHand', [idxs]] or ['Discard', [idxs]] identically to Tactics.choose."""
        lib = self._lib
        if lib is None:
            return super().choose(obs, legal)

        hand = obs.get("hand") or []
        n = len(hand)
        if n == 0:
            return ["PlayHand", []]
        if n > MAX_HAND:
            return super().choose(obs, legal)

        bufs = _TLS
        ctx = bufs.ctx
        if not _pack_context(obs, ctx):
            return super().choose(obs, legal)

        can_disc = can_discard_from_obs(obs, legal)
        forced_idxs = [i for i, c in enumerate(hand) if c.get("forced")]
        exact_five_play = (ctx.boss_psychic != 0) and (n >= 5)

        act_logits, cnt_logits, card_logits = self._predict_logits(obs, can_disc)
        if can_disc:
            m = max(float(act_logits[0]), float(act_logits[1]))
            p_play = math.exp(float(act_logits[0]) - m)
            p_disc = math.exp(float(act_logits[1]) - m)
            prob_discard = p_disc / (p_play + p_disc)
        else:
            prob_discard = 0.0

        play_cnt_l = cnt_logits[0]
        play_card_l = card_logits[:, 0]
        play_cnt_lp = play_cnt_l - np.log(np.sum(np.exp(play_cnt_l - np.max(play_cnt_l)))) - np.max(play_cnt_l)
        log_p1 = -np.logaddexp(0.0, -play_card_l)
        log_p0 = -np.logaddexp(0.0, play_card_l)
        sum_log_p0 = float(np.sum(log_p0))

        # Exact candidate pool setup matching _enumerate_candidates
        forced_sorted = forced_idxs[:5]
        if forced_sorted:
            forced_set = set(forced_sorted)
            rem_pool = [i for i in range(n) if i not in forced_set]
        else:
            rem_pool = list(range(n))

        k_min = max(1, len(forced_sorted))
        k_max = min(5, n)
        if exact_five_play:
            k_min = 5
            k_max = 5

        if len(rem_pool) > 10:
            rem_pool = sorted(rem_pool, key=lambda i: float(play_card_l[i]), reverse=True)[:10]
            rem_pool.sort()

        forced_arr = bufs.forced
        n_forced = len(forced_sorted)
        for i in range(n_forced):
            forced_arr[i] = forced_sorted[i]

        rem_arr = bufs.rem_pool
        n_rem = len(rem_pool)
        for i in range(n_rem):
            rem_arr[i] = rem_pool[i]

        cnt_lp_arr = bufs.play_cnt_lp
        for i in range(5):
            cnt_lp_arr[i] = float(play_cnt_lp[i])

        log_diff_np = log_p1 - log_p0
        log_diff_arr = bufs.log_diff
        for i in range(n):
            log_diff_arr[i] = float(log_diff_np[i])

        blind = obs.get("blind") or {}
        game = obs.get("game") or {}
        cr = obs.get("current_round") or {}
        blind_chips = max(1.0, _f(blind.get("chips"), 300.0))
        cur_chips = max(0.0, _f(game.get("chips"), 0.0))
        needed = max(0.0, blind_chips - cur_chips)
        hands_left = int(_f(cr.get("hands_left"), 1.0))
        score_weight = 3.2 if hands_left <= 1 else 2.2

        res = bufs.res
        lib.eval_and_select(
            ctypes.byref(ctx),
            forced_arr,
            n_forced,
            rem_arr,
            n_rem,
            k_min,
            k_max,
            MAX_SUBSETS,
            cnt_lp_arr,
            log_diff_arr,
            sum_log_p0,
            needed,
            score_weight,
            ctypes.byref(res),
        )

        if res.n_cands == 0:
            fallback = sorted(set(forced_idxs[:5])) or [0]
            return ["PlayHand", fallback]

        # Safeguard 1: Immediately play a safely estimated winning hand!
        if res.has_win:
            return ["PlayHand", [res.win_sub[i] for i in range(res.win_len)]]

        # Safeguard 2: If every PlayHand candidate is banned (Eye/Mouth) and Discard is legal, Discard!
        if (not res.any_unbanned) and can_disc:
            disc_idxs = _select_discard_indices(n, forced_idxs, cnt_logits[1], card_logits[:, 1])
            return ["Discard", disc_idxs]

        # Decide Discard vs PlayHand using neural policy + light tactical guard
        choose_discard = False
        if can_disc:
            if prob_discard >= 0.5:
                choose_discard = True
            elif hands_left == 1 and res.max_est < needed * 0.70 and prob_discard >= 0.22:
                choose_discard = True

        if choose_discard:
            disc_idxs = _select_discard_indices(n, forced_idxs, cnt_logits[1], card_logits[:, 1])
            return ["Discard", disc_idxs]

        return ["PlayHand", [res.play_sub[i] for i in range(res.play_len)]]
