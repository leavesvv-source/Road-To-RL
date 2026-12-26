#!/usr/bin/env python3
"""Tactical PlayHand/Discard BC policy + visible-only safeguards for Balatro blue-8."""
from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
RANK_CHIPS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11)

SUITS = ("Spades", "Hearts", "Diamonds", "Clubs")
SUIT_TO_IDX = {s: i for i, s in enumerate(SUITS)}

ENHANCEMENTS = (
    "m_bonus", "m_mult", "m_wild", "m_glass",
    "m_steel", "m_stone", "m_gold", "m_lucky",
)
ENH_TO_IDX = {e: i for i, e in enumerate(ENHANCEMENTS)}

EDITIONS = ("foil", "holo", "polychrome", "negative")
ED_TO_IDX = {e: i for i, e in enumerate(EDITIONS)}

SEALS = ("Red", "Blue", "Gold", "Purple")
SEAL_TO_IDX = {s: i for i, s in enumerate(SEALS)}

HAND_TYPES = (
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
HAND_TYPE_TO_IDX = {h: i for i, h in enumerate(HAND_TYPES)}

DEFAULT_HAND_BASE: dict[str, tuple[int, int]] = {
    "High Card": (5, 1),
    "Pair": (10, 2),
    "Two Pair": (20, 2),
    "Three of a Kind": (30, 3),
    "Straight": (30, 4),
    "Flush": (35, 4),
    "Full House": (40, 4),
    "Four of a Kind": (60, 7),
    "Straight Flush": (100, 8),
    "Five of a Kind": (120, 12),
    "Flush House": (140, 14),
    "Flush Five": (160, 16),
}

BOSS_KEYS = (
    "bl_psychic", "bl_eye", "bl_mouth", "bl_needle", "bl_flint", "bl_water",
    "bl_hook", "bl_final_bell", "bl_serpent", "bl_arm", "bl_tooth", "bl_ox",
    "bl_fish", "bl_house", "bl_mark", "bl_wheel",
)
BOSS_TO_IDX = {b: i for i, b in enumerate(BOSS_KEYS)}

TACTICAL_JOKERS = (
    "j_four_fingers", "j_shortcut", "j_smeared", "j_splash", "j_half",
    "j_stencil", "j_green_joker", "j_ride_the_bus", "j_supernova", "j_card_sharp",
    "j_baron", "j_mime", "j_photograph", "j_hanging_chad", "j_dna",
    "j_trading", "j_sixth_sense", "j_burnt", "j_yorick", "j_castle",
    "j_mail", "j_hit_the_road", "j_faceless", "j_ramen", "j_banner",
    "j_mystic_summit", "j_delayed_grat", "j_square", "j_trousers", "j_obelisk",
    "j_blackboard", "j_raised_fist",
)
TACTICAL_JOKER_TO_IDX = {j: i for i, j in enumerate(TACTICAL_JOKERS)}

JOKER_BUCKETS = 256
BOSS_BUCKETS = 64

# Feature dimensions (kept explicit for checkpoint validation)
# Card: 5 status + 13 rank_oh + 8 num_vals + 4 suit_oh + 8 enh + 4 ed + 4 seal + 14 synergy = 60
CARD_DIM = 60
# Global: 16 core + 16 boss_flags + 48 hand_levels(12*4) + 12 hand_summary + 38 joker_summary = 130
GLOBAL_DIM = 130


def hbucket(tag: str, val: str, mod: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{tag}:{val}".encode(), digest_size=8).digest(), "little") % mod


def _f(v: Any, default: float = 0.0) -> float:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else default
    return default


def _active_joker_keys(obs: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for j in obs.get("jokers") or []:
        if not isinstance(j, dict):
            continue
        if j.get("debuff") or j.get("face_down"):
            continue
        k = j.get("key")
        if isinstance(k, str):
            out.add(k)
    return out


def _effective_suits(card: dict[str, Any], smeared: bool) -> int:
    """Bitmask of suits (S=1, H=2, D=4, C=8) for a visible non-stone card."""
    if card.get("face_down"):
        return 0
    if card.get("key") == "m_stone" and not card.get("debuff"):
        return 0
    if card.get("key") == "m_wild" and not card.get("debuff"):
        return 0b1111
    s = SUIT_TO_IDX.get(card.get("suit"))
    if s is None:
        return 0
    if smeared:
        # Spades(0)+Clubs(3) = black; Hearts(1)+Diamonds(2) = red
        return 0b1001 if s in (0, 3) else 0b0110
    return 1 << s


def _straight_windows(shortcut: bool, length: int) -> list[tuple[int, ...]]:
    """All rank-index patterns forming a straight of size `length` (4 or 5).
    Rank indices: 0='2' .. 12='A'. Ace can also act as -1 (low ace)."""
    if not shortcut:
        wins = []
        # Wheel: A(12), 2(0), 3(1), 4(2) [, 5(3)]
        wheel = (12,) + tuple(range(length - 1))
        wins.append(wheel)
        for start in range(0, 13 - length + 1):
            wins.append(tuple(range(start, start + length)))
        return wins
    # Shortcut allows gaps of 1 between consecutive ranks
    ranks_ext = [-1] + list(range(13))  # -1 represents Ace low
    wins_set: set[tuple[int, ...]] = set()

    def dfs(path: list[int]) -> None:
        if len(path) == length:
            mapped = tuple(12 if x == -1 else x for x in path)
            if len(set(mapped)) == length:
                wins_set.add(mapped)
            return
        last = path[-1]
        for step in (1, 2):
            nxt = last + step
            if nxt <= 12:
                path.append(nxt)
                dfs(path)
                path.pop()

    for r0 in ranks_ext:
        dfs([r0])
    return sorted(wins_set)


_STRAIGHT_WINS_CACHE: dict[tuple[bool, int], list[tuple[int, ...]]] = {
    (False, 5): _straight_windows(False, 5),
    (False, 4): _straight_windows(False, 4),
    (True, 5): _straight_windows(True, 5),
    (True, 4): _straight_windows(True, 4),
}


def can_discard_from_obs(obs: dict[str, Any], legal: list[list[Any]] | None) -> bool:
    cr = obs.get("current_round") or {}
    hand = obs.get("hand") or []
    if len(hand) == 0 or int(_f(cr.get("discards_left"), 0)) <= 0:
        return False
    if legal is None:
        return True
    return any(isinstance(a, (list, tuple)) and len(a) >= 1 and a[0] == "Discard" for a in legal)


def extract_features(
    obs: dict[str, Any],
    can_discard: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract permutation-equivariant card features & global features from public player_view ONLY."""
    hand = obs.get("hand") or []
    n = len(hand)
    jkeys = _active_joker_keys(obs)
    smeared = "j_smeared" in jkeys
    four_fingers = "j_four_fingers" in jkeys
    shortcut = "j_shortcut" in jkeys
    min_sf = 4 if four_fingers else 5

    # Gather visible ranks and suits
    ranks: list[int | None] = []
    suit_masks: list[int] = []
    rank_counts = [0] * 13
    suit_counts = [0, 0, 0, 0]
    n_face_down = 0
    n_debuff = 0
    n_forced = 0
    n_steel = 0
    n_gold = 0
    n_blue_seal = 0
    n_purple_seal = 0

    for c in hand:
        fd = bool(c.get("face_down"))
        db = bool(c.get("debuff"))
        fc = bool(c.get("forced"))
        k = str(c.get("key") or "")
        seal = str(c.get("seal") or "")
        if fd:
            n_face_down += 1
        if db:
            n_debuff += 1
        if fc:
            n_forced += 1
        if not fd and not db:
            if k == "m_steel":
                n_steel += 1
            elif k == "m_gold":
                n_gold += 1
            if seal == "Blue":
                n_blue_seal += 1
            elif seal == "Purple":
                n_purple_seal += 1

        is_stone = (not fd) and (k == "m_stone") and (not db)
        r = None if (fd or is_stone) else RANK_TO_IDX.get(c.get("rank"))
        sm = _effective_suits(c, smeared)
        ranks.append(r)
        suit_masks.append(sm)
        if r is not None:
            rank_counts[r] += 1
        for si in range(4):
            if sm & (1 << si):
                suit_counts[si] += 1

    # Rank multiplicity structure
    nonzero_rc = sorted([(cnt, r) for r, cnt in enumerate(rank_counts) if cnt > 0], reverse=True)
    max_rc = nonzero_rc[0][0] if nonzero_rc else 0
    top_rank = nonzero_rc[0][1] if nonzero_rc else -1
    sec_rank = nonzero_rc[1][1] if len(nonzero_rc) >= 2 and nonzero_rc[1][0] >= 2 else -1
    n_pairs = sum(1 for cnt in rank_counts if cnt >= 2)

    # Suit structure
    max_sc = max(suit_counts) if suit_counts else 0
    dom_suit = int(np.argmax(suit_counts)) if max_sc > 0 else -1

    # Straight membership per rank
    present_ranks = {r for r in ranks if r is not None}
    in_full_straight = [False] * 13
    in_draw_straight = [False] * 13
    best_win_cov = [0] * 13
    has_straight = False
    for win in _STRAIGHT_WINS_CACHE[(shortcut, min_sf)]:
        hit = sum(1 for r in win if r in present_ranks)
        if hit >= min_sf:
            has_straight = True
            for r in win:
                in_full_straight[r] = True
        if hit >= min_sf - 1:
            for r in win:
                if r in present_ranks:
                    in_draw_straight[r] = True
        for r in win:
            if r in present_ranks and hit > best_win_cov[r]:
                best_win_cov[r] = hit

    # Straight-flush membership per card
    in_sf = [False] * n
    for si in range(4):
        s_ranks = {ranks[i] for i in range(n) if ranks[i] is not None and (suit_masks[i] & (1 << si))}
        if len(s_ranks) >= min_sf:
            for win in _STRAIGHT_WINS_CACHE[(shortcut, min_sf)]:
                if all(r in s_ranks for r in win):
                    win_set = set(win)
                    for i in range(n):
                        if ranks[i] in win_set and (suit_masks[i] & (1 << si)):
                            in_sf[i] = True

    card_feats = np.zeros((n, CARD_DIM), dtype=np.float32)
    for i, c in enumerate(hand):
        fd = bool(c.get("face_down"))
        db = bool(c.get("debuff"))
        fc = bool(c.get("forced"))
        k = str(c.get("key") or "")
        is_stone = (not fd) and (k == "m_stone")
        is_wild = (not fd) and (k == "m_wild")
        ab = c.get("ability") or {}
        r = ranks[i]
        sm = suit_masks[i]

        off = 0
        # 5 status
        card_feats[i, 0] = float(fd)
        card_feats[i, 1] = float(db)
        card_feats[i, 2] = float(fc)
        card_feats[i, 3] = float(is_stone)
        card_feats[i, 4] = float(is_wild)
        off = 5

        # 13 rank one-hot
        if r is not None:
            card_feats[i, off + r] = 1.0
        off += 13

        # 8 numeric values
        base_chips = 0.0
        if not fd and not db:
            if is_stone:
                base_chips = 50.0
            elif r is not None:
                base_chips = float(RANK_CHIPS[r])
        rank_norm = (r + 1) / 13.0 if r is not None else 0.0
        card_feats[i, off + 0] = rank_norm
        card_feats[i, off + 1] = base_chips / 50.0
        card_feats[i, off + 2] = (_f(ab.get("perma_bonus")) + _f(ab.get("bonus"))) / 50.0
        card_feats[i, off + 3] = _f(ab.get("mult")) / 20.0
        card_feats[i, off + 4] = max(0.0, _f(ab.get("x_mult"), 1.0) - 1.0) / 2.0
        card_feats[i, off + 5] = _f(ab.get("h_mult")) / 20.0
        card_feats[i, off + 6] = max(0.0, _f(ab.get("h_x_mult"), 0.0) - 1.0) / 2.0 if _f(ab.get("h_x_mult"), 0.0) > 1.0 else 0.0
        card_feats[i, off + 7] = float(r is not None and r in (9, 10, 11))  # face card J/Q/K
        off += 8

        # 4 suit one-hot (wild sets all 4; smeared keeps card's own suit or effective)
        for si in range(4):
            if sm & (1 << si):
                card_feats[i, off + si] = 1.0
        off += 4

        # 8 enhancements
        ei = ENH_TO_IDX.get(k)
        if not fd and ei is not None:
            card_feats[i, off + ei] = 1.0
        off += 8

        # 4 editions
        edi = ED_TO_IDX.get(str(c.get("edition") or "").lower())
        if not fd and edi is not None:
            card_feats[i, off + edi] = 1.0
        off += 4

        # 4 seals
        sei = SEAL_TO_IDX.get(str(c.get("seal") or ""))
        if not fd and sei is not None:
            card_feats[i, off + sei] = 1.0
        off += 4

        # 14 synergy features (rank/suit multiplicity, pair/straight/flush)
        rc = rank_counts[r] if r is not None else 0
        my_sc = max((suit_counts[si] for si in range(4) if sm & (1 << si)), default=0)
        card_feats[i, off + 0] = rc / 5.0
        card_feats[i, off + 1] = float(rc >= 2)
        card_feats[i, off + 2] = float(rc >= 3)
        card_feats[i, off + 3] = float(rc >= 4)
        card_feats[i, off + 4] = float(r is not None and r == top_rank and rc >= 2)
        card_feats[i, off + 5] = float(r is not None and r == sec_rank)
        card_feats[i, off + 6] = my_sc / 5.0
        card_feats[i, off + 7] = float(my_sc >= min_sf)
        card_feats[i, off + 8] = float(my_sc == min_sf - 1)
        card_feats[i, off + 9] = float(dom_suit >= 0 and bool(sm & (1 << dom_suit)))
        card_feats[i, off + 10] = float(r is not None and in_full_straight[r])
        card_feats[i, off + 11] = float(r is not None and in_draw_straight[r])
        card_feats[i, off + 12] = (best_win_cov[r] / float(min_sf)) if r is not None else 0.0
        card_feats[i, off + 13] = float(in_sf[i])
        off += 14
        assert off == CARD_DIM

    # Global features
    g_feats = np.zeros((GLOBAL_DIM,), dtype=np.float32)
    game = obs.get("game") or {}
    cr = obs.get("current_round") or {}
    blind = obs.get("blind") or {}
    hands_info = obs.get("hands") or {}

    blind_chips = max(1.0, _f(blind.get("chips"), 300.0))
    cur_chips = max(0.0, _f(game.get("chips"), 0.0))
    rem_chips = max(0.0, blind_chips - cur_chips)
    hands_left = _f(cr.get("hands_left"), 1.0)
    discards_left = _f(cr.get("discards_left"), 0.0)
    boss_key = str(blind.get("key") or "none")
    boss_disabled = bool(blind.get("disabled"))
    is_boss = bool(blind.get("boss")) and not boss_disabled

    off = 0
    # 16 core progress/resource features
    g_feats[off + 0] = math.log1p(blind_chips) / 15.0
    g_feats[off + 1] = math.log1p(cur_chips) / 15.0
    g_feats[off + 2] = math.log1p(rem_chips) / 15.0
    g_feats[off + 3] = min(2.0, rem_chips / blind_chips)
    g_feats[off + 4] = math.log1p(rem_chips / max(1.0, hands_left)) / 15.0
    g_feats[off + 5] = hands_left / 5.0
    g_feats[off + 6] = float(hands_left <= 1.0)
    g_feats[off + 7] = discards_left / 5.0
    g_feats[off + 8] = float(can_discard)
    g_feats[off + 9] = n / 10.0
    g_feats[off + 10] = _f(obs.get("deck_size"), 40.0) / 52.0
    g_feats[off + 11] = _f(game.get("ante"), 1.0) / 8.0
    g_feats[off + 12] = _f(game.get("round"), 1.0) / 24.0
    g_feats[off + 13] = min(3.0, _f(game.get("dollars"), 0.0) / 30.0)
    g_feats[off + 14] = float(is_boss)
    g_feats[off + 15] = float(boss_disabled)
    off += 16

    # 16 boss one-hot flags (only active if not disabled)
    if not boss_disabled:
        bi = BOSS_TO_IDX.get(boss_key)
        if bi is not None:
            g_feats[off + bi] = 1.0
    off += 16

    # 48 hand level/chips/mult/banned features (12 * 4)
    eye_hands = set(blind.get("eye_hands") or []) if (not boss_disabled and boss_key == "bl_eye") else set()
    mouth_hand = blind.get("mouth_hand") if (not boss_disabled and boss_key == "bl_mouth") else None
    for hi, hname in enumerate(HAND_TYPES):
        hd = hands_info.get(hname) or {}
        dc, dm = DEFAULT_HAND_BASE[hname]
        lv = _f(hd.get("level"), 1.0)
        hc = max(1.0, _f(hd.get("chips"), float(dc)))
        hm = max(1.0, _f(hd.get("mult"), float(dm)))
        banned = (hname in eye_hands) or (mouth_hand is not None and mouth_hand != hname)
        base = off + hi * 4
        g_feats[base + 0] = min(3.0, lv / 10.0)
        g_feats[base + 1] = math.log1p(hc) / 7.0
        g_feats[base + 2] = math.log1p(hm) / 5.0
        g_feats[base + 3] = float(banned)
    off += 48

    # 12 hand summary features
    g_feats[off + 0] = max_rc / 5.0
    g_feats[off + 1] = n_pairs / 4.0
    g_feats[off + 2] = max_sc / 5.0
    g_feats[off + 3] = float(max_sc >= min_sf)
    g_feats[off + 4] = float(has_straight)
    g_feats[off + 5] = float(any(in_sf))
    g_feats[off + 6] = n_face_down / max(1.0, float(n))
    g_feats[off + 7] = n_debuff / max(1.0, float(n))
    g_feats[off + 8] = float(n_forced > 0)
    g_feats[off + 9] = n_steel / 5.0
    g_feats[off + 10] = (n_gold + n_blue_seal) / 5.0
    g_feats[off + 11] = n_purple_seal / 5.0
    off += 12

    # 38 joker summary features: 32 tactical joker flags + 6 numeric aggregates
    jokers = obs.get("jokers") or []
    j_ids: list[int] = []
    j_active = 0
    j_chips_sum = 0.0
    j_mult_sum = 0.0
    j_xmult_log = 0.0
    for j in jokers:
        if not isinstance(j, dict):
            continue
        fd = bool(j.get("face_down"))
        db = bool(j.get("debuff"))
        jk = str(j.get("key") or "__face_down__") if not fd else "__face_down__"
        j_ids.append(1 + hbucket("joker", jk, JOKER_BUCKETS))
        if fd or db:
            continue
        j_active += 1
        ti = TACTICAL_JOKER_TO_IDX.get(jk)
        if ti is not None:
            g_feats[off + ti] = 1.0
        ab = j.get("ability") or {}
        j_chips_sum += max(0.0, _f(ab.get("t_chips")))
        ex = ab.get("extra")
        if isinstance(ex, dict):
            j_chips_sum += max(0.0, _f(ex.get("chips")))
        j_mult_sum += max(0.0, _f(ab.get("mult"))) + max(0.0, _f(ab.get("t_mult")))
        xm = _f(ab.get("x_mult"), 1.0)
        if xm > 1.0:
            j_xmult_log += math.log(xm)
        ed = str(j.get("edition") or "").lower()
        if ed == "foil":
            j_chips_sum += 50.0
        elif ed == "holo":
            j_mult_sum += 10.0
        elif ed == "polychrome":
            j_xmult_log += math.log(1.5)
    off += 32

    g_feats[off + 0] = len(jokers) / 5.0
    g_feats[off + 1] = j_active / 5.0
    g_feats[off + 2] = math.log1p(j_chips_sum) / 7.0
    g_feats[off + 3] = math.log1p(j_mult_sum) / 6.0
    g_feats[off + 4] = min(5.0, j_xmult_log) / 5.0
    g_feats[off + 5] = len(obs.get("consumables") or []) / 2.0
    off += 6
    assert off == GLOBAL_DIM

    joker_ids = np.array(j_ids if j_ids else [0], dtype=np.int32)
    boss_id = 0 if boss_disabled else (1 + hbucket("boss", boss_key, BOSS_BUCKETS))
    return card_feats, g_feats, joker_ids, boss_id


class SetBlock(nn.Module):
    """Fast permutation-equivariant self-attention block over hand cards."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor, card_mask: torch.Tensor) -> torch.Tensor:
        # card_mask: [B, N] bool, True = valid card
        h = self.norm1(x)
        # key_padding_mask: True = ignore
        a, _ = self.attn(h, h, h, key_padding_mask=~card_mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.norm2(x))
        return x * card_mask.unsqueeze(-1).to(x.dtype)


class TacticsNet(nn.Module):
    """Joint Play/Discard + Card Count + Per-Card Selection policy."""

    def __init__(self, d_model: int = 128, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_model = d_model
        self.joker_emb = nn.Embedding(JOKER_BUCKETS + 1, 24, padding_idx=0)
        self.boss_emb = nn.Embedding(BOSS_BUCKETS + 1, 16, padding_idx=0)

        self.drop = nn.Dropout(dropout)
        self.global_enc = nn.Sequential(
            nn.Linear(GLOBAL_DIM + 24 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.card_in = nn.Sequential(
            nn.Linear(CARD_DIM + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([SetBlock(d_model, heads=n_heads, dropout=dropout) for _ in range(n_layers)])

        self.ctx_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Action head: 0=PlayHand, 1=Discard
        self.act_head = nn.Linear(d_model, 2)
        # Count head conditioned on action kind: outputs [B, 2, 5] for k=1..5
        self.cnt_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 10),
        )
        # Per-card selection head conditioned on action kind: outputs [B, N, 2]
        self.card_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def forward(
        self,
        card_x: torch.Tensor,      # [B, N, CARD_DIM]
        card_mask: torch.Tensor,   # [B, N] bool
        glob_x: torch.Tensor,      # [B, GLOBAL_DIM]
        joker_ids: torch.Tensor,   # [B, J] int64
        boss_id: torch.Tensor,     # [B] int64
        can_discard: torch.Tensor, # [B] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        j_mask = (joker_ids != 0).unsqueeze(-1).to(glob_x.dtype)
        j_pool = (self.joker_emb(joker_ids) * j_mask).sum(dim=1) / j_mask.sum(dim=1).clamp(min=1.0)
        b_e = self.boss_emb(boss_id)
        g_e = self.global_enc(torch.cat([glob_x, j_pool, b_e], dim=-1))  # [B, D]

        n = card_x.size(1)
        g_exp = g_e.unsqueeze(1).expand(-1, n, -1)
        h = self.card_in(torch.cat([card_x, g_exp], dim=-1)) * card_mask.unsqueeze(-1).to(card_x.dtype)
        for blk in self.blocks:
            h = blk(h, card_mask)

        # Masked mean & max pool
        m_f = card_mask.unsqueeze(-1).to(h.dtype)
        h_mean = h.sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        h_max = h.masked_fill(~card_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(card_mask.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))

        ctx = self.ctx_proj(torch.cat([g_e, h_mean, h_max], dim=-1))  # [B, D]

        act_logits = self.act_head(ctx)  # [B, 2]
        act_logits = act_logits.clone()
        act_logits[:, 1] = act_logits[:, 1].masked_fill(~can_discard, -1e9)

        cnt_logits = self.cnt_head(ctx).view(-1, 2, 5)  # [B, 2, 5]
        ctx_exp = ctx.unsqueeze(1).expand(-1, n, -1)
        card_logits = self.card_head(torch.cat([h, ctx_exp], dim=-1))  # [B, N, 2]
        return act_logits, cnt_logits, card_logits


# ---------------------------------------------------------------------------
# Visible-only Balatro poker hand evaluator & conservative nominal scorer
# ---------------------------------------------------------------------------

def _eval_subset_hand(
    hand: list[dict[str, Any]],
    idxs: tuple[int, ...],
    four_fingers: bool,
    shortcut: bool,
    smeared: bool,
    splash: bool,
) -> tuple[str, list[int]]:
    """Evaluate poker hand type and scoring local positions (subset of `idxs`) using visible info ONLY."""
    min_sf = 4 if four_fingers else 5
    # Classify visible, non-stone cards
    ranks_pos: dict[int, list[int]] = {}
    suit_pos: list[list[int]] = [[], [], [], []]
    stone_idxs: list[int] = []
    valid_idxs: list[int] = []

    for idx in idxs:
        c = hand[idx]
        fd = bool(c.get("face_down"))
        db = bool(c.get("debuff"))
        k = str(c.get("key") or "")
        if fd:
            continue
        if k == "m_stone" and not db:
            stone_idxs.append(idx)
            continue
        r = RANK_TO_IDX.get(c.get("rank"))
        if r is not None:
            ranks_pos.setdefault(r, []).append(idx)
            valid_idxs.append(idx)
        sm = _effective_suits(c, smeared)
        for si in range(4):
            if sm & (1 << si):
                suit_pos[si].append(idx)

    # Flush check
    flush_idxs: list[int] = []
    for si in range(4):
        if len(suit_pos[si]) >= min_sf and len(suit_pos[si]) > len(flush_idxs):
            flush_idxs = suit_pos[si]
    has_flush = len(flush_idxs) >= min_sf

    # Straight check (among played ranks)
    straight_idxs: list[int] = []
    if len(ranks_pos) >= min_sf:
        # Check highest-value straight first
        for win in reversed(_STRAIGHT_WINS_CACHE[(shortcut, min_sf)]):
            if all(r in ranks_pos for r in win):
                # Include all played cards whose rank is in the straight
                s_set = set(win)
                straight_idxs = [idx for idx in idxs if (not hand[idx].get("face_down")) and not (hand[idx].get("key") == "m_stone" and not hand[idx].get("debuff")) and RANK_TO_IDX.get(hand[idx].get("rank")) in s_set]
                break
    has_straight = len(straight_idxs) >= min_sf

    # Rank groups sorted by (count desc, rank desc)
    groups = sorted(ranks_pos.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)
    c0 = len(groups[0][1]) if groups else 0
    c1 = len(groups[1][1]) if len(groups) >= 2 else 0

    if c0 >= 5 and has_flush:
        htype = "Flush Five"
        scoring = list(groups[0][1])
    elif c0 >= 3 and c1 >= 2 and has_flush:
        htype = "Flush House"
        scoring = groups[0][1] + groups[1][1]
    elif c0 >= 5:
        htype = "Five of a Kind"
        scoring = list(groups[0][1])
    elif has_flush and has_straight:
        htype = "Straight Flush"
        scoring = sorted(set(flush_idxs) | set(straight_idxs))
    elif c0 >= 4:
        htype = "Four of a Kind"
        scoring = list(groups[0][1])
    elif c0 >= 3 and c1 >= 2:
        htype = "Full House"
        scoring = groups[0][1] + groups[1][1]
    elif has_flush:
        htype = "Flush"
        scoring = list(flush_idxs)
    elif has_straight:
        htype = "Straight"
        scoring = list(straight_idxs)
    elif c0 >= 3:
        htype = "Three of a Kind"
        scoring = list(groups[0][1])
    elif c0 >= 2 and c1 >= 2:
        htype = "Two Pair"
        scoring = groups[0][1] + groups[1][1]
    elif c0 >= 2:
        htype = "Pair"
        scoring = list(groups[0][1])
    else:
        htype = "High Card"
        scoring = [groups[0][1][0]] if groups else []

    if splash:
        scoring = list(idxs)
    else:
        scoring = sorted(set(scoring) | set(stone_idxs))
    return htype, scoring


def estimate_play_score(
    obs: dict[str, Any],
    idxs: tuple[int, ...],
) -> tuple[float, float, str, bool]:
    """Visible-only nominal score estimate -> (est, conservative_est, hand_type, is_banned).
    `conservative_est` is a lower-bound estimate safe for guaranteed-win finishing."""
    hand = obs.get("hand") or []
    blind = obs.get("blind") or {}
    hands_info = obs.get("hands") or {}
    boss_key = str(blind.get("key") or "")
    boss_disabled = bool(blind.get("disabled"))

    # Psychic requires 5 cards to score
    if (not boss_disabled) and boss_key == "bl_psychic" and len(idxs) < 5:
        return 0.0, 0.0, "High Card", True

    jkeys = _active_joker_keys(obs)
    htype, scoring = _eval_subset_hand(
        hand,
        idxs,
        four_fingers=("j_four_fingers" in jkeys),
        shortcut=("j_shortcut" in jkeys),
        smeared=("j_smeared" in jkeys),
        splash=("j_splash" in jkeys),
    )

    # Eye / Mouth boss constraints
    if not boss_disabled:
        if boss_key == "bl_eye" and htype in set(blind.get("eye_hands") or []):
            return 0.0, 0.0, htype, True
        mh = blind.get("mouth_hand")
        if boss_key == "bl_mouth" and mh is not None and htype != mh:
            return 0.0, 0.0, htype, True

    any_face_down_played = any(bool(hand[i].get("face_down")) for i in idxs)

    hd = hands_info.get(htype) or {}
    dc, dm = DEFAULT_HAND_BASE[htype]
    chips = _f(hd.get("chips"), float(dc))
    mult = _f(hd.get("mult"), float(dm))

    # Flint halves base chips and mult (min 1)
    if (not boss_disabled) and boss_key == "bl_flint":
        chips = max(1.0, math.floor(chips * 0.5 + 0.5))
        mult = max(1.0, math.floor(mult * 0.5 + 0.5))

    # Active jokers list (left-to-right)
    active_jokers = [
        j for j in (obs.get("jokers") or [])
        if isinstance(j, dict) and not j.get("debuff") and not j.get("face_down")
    ]
    has_hanging_chad = "j_hanging_chad" in jkeys
    has_photo = "j_photograph" in jkeys
    has_baron = "j_baron" in jkeys
    has_mime = "j_mime" in jkeys
    has_sock = "j_sock_and_buskin" in jkeys
    has_hack = "j_hack" in jkeys
    has_scary = "j_scary_face" in jkeys
    has_smiley = "j_smiley" in jkeys
    has_even_steven = "j_even_steven" in jkeys
    has_odd_todd = "j_odd_todd" in jkeys
    has_scholar = "j_scholar" in jkeys
    has_walkie = "j_walkie_talkie" in jkeys
    has_fib = "j_fibonacci" in jkeys
    has_trib = "j_triboulet" in jkeys
    has_pareidolia = "j_pareidolia" in jkeys
    has_bloodstone = "j_bloodstone" in jkeys
    has_arrowhead = "j_arrowhead" in jkeys
    has_onyx = "j_onyx_agate" in jkeys
    has_lusty = "j_lusty_joker" in jkeys
    has_greedy = "j_greedy_joker" in jkeys
    has_wrathful = "j_wrathful_joker" in jkeys
    has_glut = "j_gluttenous_joker" in jkeys
    smeared = "j_smeared" in jkeys

    # 1) Scoring cards left-to-right
    first_face_seen = False
    for pos, idx in enumerate(scoring):
        c = hand[idx]
        if c.get("face_down") or c.get("debuff"):
            continue
        k = str(c.get("key") or "")
        ab = c.get("ability") or {}
        r = RANK_TO_IDX.get(c.get("rank"))
        sm = _effective_suits(c, smeared)
        is_stone = (k == "m_stone")
        is_face = (not is_stone) and (has_pareidolia or (r in (9, 10, 11)))

        reps = 1
        if str(c.get("seal") or "") == "Red":
            reps += 1
        if pos == 0 and has_hanging_chad:
            reps += 2
        if is_face and has_sock:
            reps += 1
        if (not is_stone) and (r in (0, 1, 2, 3)) and has_hack:  # 2,3,4,5
            reps += 1

        c_chips = 50.0 if is_stone else (float(RANK_CHIPS[r]) if r is not None else 0.0)
        c_chips += _f(ab.get("perma_bonus"))
        if k == "m_bonus":
            c_chips += 30.0
        elif not is_stone:
            c_chips += _f(ab.get("bonus"))

        c_mult = 4.0 if k == "m_mult" else 0.0
        c_xmult = 2.0 if k == "m_glass" else 1.0

        ed = str(c.get("edition") or "").lower()
        ed_chips = 50.0 if ed == "foil" else 0.0
        ed_mult = 10.0 if ed == "holo" else 0.0
        ed_xmult = 1.5 if ed == "polychrome" else 1.0

        for _ in range(reps):
            chips += c_chips + ed_chips
            mult += c_mult + ed_mult
            if c_xmult > 1.0:
                mult *= c_xmult
            if ed_xmult > 1.0:
                mult *= ed_xmult

            # Common on-card-scored jokers
            if is_face:
                if has_scary:
                    chips += 30.0
                if has_smiley:
                    mult += 5.0
                if has_photo and not first_face_seen:
                    mult *= 2.0
                    first_face_seen = True
            if (not is_stone) and r is not None:
                if has_even_steven and r in (0, 2, 4, 6, 8):  # 2,4,6,8,10
                    mult += 4.0
                if has_odd_todd and r in (1, 3, 5, 7, 12):   # 3,5,7,9,A
                    chips += 31.0
                if has_scholar and r == 12:
                    chips += 20.0
                    mult += 4.0
                if has_walkie and r in (2, 8):  # 4, 10
                    chips += 10.0
                    mult += 4.0
                if has_fib and r in (0, 1, 3, 6, 12):  # 2,3,5,8,A
                    mult += 8.0
                if has_trib and r in (10, 11):  # Q, K
                    mult *= 2.0
            if sm & 0b0001:  # Spades
                if has_wrathful:
                    mult += 3.0
                if has_arrowhead:
                    chips += 50.0
            if sm & 0b0010:  # Hearts
                if has_lusty:
                    mult += 3.0
            if sm & 0b0100:  # Diamonds
                if has_greedy:
                    mult += 3.0
            if sm & 0b1000:  # Clubs
                if has_glut:
                    mult += 3.0
                if has_onyx:
                    mult += 7.0

    # 2) Held-in-hand effects (Steel, Baron, Shoot the Moon, Raised Fist, Blackboard)
    played_set = set(idxs)
    held_idxs = [i for i in range(len(hand)) if i not in played_set]
    has_shoot_moon = "j_shoot_the_moon" in jkeys
    has_raised_fist = "j_raised_fist" in jkeys
    has_blackboard = "j_blackboard" in jkeys
    all_held_black = True

    lowest_held_rank_chips: float | None = None
    for idx in held_idxs:
        c = hand[idx]
        if c.get("face_down"):
            all_held_black = False
            continue
        db = bool(c.get("debuff"))
        k = str(c.get("key") or "")
        r = RANK_TO_IDX.get(c.get("rank"))
        sm = _effective_suits(c, smeared)
        if not (sm & 0b1001):  # Spades or Clubs
            all_held_black = False
        if db:
            continue
        if (k != "m_stone") and r is not None:
            rc = float(RANK_CHIPS[r])
            if lowest_held_rank_chips is None or rc < lowest_held_rank_chips:
                lowest_held_rank_chips = rc

        reps = 1 + (1 if str(c.get("seal") or "") == "Red" else 0) + (1 if has_mime else 0)
        for _ in range(reps):
            if k == "m_steel":
                mult *= 1.5
            if has_baron and r == 11:  # King
                mult *= 1.5
            if has_shoot_moon and r == 10:  # Queen
                mult += 13.0

    # 3) Independent joker scoring (left-to-right)
    # Build contained hand-type flags for conditional jokers
    played_ranks = [
        RANK_TO_IDX.get(hand[i].get("rank"))
        for i in idxs
        if not hand[i].get("face_down") and not (hand[i].get("key") == "m_stone" and not hand[i].get("debuff"))
    ]
    pr_counts = {}
    for r in played_ranks:
        if r is not None:
            pr_counts[r] = pr_counts.get(r, 0) + 1
    pr_vals = sorted(pr_counts.values(), reverse=True)
    has_pair = bool(pr_vals and pr_vals[0] >= 2)
    has_two_pair = len(pr_vals) >= 2 and pr_vals[0] >= 2 and pr_vals[1] >= 2
    has_three = bool(pr_vals and pr_vals[0] >= 3)
    has_four = bool(pr_vals and pr_vals[0] >= 4)
    has_straight_c = htype in ("Straight", "Straight Flush")
    has_flush_c = htype in ("Flush", "Straight Flush", "Flush House", "Flush Five")

    cr = obs.get("current_round") or {}
    game = obs.get("game") or {}
    discards_left = _f(cr.get("discards_left"), 0.0)
    dollars = _f(game.get("dollars"), 0.0)

    COND_JOKER_MAP: dict[str, tuple[bool, float, float, float]] = {
        # key: (condition, +chips, +mult, x_mult)
        "j_joker": (True, 0, 4, 1),
        "j_jolly": (has_pair, 0, 8, 1),
        "j_zany": (has_three, 0, 12, 1),
        "j_mad": (has_two_pair, 0, 10, 1),
        "j_crazy": (has_straight_c, 0, 12, 1),
        "j_droll": (has_flush_c, 0, 10, 1),
        "j_sly": (has_pair, 50, 0, 1),
        "j_wily": (has_three, 100, 0, 1),
        "j_clever": (has_two_pair, 80, 0, 1),
        "j_devious": (has_straight_c, 100, 0, 1),
        "j_crafty": (has_flush_c, 80, 0, 1),
        "j_half": (len(idxs) <= 3, 0, 20, 1),
        "j_duo": (has_pair, 0, 0, 2.0),
        "j_trio": (has_three, 0, 0, 3.0),
        "j_family": (has_four, 0, 0, 4.0),
        "j_order": (has_straight_c, 0, 0, 3.0),
        "j_tribe": (has_flush_c, 0, 0, 2.0),
        "j_mystic_summit": (discards_left == 0, 0, 15, 1),
        "j_banner": (True, 30.0 * discards_left, 0, 1),
        "j_bull": (True, max(0.0, 2.0 * dollars), 0, 1),
        "j_bootstraps": (True, 0, max(0.0, 2.0 * math.floor(dollars / 5.0)), 1),
        "j_abstract": (True, 0, 3.0 * len(obs.get("jokers") or []), 1),
        "j_blue_joker": (True, 2.0 * _f(obs.get("deck_size"), 0.0), 0, 1),
        "j_supernova": (True, 0, _f(hd.get("played"), 0.0) + 1.0, 1),
        "j_card_sharp": (_f(hd.get("played_this_round"), 0.0) >= 1.0, 0, 0, 3.0),
        "j_acrobat": (_f(cr.get("hands_left"), 1.0) <= 1.0, 0, 0, 3.0),
        "j_blackboard": (all_held_black and len(held_idxs) > 0, 0, 0, 3.0),
        "j_raised_fist": (lowest_held_rank_chips is not None, 0, 2.0 * (lowest_held_rank_chips or 0.0), 1),
        "j_gros_michel": (True, 0, 15, 1),
        "j_cavendish": (True, 0, 0, 3.0),
    }

    for j in active_jokers:
        jk = str(j.get("key") or "")
        ab = j.get("ability") or {}
        ed = str(j.get("edition") or "").lower()
        if ed == "foil":
            chips += 50.0
        elif ed == "holo":
            mult += 10.0

        if jk in COND_JOKER_MAP:
            cond, dc_, dm_, dx_ = COND_JOKER_MAP[jk]
            if cond:
                chips += dc_
                mult += dm_
                if dx_ > 1.0:
                    mult *= dx_
        else:
            # Generic live ability fields (Green Joker, Ride the Bus, Red Card, Flash, Square,
            # Hologram, Constellation, Vampire, Campfire, Yorick, Obelisk, Spare Trousers, etc.)
            ex = ab.get("extra")
            if jk == "j_square" and isinstance(ex, dict):
                chips += max(0.0, _f(ex.get("chips")))
            elif jk == "j_castle" and isinstance(ex, dict):
                chips += max(0.0, _f(ex.get("chips")))
            elif jk == "j_runner":
                chips += max(0.0, _f(ex.get("chips")) if isinstance(ex, dict) else 0.0)
            elif jk == "j_ice_cream" and isinstance(ex, dict):
                chips += max(0.0, _f(ex.get("chips")))
            elif jk == "j_stuntman":
                chips += 250.0
            elif jk == "j_stencil":
                slots = max(1, int(_f(game.get("joker_slots"), 5)))
                non_st = sum(1 for jj in (obs.get("jokers") or []) if jj.get("key") != "j_stencil")
                mult *= max(1.0, float(slots - non_st))
            else:
                # Only add persistent unconditional scaling mult / x_mult
                UNCOND_MULT_JOKERS = {
                    "j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash",
                    "j_popcorn", "j_trousers", "j_ceremonial", "j_swashbuckler",
                    "j_fortune_teller", "j_erosion",
                }
                UNCOND_XMULT_JOKERS = {
                    "j_ramen", "j_hologram", "j_constellation", "j_steel_joker",
                    "j_lucky_cat", "j_vampire", "j_campfire", "j_canio",
                    "j_yorick", "j_obelisk", "j_madness", "j_throwback",
                    "j_glass", "j_hit_the_road",
                }
                m_val = _f(ab.get("mult"))
                if m_val > 0 and jk in UNCOND_MULT_JOKERS:
                    mult += m_val
                xm_val = _f(ab.get("x_mult"), 1.0)
                if xm_val > 1.0 and jk in UNCOND_XMULT_JOKERS:
                    mult *= xm_val

        if ed == "polychrome":
            mult *= 1.5

    score = max(0.0, chips * mult)
    # Conservative lower bound: small 5% haircut; zero out if face-down cards could violate Eye/Mouth
    if any_face_down_played and (not boss_disabled) and boss_key in ("bl_eye", "bl_mouth"):
        cons = 0.0
    elif any_face_down_played:
        cons = score * 0.85
    elif (not boss_disabled) and boss_key == "bl_arm":
        cons = score * 0.70
    else:
        cons = score * 0.95
    return score, cons, htype, False


def _enumerate_candidates(
    n: int,
    forced_idxs: list[int],
    exact_five: bool,
    card_scores: np.ndarray,
    max_subsets: int = 800,
) -> list[tuple[int, ...]]:
    """Enumerate valid PlayHand subsets (sorted ascending indices, respecting forced & Psychic)."""
    if n <= 0:
        return []
    forced_set = set(forced_idxs)
    forced_sorted = sorted(forced_set)
    if len(forced_sorted) > 5:
        forced_sorted = forced_sorted[:5]
        forced_set = set(forced_sorted)

    rem_pool = [i for i in range(n) if i not in forced_set]
    k_min = max(1, len(forced_sorted))
    k_max = min(5, n)
    if exact_five and n >= 5:
        k_min = 5
        k_max = 5

    # If hand is large (e.g. N > 11), prune rem_pool to top 10 cards by model score + high ranks
    if len(rem_pool) > 10:
        # Keep top 10 by neural card logit so total subsets <= sum C(10, k) <= 638
        rem_pool = sorted(rem_pool, key=lambda i: float(card_scores[i]), reverse=True)[:10]
        rem_pool.sort()

    out: list[tuple[int, ...]] = []
    for k in range(k_min, k_max + 1):
        need = k - len(forced_sorted)
        if need < 0 or need > len(rem_pool):
            continue
        for comb in itertools.combinations(rem_pool, need):
            sub = tuple(sorted(forced_sorted + list(comb)))
            out.append(sub)
            if len(out) >= max_subsets:
                return out
    return out


def _select_discard_indices(
    n: int,
    forced_idxs: list[int],
    cnt_logits: np.ndarray,   # [5]
    card_logits: np.ndarray,  # [N]
) -> list[int]:
    forced_set = set(forced_idxs[:5])
    k_min = max(1, len(forced_set))
    k_max = min(5, n)
    valid_ks = list(range(k_min, k_max + 1))
    # Choose k with highest count logit among valid ks
    best_k = max(valid_ks, key=lambda k: float(cnt_logits[k - 1]))
    rem = [i for i in range(n) if i not in forced_set]
    rem.sort(key=lambda i: float(card_logits[i]), reverse=True)
    chosen = sorted(list(forced_set) + rem[: max(0, best_k - len(forced_set))])
    return chosen


class Tactics:
    """CPU tactical PlayHand/Discard policy with visible-only safeguards."""

    def __init__(self, ckpt_path: str | Path | None = None) -> None:
        torch.set_num_threads(1)
        if ckpt_path is None:
            cand = Path("results/stage2/tactics.pt")
            if not cand.exists():
                cand = Path(__file__).resolve().parent.parent / "results/stage2/tactics.pt"
            ckpt_path = cand
        self.ckpt_path = Path(ckpt_path)
        payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        cfg = payload.get("model_config") or {}
        self.model = TacticsNet(
            d_model=int(cfg.get("d_model", 128)),
            n_layers=int(cfg.get("n_layers", 2)),
            n_heads=int(cfg.get("n_heads", 4)),
            dropout=0.0,
        )
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()

    @torch.no_grad()
    def _predict_logits(
        self,
        obs: dict[str, Any],
        can_discard: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        card_f, glob_f, j_ids, b_id = extract_features(obs, can_discard)
        n = card_f.shape[0]
        card_x = torch.from_numpy(card_f).unsqueeze(0)
        card_m = torch.ones((1, n), dtype=torch.bool)
        glob_x = torch.from_numpy(glob_f).unsqueeze(0)
        joker_t = torch.from_numpy(j_ids.astype(np.int64)).unsqueeze(0)
        boss_t = torch.tensor([b_id], dtype=torch.long)
        cd_t = torch.tensor([can_discard], dtype=torch.bool)
        act_l, cnt_l, card_l = self.model(card_x, card_m, glob_x, joker_t, boss_t, cd_t)
        return (
            act_l[0].numpy(),    # [2]
            cnt_l[0].numpy(),    # [2, 5]
            card_l[0].numpy(),   # [N, 2]
        )

    def choose(self, obs: dict[str, Any], legal: list[list[Any]]) -> list[Any]:
        """Choose a valid ['PlayHand', [idxs]] or ['Discard', [idxs]] from public obs only."""
        hand = obs.get("hand") or []
        n = len(hand)
        if n == 0:
            return ["PlayHand", []]

        can_disc = can_discard_from_obs(obs, legal)
        forced_idxs = [i for i, c in enumerate(hand) if c.get("forced")]
        blind = obs.get("blind") or {}
        boss_key = str(blind.get("key") or "")
        boss_disabled = bool(blind.get("disabled"))
        exact_five_play = (not boss_disabled) and (boss_key == "bl_psychic") and (n >= 5)

        act_logits, cnt_logits, card_logits = self._predict_logits(obs, can_disc)
        # Softmax action probability
        if can_disc:
            m = max(float(act_logits[0]), float(act_logits[1]))
            p_play = math.exp(float(act_logits[0]) - m)
            p_disc = math.exp(float(act_logits[1]) - m)
            prob_discard = p_disc / (p_play + p_disc)
        else:
            prob_discard = 0.0

        play_cnt_l = cnt_logits[0]   # [5]
        play_card_l = card_logits[:, 0]  # [N]
        # Log-probs for subset scoring
        play_cnt_lp = play_cnt_l - np.log(np.sum(np.exp(play_cnt_l - np.max(play_cnt_l)))) - np.max(play_cnt_l)
        # sigmoid log-probs: log(sig(z)) = -softplus(-z), log(1-sig(z)) = -softplus(z)
        log_p1 = -np.logaddexp(0.0, -play_card_l)
        log_p0 = -np.logaddexp(0.0, play_card_l)
        sum_log_p0 = float(np.sum(log_p0))

        # Enumerate feasible PlayHand subsets
        cands = _enumerate_candidates(n, forced_idxs, exact_five_play, play_card_l)
        if not cands:
            fallback = sorted(set(forced_idxs[:5])) or [0]
            return ["PlayHand", fallback]

        game = obs.get("game") or {}
        cr = obs.get("current_round") or {}
        blind_chips = max(1.0, _f(blind.get("chips"), 300.0))
        cur_chips = max(0.0, _f(game.get("chips"), 0.0))
        needed = max(0.0, blind_chips - cur_chips)
        hands_left = int(_f(cr.get("hands_left"), 1.0))

        best_win_sub: tuple[int, ...] | None = None
        best_win_key: tuple[float, float] = (-1e18, -1e18)

        scored_cands: list[tuple[float, float, bool, tuple[int, ...]]] = []
        max_est = 0.0
        any_unbanned = False

        for sub in cands:
            est, est_cons, _ht, banned = estimate_play_score(obs, sub)
            if not banned:
                any_unbanned = True
            if est > max_est:
                max_est = est

            # Model log-likelihood for this subset under PlayHand
            ll = float(play_cnt_lp[len(sub) - 1]) + sum_log_p0
            for idx in sub:
                ll += float(log_p1[idx] - log_p0[idx])

            # Guaranteed/safe winning hand check
            if (not banned) and needed > 0 and est_cons >= needed:
                # Among safe winners, prefer high BC likelihood and avoid unnecessarily breaking glass / spending held value
                held_bonus = 0.0
                sub_set = set(sub)
                for idx in range(n):
                    c = hand[idx]
                    if c.get("face_down") or c.get("debuff"):
                        continue
                    k = str(c.get("key") or "")
                    if idx not in sub_set:
                        if k == "m_gold" or str(c.get("seal") or "") == "Blue":
                            held_bonus += 0.35
                    else:
                        if k == "m_glass":
                            held_bonus -= 0.25
                wkey = (ll + held_bonus, est_cons)
                if wkey > best_win_key:
                    best_win_key = wkey
                    best_win_sub = sub

            scored_cands.append((ll, est, banned, sub))

        # Safeguard 1: Immediately play a safely estimated winning hand!
        if best_win_sub is not None:
            return ["PlayHand", list(best_win_sub)]

        # Safeguard 2: If every PlayHand candidate is banned (Eye/Mouth) and Discard is legal, Discard!
        if (not any_unbanned) and can_disc:
            disc_idxs = _select_discard_indices(n, forced_idxs, cnt_logits[1], card_logits[:, 1])
            return ["Discard", disc_idxs]

        # Decide Discard vs PlayHand using neural policy + light tactical guard
        choose_discard = False
        if can_disc:
            if prob_discard >= 0.5:
                choose_discard = True
            elif hands_left == 1 and max_est < needed * 0.70 and prob_discard >= 0.22:
                # On final hand with clear lethal shortfall, fish if model sees non-trivial discard merit
                choose_discard = True

        if choose_discard:
            disc_idxs = _select_discard_indices(n, forced_idxs, cnt_logits[1], card_logits[:, 1])
            return ["Discard", disc_idxs]

        # PlayHand selection: combine neural subset log-likelihood with visible poker score coherence
        log_max = math.log1p(max(1.0, max_est))
        score_weight = 3.2 if hands_left <= 1 else 2.2
        best_play_sub = cands[0]
        best_play_val = -1e18
        for ll, est, banned, sub in scored_cands:
            if banned:
                val = ll - 1e6
            else:
                rel_score = math.log1p(max(0.0, est)) / max(1e-6, log_max)
                val = ll + score_weight * rel_score
            if val > best_play_val:
                best_play_val = val
                best_play_sub = sub

        return ["PlayHand", list(best_play_sub)]
