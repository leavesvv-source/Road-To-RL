"""Conditional Joker Arrangement Plans pi(p | s, a) and Lethal Safety Layer for Stage 8 V2.3.

Eliminates independent free-action PPO timesteps while preserving full Jackdaw 1.3.0
strategy fidelity (Blueprint/Brainstorm copy targets, Ceremonial Dagger sacrifice,
max-score joker order, Amber Acorn face-down privacy, and scaling-joker farming).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from stage2.tactics import _f
from stage5.actions import _joker_order_score, perm_to_swaps, topk_joker_reorders
from stage8.hand_order import public_obs
from stage8.mechanics import CENTERS, active

P_FEAT_DIM = 24
MAX_PLANS = 8

# Jokers whose triggers benefit from Blueprint/Brainstorm copying on each commit action.
_DISCARD_COPY_TARGETS = frozenset({
    "j_burnt", "j_mail", "j_faceless", "j_castle", "j_trading",
    "j_hit_the_road", "j_yorick", "j_green_joker",
})
_SELECT_BLIND_COPY_TARGETS = frozenset({
    "j_burglar", "j_riff_raff", "j_marble", "j_cartomancer", "j_certificate",
    "j_madness", "j_hallucination", "j_luchador",
})
_PLAY_FARM_JOKERS = frozenset({
    "j_green_joker", "j_square", "j_trousers", "j_runner", "j_wee", "j_vampire",
    "j_supernova", "j_space", "j_ride_the_bus", "j_obelisk", "j_todo_list",
    "j_hiker", "j_midas_mask", "j_business", "j_ticket", "j_rough_gem",
    "j_reserved_parking", "j_vagabond", "j_8_ball", "j_seance",
})
_DISCARD_FARM_JOKERS = frozenset({
    "j_burnt", "j_trading", "j_castle", "j_mail", "j_faceless", "j_hit_the_road", "j_yorick",
})
_XMULT_JOKERS = frozenset({
    "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_constellation", "j_hologram",
    "j_steel_joker", "j_glass", "j_cavendish", "j_card_sharp", "j_blackboard", "j_baron",
    "j_triboulet", "j_yorick", "j_caino", "j_photograph", "j_stencil", "j_ramen",
    "j_campfire", "j_obelisk", "j_lucky_cat", "j_vampire", "j_throwback", "j_drivers_license",
    "j_acrobat", "j_seeing_double", "j_flower_pot", "j_hit_the_road", "j_loyalty_card",
    "j_baseball", "j_ancient", "j_idol", "j_madness", "j_bloodstone", "j_blueprint", "j_brainstorm",
})
_ECON_JOKERS = frozenset({
    "j_golden", "j_cloud_9", "j_rocket", "j_delayed_grat", "j_business", "j_faceless",
    "j_todo_list", "j_mail", "j_reserved_parking", "j_to_the_moon", "j_credit_card",
    "j_egg", "j_gift", "j_midas_mask", "j_satellite", "j_rough_gem", "j_trading",
    "j_chaos", "j_matador", "j_ticket",
})


@dataclass(frozen=True)
class JokerPlan:
    perm: tuple[int, ...]
    swaps: tuple[tuple[str, int], ...]
    feat: np.ndarray  # float32 [P_FEAT_DIM]
    score_ratio: float
    tag: str

    def moves(self) -> list[list[Any]]:
        return [[op, idx] for op, idx in self.swaps]


def _encode_plan_feat(
    jokers: list[dict[str, Any]],
    perm: tuple[int, ...],
    n_swaps: int,
    score_ratio: float,
    amber_acorn: bool,
) -> np.ndarray:
    n = len(jokers)
    f = np.zeros(P_FEAT_DIM, dtype=np.float32)
    f[0] = 1.0 if n_swaps == 0 else 0.0
    f[1] = min(1.0, n_swaps / 8.0)
    f[2] = max(-2.0, min(2.0, math.log(max(1e-3, score_ratio)) / 2.0))
    f[15] = 1.0 if (amber_acorn and n_swaps > 0) else 0.0

    if not amber_acorn:
        for pos, p in enumerate(perm):
            jk = str(jokers[p].get("key") or "")
            right = perm[pos + 1] if pos + 1 < n else None
            if jk in ("j_blueprint", "j_brainstorm"):
                tgt = right if jk == "j_blueprint" else (perm[0] if pos != 0 else None)
                if tgt is not None:
                    tk = str(jokers[tgt].get("key") or "")
                    f[3] = max(f[3], float(tk == "j_burglar"))
                    f[4] = max(f[4], float(tk == "j_dna"))
                    f[5] = max(f[5], float(tk == "j_burnt"))
                    f[6] = max(f[6], float(tk == "j_mime"))
                    f[7] = max(f[7], float(tk == "j_perkeo"))
                    f[8] = max(f[8], float(tk == "j_hallucination"))
                    f[9] = max(f[9], float(tk in _XMULT_JOKERS))
                    f[10] = max(f[10], float(tk in _ECON_JOKERS))
                    f[11] = max(f[11], float(bool(CENTERS.get(tk, {}).get("blueprint_compat"))))
            elif jk == "j_ceremonial":
                if right is not None:
                    vic = jokers[right]
                    f[12] = 1.0
                    f[13] = min(2.0, _f(vic.get("sell_cost")) / 10.0)
                    f[14] = float(bool((vic.get("stickers") or {}).get("eternal")))
    for i, p in enumerate(perm[:8]):
        f[16 + i] = (p + 1) / max(1, n)
    return f


def _make_plan(
    jokers: list[dict[str, Any]],
    perm: tuple[int, ...],
    base_score: float,
    budget: int,
    amber_acorn: bool,
    tag: str,
) -> JokerPlan | None:
    if perm == tuple(range(len(jokers))):
        swaps: list[list[Any]] = []
    else:
        swaps = perm_to_swaps(perm)
        if len(swaps) > budget:
            return None
    if amber_acorn:
        ratio = 1.0
    else:
        sc = max(1.0, _joker_order_score(jokers, perm))
        ratio = sc / max(1.0, base_score)
    feat = _encode_plan_feat(jokers, perm, len(swaps), ratio, amber_acorn)
    return JokerPlan(
        perm=perm,
        swaps=tuple((str(m[0]), int(m[1])) for m in swaps),
        feat=feat,
        score_ratio=float(ratio),
        tag=tag,
    )


def _place_target_for_copier(n: int, copier_idx: int, copier_key: str, target_idx: int) -> tuple[int, ...] | None:
    if copier_idx == target_idx:
        return None
    order = list(range(n))
    order.remove(target_idx)
    if copier_key == "j_brainstorm":
        order.insert(0, target_idx)
    else:
        cpos = order.index(copier_idx)
        order.insert(cpos + 1, target_idx)
    return tuple(order)


def build_joker_plans(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    action: list[Any],
    remaining_budget: int,
) -> list[JokerPlan]:
    """Build deduplicated conditional joker arrangement plans pi(p | s, a).

    Returns `[identity]` whenever reordering cannot affect `action` or is illegal,
    so single-candidate plans contribute 0 log-prob and 0 entropy.
    """
    obs = public_obs(obs)
    jokers = obs.get("jokers") or []
    n = len(jokers)
    ident = tuple(range(n))
    amber_acorn = any(bool(j.get("face_down")) for j in jokers)
    base_score = 1.0 if (amber_acorn or n == 0) else max(1.0, _joker_order_score(jokers, ident))
    id_plan = JokerPlan(
        perm=ident,
        swaps=(),
        feat=_encode_plan_feat(jokers, ident, 0, 1.0, amber_acorn),
        score_ratio=1.0,
        tag="keep",
    )

    kind = str(action[0]) if action else ""
    if n < 2 or remaining_budget <= 0:
        return [id_plan]
    legal_left = {int(a[1]) for a in raw_legal if a and a[0] == "SwapJokersLeft" and 1 <= int(a[1]) < n}
    if not legal_left:
        return [id_plan]

    # Check if swaps between arbitrary positions are legal (pinned jokers restrict swaps)
    def _swaps_legal(perm: tuple[int, ...]) -> bool:
        sw = perm_to_swaps(perm)
        return len(sw) <= remaining_budget and all(int(m[1]) in legal_left for m in sw)

    # Amber Acorn: face-down jokers — NEVER inspect hidden identity!
    # Offer keep + at most 1-step adjacent swap on PlayHand only.
    if amber_acorn:
        if kind != "PlayHand":
            return [id_plan]
        plans = [id_plan]
        for i in sorted(legal_left):
            if len(plans) >= MAX_PLANS:
                break
            perm = ident[: i - 1] + (i, i - 1) + ident[i + 1 :]
            pl = _make_plan(jokers, perm, base_score, remaining_budget, True, f"acorn_swap_{i}")
            if pl is not None:
                plans.append(pl)
        return plans

    keys = [str(j.get("key") or "") for j in jokers]
    has_bp = "j_blueprint" in keys
    has_bs = "j_brainstorm" in keys
    has_copier = has_bp or has_bs
    has_dagger = "j_ceremonial" in keys

    cand_perms: list[tuple[tuple[int, ...], str]] = []

    if kind == "PlayHand":
        # 1. Top scoring joker permutations (+Mult before xMult, Blueprint/Brainstorm scoring)
        for perm, gain, _ in topk_joker_reorders(obs, k=3, max_swaps=min(6, remaining_budget)):
            if gain > 1e-4:
                cand_perms.append((tuple(perm), "max_score"))
        # 2. All distinct Blueprint / Brainstorm compatible copy targets
        if has_copier:
            for ci, ck in enumerate(keys):
                if ck not in ("j_blueprint", "j_brainstorm"):
                    continue
                for ti, tk in enumerate(keys):
                    if ti == ci or jokers[ti].get("debuff"):
                        continue
                    if not CENTERS.get(tk, {}).get("blueprint_compat"):
                        continue
                    perm = _place_target_for_copier(n, ci, ck, ti)
                    if perm is not None:
                        cand_perms.append((perm, f"copy_{tk}"))

    elif kind == "Discard":
        if has_copier:
            for ci, ck in enumerate(keys):
                if ck not in ("j_blueprint", "j_brainstorm"):
                    continue
                for ti, tk in enumerate(keys):
                    if ti == ci or jokers[ti].get("debuff"):
                        continue
                    if tk in _DISCARD_COPY_TARGETS and CENTERS.get(tk, {}).get("blueprint_compat"):
                        perm = _place_target_for_copier(n, ci, ck, ti)
                        if perm is not None:
                            cand_perms.append((perm, f"disc_copy_{tk}"))

    elif kind == "SelectBlind":
        if has_dagger:
            for di, dk in enumerate(keys):
                if dk != "j_ceremonial":
                    continue
                # Move Dagger rightmost (sacrifice nobody)
                order_safe = [i for i in range(n) if i != di] + [di]
                cand_perms.append((tuple(order_safe), "dagger_safe"))
                # Place each sellable non-eternal victim right of Dagger
                for vi in range(n):
                    if vi == di or (jokers[vi].get("stickers") or {}).get("eternal"):
                        continue
                    order_v = [i for i in range(n) if i != vi]
                    order_v.insert(order_v.index(di) + 1, vi)
                    cand_perms.append((tuple(order_v), f"dagger_sac_{vi}"))
        if has_copier:
            for ci, ck in enumerate(keys):
                if ck not in ("j_blueprint", "j_brainstorm"):
                    continue
                for ti, tk in enumerate(keys):
                    if ti == ci or jokers[ti].get("debuff"):
                        continue
                    if tk in _SELECT_BLIND_COPY_TARGETS and CENTERS.get(tk, {}).get("blueprint_compat"):
                        perm = _place_target_for_copier(n, ci, ck, ti)
                        if perm is not None:
                            cand_perms.append((perm, f"blind_copy_{tk}"))

    elif kind == "NextRound":
        if has_copier and "j_perkeo" in keys:
            for ci, ck in enumerate(keys):
                if ck not in ("j_blueprint", "j_brainstorm"):
                    continue
                for ti, tk in enumerate(keys):
                    if tk == "j_perkeo" and ti != ci and not jokers[ti].get("debuff"):
                        perm = _place_target_for_copier(n, ci, ck, ti)
                        if perm is not None:
                            cand_perms.append((perm, "copy_perkeo"))

    elif kind == "OpenBooster":
        if has_copier and "j_hallucination" in keys:
            for ci, ck in enumerate(keys):
                if ck not in ("j_blueprint", "j_brainstorm"):
                    continue
                for ti, tk in enumerate(keys):
                    if tk == "j_hallucination" and ti != ci and not jokers[ti].get("debuff"):
                        perm = _place_target_for_copier(n, ci, ck, ti)
                        if perm is not None:
                            cand_perms.append((perm, "copy_hallucination"))
    else:
        return [id_plan]

    plans = [id_plan]
    seen_perms = {ident}
    for perm, tag in cand_perms:
        if len(plans) >= MAX_PLANS:
            break
        if perm in seen_perms or not _swaps_legal(perm):
            continue
        pl = _make_plan(jokers, perm, base_score, remaining_budget, False, tag)
        if pl is not None:
            seen_perms.add(perm)
            plans.append(pl)
    return plans


def has_public_farm_reason(
    obs: dict[str, Any],
    can_disc: bool,
    best_lethal_sub: tuple[int, ...] | None = None,
) -> bool:
    """True iff there is a concrete public scaling/resource reason to delay lethal play."""
    hand = obs.get("hand") or []
    cr = obs.get("current_round") or {}
    game = obs.get("game") or {}
    hands_left = int(_f(cr.get("hands_left"), 1.0))
    j_keys = active(obs)
    cons_room = len(obs.get("consumables") or ()) < int(_f(game.get("consumable_slots"), 2.0))

    if hands_left <= 1 and not can_disc:
        return False

    if hands_left > 1:
        if j_keys & _PLAY_FARM_JOKERS:
            return True
        if not cr.get("hands_played"):
            if "j_dna" in j_keys:
                return True
            if "j_sixth_sense" in j_keys and cons_room and any(c.get("rank") == "6" for c in hand if not c.get("face_down")):
                return True

    if can_disc:
        if not cr.get("discards_used") and (j_keys & {"j_burnt", "j_trading"}):
            return True
        if j_keys & (_DISCARD_FARM_JOKERS - {"j_burnt", "j_trading"}):
            return True
        if cons_room and any(c.get("seal") == "Purple" and not c.get("debuff") and not c.get("face_down") for c in hand):
            return True

    # If holding Gold cards or Blue seals would be sacrificed by the best lethal subset, allow choosing/farming
    if best_lethal_sub is not None:
        sset = set(best_lethal_sub)
        for i in sset:
            c = hand[i]
            if not c.get("face_down") and not c.get("debuff"):
                if c.get("key") == "m_gold" or (c.get("seal") == "Blue" and cons_room):
                    return True
    return False
