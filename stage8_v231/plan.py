"""Public, positional plans. Only execute() is allowed to advance a live game."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, permutations
from typing import Literal

import bc_pilot
from stage2.control import DEFAULT_MAX_FREE_MOVES, DEFAULT_MAX_STEPS
from stage5.actions import TAROT_TARGET_SPECS, perm_to_swaps
from stage8.hand_order import (HandOrder as LegacyOrder, _held_orders, _merge,
                               _shadow, forced_indices, public_obs)
from stage8.mechanics import active

MAX_FREE = DEFAULT_MAX_FREE_MOVES
TARGETED = ("UseConsumable", "PickPackCard", "BuyAndUse")


def _inverse(order):
    back = [0] * len(order)
    for i, old in enumerate(order):
        back[old] = i
    return tuple(back)


@dataclass(frozen=True, slots=True)
class Positions:
    hand_new_to_old: tuple[int, ...]
    joker_new_to_old: tuple[int, ...]

    @classmethod
    def fold(cls, n_hand, n_joker, moves, *, sort_orders=()):
        """SortHand needs an explicit public new->previous permutation, never ids."""
        h, j = list(range(n_hand)), list(range(n_joker))
        sorts = iter(sort_orders)
        for op, i in moves:
            if op == "SortHand":
                order = next(sorts, None)
                if order is None or sorted(order) != list(range(n_hand)):
                    raise ValueError("ambiguous public sort permutation")
                h = [h[k] for k in order]
                continue
            assert op in ("SwapHandLeft", "SwapHandRight", "SwapJokersLeft", "SwapJokersRight")
            row = h if op.startswith("SwapHand") else j
            k = i + (1 if op.endswith("Right") else -1)
            assert 0 <= i < len(row) and 0 <= k < len(row)
            row[i], row[k] = row[k], row[i]
        return cls(tuple(h), tuple(j))

    def inverse(self):
        return Positions(_inverse(self.hand_new_to_old), _inverse(self.joker_new_to_old))

    def map(self, a):
        h, j = self.hand_new_to_old, self.joker_new_to_old
        if a[0] in ("PlayHand", "Discard"):
            return [a[0], sorted(h[t] for t in a[1])]
        if a[:2] == ["SellCard", "jokers"]:
            return ["SellCard", "jokers", j[a[2]]]
        if a[0] == "DirectedDeath":
            return [a[0], a[1], h[a[2]], h[a[3]], *a[4:]]
        if a[0] in TARGETED and len(a) > 2 and a[2]:
            return [*a[:2], sorted(h[t] for t in a[2])]
        return list(a)

    def normalize(self, obs, a):
        if a[0] in TARGETED and len(a) > 2 and a[2]:
            card, _ = bc_pilot.resolve_card(public_obs(obs), a)
            if bc_pilot.card_key(card) == "c_death":
                a = ["DirectedDeath", a[1], *sorted(a[2]), a[0]]
        return self.map(a)


def all_targets(obs, raw_action, key, budget=MAX_FREE):
    """Enumerate distinct effective targets (including Bell's automatic selection)."""
    spec = TAROT_TARGET_SPECS.get(key)
    if spec is None or len(raw_action)<3 or not raw_action[2]:
        return [raw_action]
    hand = public_obs(obs)["hand"]
    n = len(hand)
    forced = set(forced_indices(hand))
    limit, exact, _ = spec
    if key == "c_death":
        return [["DirectedDeath", raw_action[1], d, s, raw_action[0]]
                for d, s in permutations(range(n), 2)
                if forced.issubset((d, s)) and d - s <= budget]
    out = []
    for count in range(limit if exact else 1, min(n, limit) + 1):
        for sub in combinations(range(n), count):
            if not forced.issubset(sub):
                continue
            if key == "c_aura" and any(hand[i].get("edition") or
                    (hand[i].get("face_down") and list(sub) != raw_action[2]) for i in sub):
                continue
            out.append([*raw_action[:2], list(sub)])
    return out


@dataclass(frozen=True, slots=True)
class PlanResult:
    joker_perm: tuple[int, ...]
    joker_swaps: tuple[tuple[str, int], ...] = ()
    hand_swap_plan: tuple[int, ...] = ()
    estimated_score: float = 0.
    heuristic_conservative: float | None = None
    engine_lower_bound: float | None = None
    lethal_status: Literal["certified", "not_lethal", "unknown"] = "unknown"
    subset: tuple[int, ...] = ()

    @classmethod
    def from_joker(cls, jp, hand=None, **kw):
        return cls(tuple(jp.perm), tuple(jp.swaps), hand.left if hand else (), **kw)

    @property
    def certified_lethal(self):
        return self.engine_lower_bound is not None and self.lethal_status == "certified"

    @property
    def total_swap_cost(self):
        return len(self.joker_swaps) + len(self.hand_swap_plan)

    def bind(self, action):
        """Resolve directional Death before budgeting. The destination crosses the donor."""
        if action[0] != "DirectedDeath":
            return self
        dst, src = action[2:4]
        assert dst != src
        swaps = tuple(range(dst, src, -1))
        assert not self.hand_swap_plan or self.hand_swap_plan == swaps
        return replace(self, hand_swap_plan=swaps)

    def moves(self, action, n_hand, budget=MAX_FREE):
        assert self.total_swap_cost <= budget <= MAX_FREE
        if self.subset:
            assert action == ["PlayHand", list(self.subset)]
        moves = [list(m) for m in self.joker_swaps]
        assert moves == perm_to_swaps(self.joker_perm)
        moves.extend(["SwapHandLeft", i] for i in self.hand_swap_plan)
        pos = Positions.fold(n_hand, len(self.joker_perm), moves)
        assert pos.joker_new_to_old == self.joker_perm
        if action[0] == "DirectedDeath":
            assert all(0<=i<n_hand for i in action[2:4])
            raw = action[4] if len(action)>4 else "UseConsumable"
            assert raw in TARGETED
            _, item, dst, src, *_ = pos.inverse().map(action)
            assert dst < src
            return moves + [[raw,item,[dst,src]]]
        return moves + [pos.inverse().map(action)]


def execute(game, tape, obs, action, plan, budget=MAX_FREE):
    """Validate the complete raw sequence on a disposable clone before any swap."""
    assert len(plan.joker_perm) == len(obs["jokers"])
    moves = plan.bind(action).moves(action, len(obs.get("hand") or ()), budget)
    assert len(tape) + len(moves) <= DEFAULT_MAX_STEPS
    trial = game.clone() if len(moves) > 1 else game
    for mv in moves[:-1]:
        assert trial.check(mv) is None, mv
        trial.step(mv)
    assert trial.check(moves[-1]) is None, moves[-1]
    for mv in moves:
        game.step(mv)
        tape.append(mv)
    return moves


def can_preview(obs):
    """State-wide gate. Individual plays must also pass the Stone check below."""
    b = obs.get("blind") or {}
    return not ((b.get("key") == "bl_hook" and not b.get("disabled"))
                or any(c.get("face_down") for area in ("hand", "jokers")
                       for c in obs.get(area) or ()))


class PreviewBudget:
    """Per-decision cache. A high roll counts too. No live game, seed or replay id."""
    def __init__(self, obs, can_discard, preview=True):
        self.obs = public_obs(obs)
        last = obs["current_round"]["hands_left"] == 1 and not can_discard
        self.limit = 32 if last else 12
        self.used = 0
        self.needed = max(1, obs["blind"]["chips"] - obs["game"]["chips"])
        self.base = _shadow(self.obs) if (preview and can_preview(self.obs)) else None
        self.cache = {}
        self.keys = active(self.obs)
        # A Stone has no public front. from_player_view gives it a stand-in.
        # Vampire strips it; Pareidolia lets Midas turn it into Gold. In either
        # case base chips and even boss debuffs can depend on the real front.
        # Work in pre-swap positions, exactly like PlanResult.subset.
        strips_stone = ("j_vampire" in self.keys or
                        {"j_midas_mask", "j_pareidolia"} <= self.keys)
        self.opaque = frozenset(i for i, c in enumerate(self.obs["hand"])
                                if c.get("key") == "m_stone") if strips_stone else frozenset()

    def check(self, plan, *, ceiling=None):
        key = (plan.subset, plan.joker_perm, plan.hand_swap_plan)
        if key in self.cache:
            return self.cache[key]
        cap = self.limit if ceiling is None else min(self.limit, ceiling)
        if self.base is None or self.used >= cap or not self.opaque.isdisjoint(plan.subset):
            return replace(plan, engine_lower_bound=None, lethal_status="unknown")
        assert plan.subset
        trial = self.base.clone()
        moves = plan.moves(["PlayHand", list(plan.subset)], len(self.obs["hand"]))
        for mv in moves[:-1]:
            trial.step(mv)
        before = trial.state_hash()
        low = float(trial.preview_play(moves[-1][1], rolls="low").total)
        self.used += 1
        keys = self.keys
        chance = "j_bloodstone" in keys or any(
            self.obs["hand"][i].get("key") == "m_lucky" for i in plan.subset)
        est = low
        if chance and self.used < cap:
            high = float(trial.preview_play(moves[-1][1], rolls="high").total)
            self.used += 1
            est += (high - low) * (.5 if "j_bloodstone" in keys else .2)
        assert trial.state_hash() == before
        result = replace(plan, estimated_score=est, engine_lower_bound=low,
                         lethal_status="certified" if low >= self.needed else "not_lethal")
        self.cache[key] = result
        return result


def best_pair(plans):
    """Each winner is a whole executable plan, including ties and empty swaps."""
    estimated = max(plans, key=lambda p: (p.estimated_score, -p.total_swap_cost))
    low = max(plans, key=lambda p: (p.engine_lower_bound if p.engine_lower_bound is not None
                                   else -1, -p.total_swap_cost))
    return estimated, low


class HandOrder(LegacyOrder):
    """Generate physical alternatives without spending unmetered engine calls."""
    def options(self, sub, plan):
        left = self.budget - len(plan.joker_swaps)
        if left <= 0:
            return [plan]
        held = list(_held_orders(self.hand, sub, self.keys, left))
        options = {(): plan}
        for played in self._played_orders(sub):
            for h in held:
                hp = _merge(len(self.hand), played, h)
                if len(hp.left) <= left and hp.left not in options:
                    options[hp.left] = replace(plan, hand_swap_plan=hp.left,
                                               heuristic_conservative=None)
        # Prioritize face-first / additive-before-multiplicative for short budgets.
        def priority(p):
            order = Positions.fold(len(self.hand), 0, [["SwapHandLeft", i]
                                                       for i in p.hand_swap_plan]).hand_new_to_old
            scored = [self.hand[i] for i in order if i in scoring]
            face = scored and scored[0].get("rank") in ("King", "Queen", "Jack")
            add = sum(k for k,c in enumerate(scored) if c.get("key") == "m_mult" or c.get("edition") == "holo")
            mul = sum(k for k,c in enumerate(scored) if c.get("key") == "m_glass" or c.get("edition") == "polychrome")
            return (bool(face and "j_photograph" in self.keys and "j_hanging_chad" in self.keys),
                    mul-add, -p.total_swap_cost)
        if len(options) == 1:
            return [plan]
        scoring = set(self.game.scoring_cards(sub)[1])
        return sorted(options.values(), key=priority, reverse=True)

    def optimize(self, plan, meter, ceiling):
        if not meter.opaque.isdisjoint(plan.subset):
            unknown = meter.check(plan, ceiling=ceiling)
            return unknown, unknown
        checked = []
        for candidate in self.options(plan.subset, plan):
            result = meter.check(candidate, ceiling=ceiling)
            if result.engine_lower_bound is not None:
                checked.append(result)
            if meter.used >= ceiling:
                break
        return best_pair(checked or [plan])
