"""V2.1 physical card order. Indices in policy actions refer to the *original* hand.

A decision contains at most one plan per candidate. Only the expanded raw moves
go to Jackdaw and to the replay tape. No game handle or private state is an input.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from typing import Any

from jackdaw.core.game import Game, IllegalActionError

from stage2.control import DEFAULT_MAX_FREE_MOVES
from stage2.tactics import RANK_TO_IDX

Move = list[Any]
Order = tuple[int, ...]


def public_obs(obs: dict) -> dict:
    """Mask even a previously revealed face-down card before scoring/features."""
    for area in ("hand", "jokers", "consumables"):
        cards = obs.get(area) or ()
        if any(c.get("face_down") for c in cards):
            obs = {**obs, area: [
                {"face_down": True, "forced": bool(c.get("forced"))}
                if c.get("face_down") else c for c in cards
            ]}
    for area in ("shop","pack"):
        group = obs.get(area)
        if not group:
            continue
        for zone in ("cards","jokers","boosters","vouchers"):
            rows = group.get(zone) or ()
            if any(c.get("face_down") for c in rows):
                group = {**group, zone: [{"face_down":True} if c.get("face_down") else c for c in rows]}
                obs = {**obs, area:group}
    return obs


def forced_indices(hand: list[dict]) -> tuple[int, ...]:
    return tuple(i for i, c in enumerate(hand)
                 if c.get("forced") or (c.get("ability") or {}).get("forced_selection"))


@dataclass(frozen=True)
class SwapPlan:
    left: Order                    # SwapHandLeft argument at each step
    old_to_new: Order

    def moves(self) -> list[Move]:
        return [["SwapHandLeft", i] for i in self.left]

    def remap(self, sub: Order) -> list[int]:
        return sorted(self.old_to_new[i] for i in sub)


@lru_cache(maxsize=16384)
def _merge(n: int, played: Order, held: Order) -> SwapPlan:
    """Min-inversion linear extension of disjoint chains, including all gaps.

    Unconstrained indices may stay in ascending order: uncrossing any inverted
    pair of them strictly decreases inversions. Emitting a chain head costs the
    number of still-unemitted smaller indices. DP jointly optimizes both chains;
    optimizing played and held independently can double-count shared motion.
    """
    mask = sum(1 << i for i in played + held)
    free = tuple(i for i in range(n) if not (mask >> i) & 1)
    chains = tuple(c for c in (played, held, free) if c)
    if all(all(a < b for a, b in zip(c, c[1:])) for c in chains):
        return SwapPlan((), tuple(range(n)))

    @lru_cache(None)
    def solve(remaining: int) -> tuple[int, Order]:
        if not remaining:
            return 0, ()
        best = (n * n + 1, ())
        for chain in chains:
            for i in chain:
                bit = 1 << i
                if remaining & bit:
                    cost, tail = solve(remaining ^ bit)
                    best = min(best, (cost + (remaining & (bit - 1)).bit_count(), (i,) + tail))
                    break
        return best

    _, order = solve((1 << n) - 1)
    solve.cache_clear()
    current = list(range(n))
    left, inverse = [], [0] * n
    for pos, old in enumerate(order):
        j = current.index(old, pos)
        left.extend(range(j, pos, -1))
        current.insert(pos, current.pop(j))
        inverse[old] = pos
    return SwapPlan(tuple(left), tuple(inverse))


def plan_order(n: int, played: Order, held: Order = (),
               budget: int = DEFAULT_MAX_FREE_MOVES) -> SwapPlan | None:
    """A full permutation or two partial relative orders (new -> old)."""
    played, held = tuple(played), tuple(held)
    ids = played + held
    if n < 0 or len(set(ids)) != len(ids) or any(not 0 <= i < n for i in ids):
        raise ValueError("invalid hand indices")
    plan = _merge(n, played, held)
    return plan if len(plan.left) <= max(0, min(DEFAULT_MAX_FREE_MOVES, budget)) else None


def death_moves(n: int, action: Move, budget: int) -> list[Move] | None:
    """DirectedDeath(item, overwrite, copy_from[, raw_kind]) -> legal physical order."""
    _, item, dst, src, *kind = action
    raw = kind[0] if kind else "UseConsumable"
    if raw not in ("UseConsumable", "PickPackCard", "BuyAndUse"):
        raise ValueError(raw)
    if not (0 <= dst < n and 0 <= src < n and dst != src):
        return None
    # The two cards must cross once, and each intervening card must
    # cross at least one endpoint. Moving dst alone attains this bound.
    if dst - src > min(DEFAULT_MAX_FREE_MOVES, max(0, budget)):
        return None
    if dst < src:
        return [[raw, item, [dst, src]]]
    return [["SwapHandLeft", i] for i in range(dst, src, -1)] + [[raw, item, [src, src + 1]]]


def expand_move(action: Move, plan: SwapPlan | None, n: int, budget: int) -> list[Move]:
    if action[0] == "DirectedDeath":
        moves = death_moves(n, action, budget)
        if moves is None:
            raise ValueError("unreachable directed Death")
        return moves
    if plan and plan.left:
        if action[0] != "PlayHand" or len(plan.left) > budget:
            raise ValueError("invalid play plan")
        return plan.moves() + [["PlayHand", plan.remap(action[1])]]
    return [action]


# A repeat alone usually commutes. Only consider permutations if it can
# change *which* card triggers or the order of additive/multiplicative effects.
_ADD = {"j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
        "j_fibonacci", "j_even_steven", "j_scholar", "j_smiley", "j_onyx_agate",
        "j_walkie_talkie"}
_MUL = {"j_photograph", "j_triboulet", "j_ancient", "j_idol", "j_bloodstone"}
_HELD_ADD = {"j_shoot_the_moon", "j_raised_fist"}
_REPEAT = {"j_dusk", "j_selzer", "j_hack", "j_sock_and_buskin", "j_mime",
           "j_blueprint", "j_brainstorm"}
# Ride the Bus must re-evaluate the face-card reset before accepting a lethal.
_SENSITIVE = _ADD | _MUL | _HELD_ADD | _REPEAT | {
    "j_hanging_chad", "j_baron", "j_ride_the_bus", "j_obelisk", "j_green_joker", "j_square",
    "j_trousers", "j_runner", "j_wee", "j_vampire", "j_supernova", "j_space",
}


def _shadow(obs: dict) -> Game:
    """Jackdaw requires ids in its input schema. Supply fresh positional labels.

    The deck in player_view is a public multiset. Only the immediate score
    under fixed roll bounds is read, never a draw or the live game's RNG.
    """
    view = {k: obs[k] for k in (
        "format", "phase", "run", "game", "blind", "blinds", "current_round", "hands",
        "deck", "deck_size", "discard_size", "vouchers", "tags", "consumable_usage",
    ) if k in obs}
    view.update(shop=None, pack=None, last_play=None, last_score=None)
    label = 1
    for area in ("jokers", "hand", "consumables", "play"):
        view[area] = []
        for card in obs.get(area) or ():
            clean = {k: card[k] for k in card if k != "id"}
            clean["id"] = label
            label += 1
            view[area].append(clean)
    return Game.from_player_view(view)


@dataclass(frozen=True)
class OrderedScore:
    estimate: float
    conservative: float
    plan: SwapPlan


def _held_orders(hand: list[dict], sub: Order, keys: set[str], budget: int):
    """Stable permutations of distinct held effects, ignoring inert cards."""
    if not keys & _HELD_ADD:
        yield ()
        return
    remaining = [i for i in range(len(hand)) if i not in sub]
    ranks = {i: RANK_TO_IDX.get(hand[i].get("rank"), 99) for i in remaining}
    low = min(ranks.values(), default=99)
    groups = {}
    for i in remaining:
        c = hand[i]
        fist = "j_raised_fist" in keys and ranks[i] == low
        moon = "j_shoot_the_moon" in keys and c.get("rank") == "Queen"
        baron = "j_baron" in keys and c.get("rank") == "King"
        steel = c.get("key") == "m_steel"
        if fist or moon or baron or steel:
            sig = (fist, moon, baron, steel, c.get("seal") == "Red", bool(c.get("debuff")))
            groups.setdefault(sig, []).append(i)
    if not any(a or b for a, b, *_ in groups) or (
        not any(c or d for _, _, c, d, *_ in groups) and sum(s[0] for s in groups) < 2
    ):
        yield ()
        return

    def visit(tails, prefix, left):
        if not tails:
            yield prefix
            return
        for j, chain in enumerate(tails):
            head = chain[0]
            cost = sum(i < head for t in tails for i in t)
            if cost <= left:
                rest = tails[:j] + ([chain[1:]] if len(chain) > 1 else []) + tails[j+1:]
                yield from visit(rest, prefix + (head,), left - cost)

    yield from visit(list(groups.values()), (), budget)


class HandOrder:
    """One public simulator per sensitive decision, shared across top candidates."""
    @classmethod
    def create(cls, obs: dict, budget: int) -> HandOrder | None:
        hand = obs.get("hand") or []
        keys = {j.get("key") for j in obs.get("jokers") or ()
                if not j.get("face_down") and not j.get("debuff")}
        if not keys & _SENSITIVE and not any(
            not c.get("face_down") and (c.get("key") in ("m_mult", "m_glass", "m_lucky", "m_steel")
            or c.get("edition") in ("holo", "polychrome") or c.get("seal") == "Red")
            for c in hand
        ):
            return None
        # Don't optimize guessed stand-ins for hidden cards.
        if any(c.get("face_down") for area in ("hand", "jokers") for c in obs.get(area) or ()):
            return None
        blind = obs.get("blind") or {}
        if blind.get("key") == "bl_hook" and not blind.get("disabled"):
            # roll_bound does not bound random discard selection. Rank the
            # visible hand without pretending to know which cards will go.
            obs = {**obs, "blind": {**blind, "disabled": True}}
        try:
            return cls(_shadow(obs), hand, keys, budget)
        except (ValueError, KeyError):
            # Partial views (e.g. old offline formats) retain the baseline scorer.
            return None

    def __init__(self, game: Game, hand: list[dict], keys: set[str], budget: int):
        self.game, self.hand, self.keys = game, hand, keys
        self.budget = min(DEFAULT_MAX_FREE_MOVES, max(0, budget))
        self.states = {(): game}

    def _played_orders(self, sub: Order):
        scoring = tuple(sorted(self.game.scoring_cards(sub)[1]))
        keys = self.keys
        cards = [self.hand[i] for i in scoring]
        add = keys & _ADD or any(c.get("key") in ("m_mult", "m_lucky") or
                               c.get("edition") == "holo" for c in cards)
        mul = keys & _MUL or any(c.get("key") == "m_glass" or
                               c.get("edition") == "polychrome" for c in cards)
        chad = "j_hanging_chad" in keys
        photo = "j_photograph" in keys
        if len(scoring) < 2 or not (chad or photo or (add and mul)):
            return [()]
        if not (add and mul) and not (photo and (
            any(c.get("seal") == "Red" for c in cards) or "j_pareidolia" in keys or
            any(c.get("debuff") for c in cards)
        )):
            # Chad alone (or with equal Photograph triggers): only first matters.
            if not chad:
                return [()]
            return [(i,) + scoring[:p] + scoring[p+1:] for p, i in enumerate(scoring)]
        return permutations(scoring)

    def optimize(self, sub: Order) -> OrderedScore | None:
        hand, budget = self.hand, self.budget
        n = len(hand)
        held = list(_held_orders(hand, sub, self.keys, budget)) if budget else [()]
        played = self._played_orders(sub) if budget else [()]
        stochastic = "j_bloodstone" in self.keys or any(hand[i].get("key") == "m_lucky" for i in sub)
        best = None
        seen = set()
        for p in played:
            for h in held:
                plan = _merge(n, p, h)
                swaps = plan.left
                if len(swaps) > budget or swaps in seen:
                    continue
                seen.add(swaps)
                trial = self.states.get(swaps)
                if trial is None:
                    trial = self.game.clone()
                    for i in swaps:
                        trial.step(["SwapHandLeft", i])
                    if len(self.states) < 64:
                        self.states[swaps] = trial
                indices = plan.remap(sub)
                try:
                    low = float(trial.preview_play(indices, rolls="low").total)
                    # A ranking proxy for random effects, never used for lethal.
                    est = low
                    if stochastic:
                        high = float(trial.preview_play(indices, rolls="high").total)
                        est += (high - low) * (0.5 if "j_bloodstone" in self.keys else 0.2)
                except IllegalActionError:
                    continue
                if best is None or (est, -len(swaps)) > (best.estimate, -len(best.plan.left)):
                    best = OrderedScore(est, low, plan)
        return best
