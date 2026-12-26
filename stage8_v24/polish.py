"""Better joker and card order for the play the policy chose. Same cards, public information only.

The policy's candidate orders are heuristic and miss many Blueprint and Brainstorm placements. This
step runs after the choice, so it belongs to the environment and never touches a log-probability.
"""
from __future__ import annotations
from dataclasses import replace
from itertools import permutations
from stage5.actions import perm_to_swaps
from stage8_v231.plan import PlanResult

CLOSE=.999      # Stop once this share of the attainable score is reached.
FULL=6          # Try every joker order up to this many jokers.
LEADERS=3       # Joker orders that also get their card orders searched.
CARD_ORDERS=24


def _moved(order):
    """Every order that differs by taking one joker out and putting it back elsewhere."""
    for i in range(len(order)):
        rest=order[:i]+order[i+1:]
        for j in range(len(order)):
            if j!=i:
                yield rest[:j]+(order[i],)+rest[j:]


class _Bench:
    """Scores arrangements of one play on throwaway copies of the public shadow board."""
    def __init__(self,battle,subset):
        meter=battle.meter
        self.base,self.subset,self.n=meter.base,subset,len(meter.obs["hand"])
        lucky=any(meter.obs["hand"][i].get("key")=="m_lucky" for i in subset)
        self.weight=.5 if "j_bloodstone" in meter.keys else .2 if lucky else 0
        self.boards={}

    def board(self,perm):
        game=self.boards.get(perm)
        if game is None:
            game=self.base
            swaps=perm_to_swaps(perm)
            if swaps:
                game=game.clone()
                for move in swaps:
                    game.step(move)
            self.boards[perm]=game
        return game

    def score(self,perm,hand_swaps=()):
        """(expected, certain) score of the play in this arrangement."""
        game,place=self.board(perm),list(range(self.n))
        if hand_swaps:
            game=game.clone()
            for i in hand_swaps:
                game.step(["SwapHandLeft",i])
                place[i],place[i-1]=place[i-1],place[i]
        played=[p for p,old in enumerate(place) if old in self.subset]
        low=float(game.preview_play(played,rolls="low").total)
        if not self.weight:
            return low,low
        return low+self.weight*(float(game.preview_play(played,rolls="high").total)-low),low


def polish(battle,plan,best,budget):
    """The given plan, or a better arrangement when the attainable score `best` is out of its reach.

    A plan that already clears the blind is kept, since its order may serve money or growth instead.
    """
    meter=battle.meter
    if meter.base is None or battle.keep or not plan.subset or not meter.opaque.isdisjoint(plan.subset):
        return plan
    bench=_Bench(battle,frozenset(plan.subset))
    top,low=bench.score(plan.joker_perm,plan.hand_swap_plan)
    if low>=meter.needed or top>=CLOSE*best:
        return plan
    start=tuple(range(len(plan.joker_perm)))
    movable=all(meter.base.check(["SwapJokersLeft",i]) is None for i in range(1,len(start)))
    orders=[plan.joker_perm,start]
    if movable:
        orders+=[*_moved(plan.joker_perm),*_moved(start)]
        if len(start)<=FULL:
            orders+=permutations(start)
    found,keep={},(top,low,plan.joker_perm,plan.hand_swap_plan)
    for perm in dict.fromkeys(orders):
        cost=len(perm_to_swaps(perm))
        if cost>budget:
            continue
        found[perm]=bench.score(perm)
        if found[perm][0]>keep[0]:
            keep=(*found[perm],perm,())
        if keep[0]>=CLOSE*best:
            break
    if keep[0]<CLOSE*best and battle.order:
        for perm in sorted(found,key=lambda p:-found[p][0])[:LEADERS]:
            swaps=perm_to_swaps(perm)
            seed=PlanResult(perm,tuple(map(tuple,swaps)),subset=plan.subset)
            for option in battle.order.options(plan.subset,seed)[:CARD_ORDERS]:
                if not option.hand_swap_plan or option.total_swap_cost>budget:
                    continue
                got=bench.score(perm,option.hand_swap_plan)
                if got[0]>keep[0]:
                    keep=(*got,perm,option.hand_swap_plan)
            if keep[0]>=CLOSE*best:
                break
    est,low,perm,hand_swaps=keep
    if est<=top*1.0001:
        return plan
    return replace(plan,joker_perm=perm,joker_swaps=tuple(map(tuple,perm_to_swaps(perm))),hand_swap_plan=tuple(hand_swaps),
                   estimated_score=est,heuristic_conservative=None,engine_lower_bound=low,
                   lethal_status="certified" if low>=meter.needed else "not_lethal")
