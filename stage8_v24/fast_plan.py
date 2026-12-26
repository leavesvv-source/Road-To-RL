"""Drop-in PreviewBudget and HandOrder: same engine calls, budget and results."""
from __future__ import annotations
from dataclasses import replace
import stage8_v231.features as F
from stage8.hand_order import _held_orders, _merge
from stage8_v231.plan import HandOrder, MAX_FREE, PlanResult, PreviewBudget


class FastPreviewBudget(PreviewBudget):
    """preview_play never mutates, so one arranged board serves every subset."""
    def __init__(self,obs,can_discard,preview=True):
        super().__init__(obs,can_discard,preview)
        self.boards={}
        self.blood="j_bloodstone" in self.keys
        self.lucky=frozenset(i for i,c in enumerate(self.obs["hand"]) if c.get("key")=="m_lucky")

    def board(self,plan):
        key=(plan.joker_perm,plan.hand_swap_plan)
        hit=self.boards.get(key)
        if hit is None:
            assert plan.total_swap_cost<=MAX_FREE
            order=list(range(len(self.obs["hand"])))
            game=self.base
            if plan.joker_swaps or plan.hand_swap_plan:
                game=game.clone()
                for move in plan.joker_swaps:
                    game.step(list(move))
                for i in plan.hand_swap_plan:
                    game.step(["SwapHandLeft",i])
                    order[i],order[i-1]=order[i-1],order[i]
            inverse=[0]*len(order)
            for new,old in enumerate(order):
                inverse[old]=new
            hit=self.boards[key]=(game,inverse)
        return hit

    def check(self,plan,*,ceiling=None):
        key=(plan.subset,plan.joker_perm,plan.hand_swap_plan)
        hit=self.cache.get(key)
        if hit is not None:
            return hit
        cap=self.limit if ceiling is None else min(self.limit,ceiling)
        if self.base is None or self.used>=cap or not self.opaque.isdisjoint(plan.subset):
            return replace(plan,engine_lower_bound=None,lethal_status="unknown")
        assert plan.subset
        game,inverse=self.board(plan)
        played=sorted(inverse[i] for i in plan.subset)
        low=float(game.preview_play(played,rolls="low").total)
        self.used+=1
        est=low
        if (self.blood or not self.lucky.isdisjoint(plan.subset)) and self.used<cap:
            high=float(game.preview_play(played,rolls="high").total)
            self.used+=1
            est+=(high-low)*(.5 if self.blood else .2)
        result=PlanResult(plan.joker_perm,plan.joker_swaps,plan.hand_swap_plan,est,
            plan.heuristic_conservative,low,"certified" if low>=self.needed else "not_lethal",plan.subset)
        self.cache[key]=result
        return result


class FastHandOrder(HandOrder):
    """Hand orders depend on (subset, swaps left), so joker plans can share them."""
    def options(self,sub,plan):
        left=self.budget-len(plan.joker_swaps)
        if left<=0:
            return [plan]
        memo=self.__dict__.setdefault("_v24_memo",{})
        rows=memo.get((sub,left))
        if rows is None:
            rows=memo[sub,left]=self._ranked(sub,left)
        if len(rows)==1:
            return [plan]
        return [PlanResult(plan.joker_perm,plan.joker_swaps,h,plan.estimated_score,None,
                           plan.engine_lower_bound,plan.lethal_status,plan.subset) if h else plan
                for h in rows]

    def _ranked(self,sub,left):
        hand,n=self.hand,len(self.hand)
        held=list(_held_orders(hand,sub,self.keys,left))
        found={():None}
        for played in self._played_orders(sub):
            for h in held:
                swaps=_merge(n,played,h).left
                if len(swaps)<=left:
                    found.setdefault(swaps)
        if len(found)==1:
            return ((),)
        scoring=set(self.game.scoring_cards(sub)[1])
        first="j_photograph" in self.keys and "j_hanging_chad" in self.keys
        def priority(swaps):
            order=list(range(n))
            for i in swaps:
                order[i],order[i-1]=order[i-1],order[i]
            scored=[hand[i] for i in order if i in scoring]
            add=mul=0
            for k,c in enumerate(scored):
                if c.get("key")=="m_mult" or c.get("edition")=="holo":
                    add+=k
                if c.get("key")=="m_glass" or c.get("edition")=="polychrome":
                    mul+=k
            face=bool(first and scored and scored[0].get("rank") in ("King","Queen","Jack"))
            return face,mul-add,-len(swaps)
        return tuple(sorted(found,key=priority,reverse=True))


REFERENCE=(PreviewBudget,HandOrder)
FAST=(FastPreviewBudget,FastHandOrder)


def use(pair):
    F.PreviewBudget,F.HandOrder=pair


def install():
    """Per process. Spawned workers must call it themselves."""
    use(FAST)
