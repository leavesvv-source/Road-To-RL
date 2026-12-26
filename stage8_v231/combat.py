"""Frozen V23 feature layout, with separate preview and commit plans."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations, permutations

import bc_pilot
import numpy as np

from stage3.fast_tactics import _STATIC_JOKER_OPS
from stage4.build import _joker_powers
from stage5.actions import _card_value_score, _joker_order_score, perm_to_swaps
from stage8.mechanics import CENTERS
from stage8_v23 import features as v
from stage8_v23.arrange import _make_plan, _XMULT_JOKERS
from stage8_v23.features import (
    ACTION_KIND_TO_ID, PAD_ID, CAND_NUM_DIM, COMBAT_CONSUMABLE_PRIORITY,
    PLANET_TO_HAND, _card_mask_row, _death_features, _safe_tarot_targets,
    describe, obj_id, outcome, encode_state_tokens_v23,
)
from .plan import MAX_FREE, PlanResult, HandOrder


def subsets_for(n, forced, mode):
    if mode not in ("E4", "E5", "E6"):
        return v._enumerate_combat_subsets(n, list(forced))
    if n > v.MAX_HAND_SLOTS:
        # Beyond the frozen model's pooling width, keep every size and forced card.
        free = [i for i in range(n) if i not in forced]
        width = v.MAX_HAND_SLOTS-len(forced)
        windows = (sorted([*forced, *free[i:i+width]]) for i in range(0,len(free),width-4))
        return list(dict.fromkeys(tuple(w[i] for i in s) for w in windows
            for s in subsets_for(len(w), [w.index(i) for i in forced], mode)))
    forced = set(forced)
    return [s for k in range(max(1, len(forced)), min(n, 5)+1)
            for s in combinations(range(n), k) if forced.issubset(s)]


@lru_cache(maxsize=512)
def _orders(n, legal, adds, muls):
    """Exhaust <=6. Two pure scoring orders commute if every +/x pair agrees.
    Keep the cheapest legal representative. Supersets of + before x dominate
    subsets at equal or lower cost for nonnegative additions.
    """
    ident = tuple(range(n))
    if n > 6:
        rule = tuple(sorted(ident, key=lambda i: i in muls))
        return [rule] + [ident[:i-1]+(i,i-1)+ident[i+1:] for i in legal]
    if not adds or not muls:
        return []
    pairs = [(a,b) for a in adds for b in muls if a!=b]
    by_signature = {}
    for perm in permutations(ident):
        swaps = perm_to_swaps(perm)
        if len(swaps)>MAX_FREE or any(i not in legal for _,i in swaps):
            continue
        sig = frozenset((i,j) for i,j in pairs if perm.index(i)<perm.index(j))
        if sig not in by_signature or len(swaps)<by_signature[sig][0]:
            by_signature[sig] = len(swaps),perm
    return [perm for sig,(cost,perm) in by_signature.items()
            if cost and not any(sig<other and c<=cost for other,(c,_) in by_signature.items())]


def pure_scoring(jokers):
    """Keep the old branch if copying could select a non-score trigger."""
    if any(j.get("face_down") for j in jokers):
        return False
    keys = {j.get("key") for j in jokers}
    if keys & {"j_ceremonial","j_perkeo","j_midas_mask","j_vampire"}:
        return False
    copiers = {"j_blueprint","j_brainstorm"}
    if not keys & copiers:
        return True
    score_only = {"j_hanging_chad","j_photograph","j_triboulet","j_sock_and_buskin",
                  "j_baron","j_even_steven","j_odd_todd","j_fibonacci","j_smiley"}
    targets = {k for k in keys-copiers if CENTERS.get(k,{}).get("blueprint_compat")}
    return all(k in _STATIC_JOKER_OPS or k in score_only for k in targets)


def scoring_orders(obs, raw, plans):
    js = obs["jokers"]
    legal = tuple(sorted(a[1] for a in raw if a[0]=="SwapJokersLeft"))
    if len(js)<2 or not legal:
        return plans
    adds, muls = [], []
    for i,j in enumerate(js):
        _,add,mul,_ = _joker_powers(j)
        key = j.get("key")
        if add or (key in _STATIC_JOKER_OPS and _STATIC_JOKER_OPS[key][2]) or key in ("j_abstract","j_bootstraps","j_supernova","j_green_joker",
                           "j_raised_fist","j_fortune_teller","j_mystic_summit","j_trousers"):
            adds.append(i)
        if mul>1 or key in _XMULT_JOKERS:
            muls.append(i)
    base = _joker_order_score(js, plans[0].perm)
    seen = {p.perm for p in plans}
    for perm in _orders(len(js),legal,tuple(adds),tuple(muls)):
        if perm in seen:
            continue
        seen.add(perm)
        p = _make_plan(js,perm,base,MAX_FREE,False,"score")
        if p and all(i in legal for _,i in p.swaps):
            plans.append(p)
    return plans


def signature(meter, sub):
    kind, scoring = meter.base.scoring_cards(sub)
    held = tuple(i for i,c in enumerate(meter.obs["hand"]) if i not in sub and
                 (c.get("key") in ("m_steel","m_gold") or c.get("seal") == "Blue"
                  or c.get("rank") in ("King","Queen")))
    return kind, sum(1 << i for i in scoring), held, len(sub)


def _rank(p):
    return p.estimated_score, -p.total_swap_cost


class PlayTable:
    """One entry per (subset, permutation). Unchecked entries stay unknown."""
    def __init__(self, obs, raw, scorer, mode, meter, *, legacy_cap=False):
        self.meter = meter
        obs = meter.obs
        hand = obs["hand"]
        self.can_disc = v.can_discard_from_obs(obs, raw)
        self.budget = v._hand_budget(raw, len(hand), MAX_FREE)
        self.subs = subsets_for(len(hand), v.forced_indices(hand), "E3" if legacy_cap else mode)
        keys = v.active(obs)
        if len(hand)>10 and (legacy_cap or mode in ("E1b","E2","E3")):
            growth, _ = v.growth_subsets(obs, self.subs, keys, self.can_disc)
            self.subs = list(dict.fromkeys(self.subs+growth))
        self.jps = v.build_joker_plans(obs, raw, ["PlayHand", []], MAX_FREE)
        self.pure = pure_scoring(obs["jokers"])
        self.auto = mode!="E1b" and self.pure
        if self.auto:
            self.jps = scoring_orders(obs, raw, self.jps)
        self.rows = {s: [] for s in self.subs}
        self.checked = {}
        for jp in self.jps:
            view = v._apply_joker_perm_obs(obs, jp.perm) if jp.swaps else obs
            scores = v._score_subsets_fast(view, self.subs, scorer)
            for sub,(e,c,banned) in zip(self.subs, scores, strict=True):
                self.rows[sub].append(PlanResult.from_joker(jp, subset=sub,
                    estimated_score=0 if banned else e, heuristic_conservative=0 if banned else c))
        self.order = HandOrder(meter.base, hand, keys, self.budget) if meter.base else None
        if self.order:
            self.probe()

    def check(self, s, i, ceiling):
        key = (s, i)
        if key in self.checked or not self.order or self.meter.used >= ceiling:
            return
        est, safe = self.order.optimize(self.rows[s][i], self.meter, ceiling)
        if safe.engine_lower_bound is not None:
            self.checked[key] = (est, safe)
            self.rows[s][i] = safe if safe.certified_lethal else est

    def probe(self):
        m = self.meter
        cap = m.limit - (3 if len(self.jps)>1 else 1)
        seen = set()
        for s in sorted(self.subs, key=lambda s: max(map(_rank, self.rows[s])), reverse=True):
            if m.used >= cap:
                break
            sig = signature(m, s)
            if sig in seen:
                continue
            seen.add(sig)
            rows = self.rows[s]
            best = max(range(len(rows)), key=lambda i: _rank(rows[i]))
            # A native scorer can miss a conditional multiplier. Also try the rule leader.
            alt = max(range(len(rows)), key=lambda i: self.jps[i].score_ratio)
            probes = [0, best, alt]
            if self.auto:
                probes.extend(i for i,p in enumerate(self.jps) if p.tag.startswith("copy_"))
            for i in dict.fromkeys(probes):
                self.check(s, i, min(cap, m.used+3))
                if self.auto and i == 0 and rows[0].certified_lethal:
                    break

    def indices(self, s):
        rows = self.rows[s]
        cert = [i for i,p in enumerate(rows) if p.certified_lethal]
        if not self.auto:
            if cert or not self.pure:
                return cert or list(range(len(rows)))
            # E1b keeps the old proposal set and conditional head, constrained
            # to rows which can deliver the displayed score. E2 also searches
            # new orders, preserves existing lethal and minimizes swap cost.
            best = max(p.estimated_score for p in rows)
            return [i for i,p in enumerate(rows) if p.estimated_score==best]
        if 0 in cert:
            return [0]
        return [max(cert or range(len(rows)), key=lambda i: _rank(rows[i]))]

    def commit(self, sub, i):
        """Spend the reserved checks on the selected pair and its identity control."""
        m = self.meter
        self.check(sub, i, m.limit if i == 0 else max(1,m.limit-1))
        self.check(sub, 0, m.limit)
        rows = self.rows[sub]
        if self.auto:
            if rows[0].certified_lethal:
                return rows[0]
            if not any(p.certified_lethal for p in rows):
                for k in sorted(range(len(rows)),key=lambda k: _rank(rows[k]),reverse=True):
                    if m.used >= m.limit:
                        break
                    self.check(sub, k, m.limit)
            known = [p for p in rows if p.engine_lower_bound is not None]
            if known:
                return max([p for p in known if p.certified_lethal] or known, key=_rank)
        return rows[i]


def build_combat(obs, raw_legal, scorer, mode, meter, *, pre_boss_jokers, max_ante_cleared,
                 legacy_cap=False):
    obs = meter.obs
    table = PlayTable(obs, raw_legal, scorer, mode, meter, legacy_cap=legacy_cap)
    hand = obs["hand"]
    n = len(hand)
    j_keys = v.active(obs)
    hands_left = obs["current_round"]["hands_left"]
    needed = meter.needed
    subsets, can_disc, budget = table.subs, table.can_disc, table.budget
    disc_jplans = v.build_joker_plans(obs, raw_legal, ["Discard", []], MAX_FREE) if can_disc else []
    id_jplan = table.jps[0]
    choices = {s: table.indices(s) for s in subsets}
    winners = {s: max((table.rows[s][i] for i in choices[s]), key=_rank) for s in subsets}
    lethal = [p for p in winners.values() if p.certified_lethal]
    has_certified_lethal = bool(lethal)
    only_lethal = False
    if lethal:
        room = len(obs["consumables"]) < obs["game"].get("consumable_slots",2)
        def priority(p):
            resources = sum(1 for i,c in enumerate(hand) if i not in p.subset and
                not c.get("debuff") and (c.get("key")=="m_gold" or (room and c.get("seal")=="Blue")))
            return resources, -p.total_swap_cost, p.engine_lower_bound
        top = max(lethal, key=priority)
        only_lethal = not v.has_public_farm_reason(obs, can_disc, top.subset)
        if only_lethal and mode in ("E1b", "E2"):
            return (["PlayHand", list(top.subset)], top), None
    if only_lethal and len(lethal)==1 and len(choices[top.subset])==1:
        return (["PlayHand", list(top.subset)], top), None
    est_by_sub = {s:p.estimated_score for s,p in winners.items()}
    cons_by_sub = {s:p.engine_lower_bound if p.engine_lower_bound is not None
                   else p.heuristic_conservative for s,p in winners.items()}
    ranked_subs = sorted(subsets, key=lambda s: _rank(winners[s]), reverse=True)
    max_est = est_by_sub[ranked_subs[0]]
    max_est_pos = max(1., max_est)
    eval_game = meter.base
    # Frozen V23 columns 0:32. Pool card counts once for both action types.
    if only_lethal:
        subsets = [s for s in subsets if winners[s].certified_lethal]
    selected = np.zeros((len(subsets), n), np.float32)
    for i,sub in enumerate(subsets):
        selected[i,list(sub)] = 1
    attrs = np.array([(
        _card_value_score(c,obs), c.get("key")=="m_steel", c.get("key")=="m_glass",
        c.get("seal")=="Red", c.get("seal")=="Blue", c.get("key")=="m_gold",
        c.get("seal")=="Purple", c.get("rank") in ("Jack","Queen","King"),
        c.get("rank")=="King", bool(c.get("debuff")), bool(c.get("face_down")),
        c.get("suit") in ("Spades","Clubs"),
    ) for c in hand], np.float32)
    chosen = selected @ attrs
    held = attrs.sum(0) - chosen
    k = selected.sum(1)
    scores = np.array([est_by_sub[s] for s in subsets])
    cons = np.array([cons_by_sub[s] for s in subsets])
    play = np.zeros((len(subsets),CAND_NUM_DIM),np.float32)
    play[:,0] = 1
    play[:,1] = k/5
    play[:,2] = np.clip(np.log1p(scores)/15,0,1.5)
    play[:,3] = scores/max_est_pos
    play[:,4] = np.clip(scores/needed,0,2)
    play[:,5] = np.clip(cons/needed,0,2)
    play[:,6] = [winners[s].certified_lethal for s in subsets]
    play[:,7] = np.clip(scores*hands_left/needed,0,3)
    play[:,8] = [s==ranked_subs[0] for s in subsets]
    play[:,9] = np.minimum(held[:,1]/4,1.5)
    play[:,10] = chosen[:,2]/4
    play[:,11] = np.minimum(chosen[:,3]/3,1.5)
    play[:,12] = np.minimum(held[:,4]/2,1.5)
    play[:,13] = np.minimum(held[:,5]/3,1.5)
    play[:,14] = (n>k) & (held[:,11]>=n-k)
    play[:,15] = (k==4) & ("j_square" in j_keys)
    play[:,16] = chosen[:,7]/5
    play[:,17] = np.minimum(held[:,8]/4,1.5)
    play[:,18:20] = chosen[:,9:11]/5
    play[:,20] = has_certified_lethal
    play[:,21] = has_certified_lethal*(1-play[:,6])
    play[:,26] = [len(winners[s].hand_swap_plan)/10 for s in subsets]

    actions, c_kinds, c_objs, c_nums, c_masks, p_plans_list = [], [], [], [], [], []
    def append(act, kind, obj, row, mask, plans):
        actions.append(act)
        c_kinds.append(ACTION_KIND_TO_ID[kind])
        c_objs.append(obj)
        c_nums.append(row)
        c_masks.append(mask)
        p_plans_list.append(plans)

    masks = selected[:,:v.MAX_HAND_SLOTS]
    for sub,f,mask in zip(subsets,play,masks):
        act = ["PlayHand",list(sub)]
        outcome(f,obs,act,j_keys,eval_game)
        append(act,act[0],PAD_ID,f,mask,[table.jps[i] for i in choices[sub]])

    if can_disc and not only_lethal:
        disc = np.zeros_like(play)
        disc[:,1] = k/5
        disc[:,4] = min(max_est/needed,2)
        disc[:,9] = play[:,9]
        disc[:,10] = np.minimum(held[:,2]/4,1.5)
        disc[:,12] = np.minimum(chosen[:,6]/2,1.5)
        disc[:,20] = has_certified_lethal
        disc[:,22] = 1
        disc[:,25] = np.clip(held[:,0]/(2*np.maximum(1,n-k)),0,1.5)
        disc[:,26] = np.clip(chosen[:,0]/(2*k),0,1.5)
        for sub,f,mask in zip(subsets,disc,masks):
            act = ["Discard",list(sub)]
            outcome(f,obs,act,j_keys,eval_game)
            append(act,act[0],PAD_ID,f,mask,disc_jplans)

    # 3. Direct legal UseConsumable / DirectedDeath & SellCard in combat (suppressed on last-chance certified lethal)
    if not only_lethal:
        seen_other = set()
        cons_list = obs.get("consumables") or []
        for act in raw_legal:
            if not act:
                continue
            k = act[0]
            if k == "UseConsumable":
                c_idx = int(act[1]) if len(act) > 1 and isinstance(act[1], int) else -1
                card = cons_list[c_idx] if 0 <= c_idx < len(cons_list) else None
                ck = str(card.get("key") or "") if isinstance(card, dict) and not card.get("face_down") else ""
                prio = COMBAT_CONSUMABLE_PRIORITY.get(ck, 0.35)
                if ck in PLANET_TO_HAND:
                    prio = 0.65
                expanded = (
                    _safe_tarot_targets(obs, act, ck, budget, max_combos=12 if ck == "c_death" else 10, expert=None)
                    if (len(act) >= 3 and isinstance(act[2], list) and act[2])
                    else [list(act)]
                )
                for cand_act in expanded:
                    ckey = tuple(tuple(v) if isinstance(v, list) else v for v in cand_act)
                    if ckey in seen_other:
                        continue
                    seen_other.add(ckey)
                    f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
                    f[27] = 1.0
                    f[28] = prio
                    f[29] = 1.0 if ck in ("c_justice", "c_chariot", "c_death", "c_aura", "c_cryptid") else 0.0
                    f[30] = 1.0 if ck in PLANET_TO_HAND else 0.0
                    if cand_act[0] == "DirectedDeath":
                        _death_features(f, obs, cand_act, 9)
                        tidxs = cand_act[2:4]
                    else:
                        tidxs = cand_act[2] if (len(cand_act) >= 3 and isinstance(cand_act[2], list)) else []
                    describe(f, obs, cand_act, j_keys)
                    append(cand_act,k,obj_id(ck),f,_card_mask_row(tidxs,n),[id_jplan])
            elif k == "SellCard":
                ckey = tuple(act)
                if ckey in seen_other:
                    continue
                seen_other.add(ckey)
                card, _ = bc_pilot.resolve_card(obs, act)
                fd = bool(card and card.get("face_down"))
                ck = "" if (not card or fd) else str(card.get("key") or "")
                f = np.zeros(CAND_NUM_DIM, dtype=np.float32)
                describe(f, obs, act, j_keys)
                append(list(act),k,obj_id(ck,face_down=fd),f,_card_mask_row((),n),[id_jplan])

    if len(actions)==1 and len(p_plans_list[0])==1:
        a = actions[0]
        if a[0]=="PlayHand":
            sub = tuple(a[1])
            return (a,table.commit(sub,choices[sub][0])), None
        return (a,PlanResult.from_joker(p_plans_list[0][0])), None

    s_type, s_obj, s_slot, s_num, hand_tok_idx = encode_state_tokens_v23(
        obs, pre_boss_jokers, phase_code=1, max_ante_cleared=max_ante_cleared, max_est_score=max_est
    )
    return None, {
        "phase": "combat",
        "actions": actions,
        "p_plans": p_plans_list,
        "table": table, "choices": choices,
        "has_certified_lethal": has_certified_lethal,
        "s_type": s_type,
        "s_obj": s_obj,
        "s_slot": s_slot,
        "s_num": s_num,
        "hand_tok_idx": hand_tok_idx,
        "max_ante_cleared": int(max_ante_cleared),
        "c_kind": np.asarray(c_kinds, dtype=np.int64),
        "c_obj": np.asarray(c_objs, dtype=np.int64),
        "c_num": np.stack(c_nums, axis=0).astype(np.float32),
        "c_card_mask": np.stack(c_masks, axis=0).astype(np.float32),
    }
