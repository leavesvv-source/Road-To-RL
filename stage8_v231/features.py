"""V231 public state, packed candidates and lazy joint plans. No expert inputs."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import numpy as np
import bc_pilot
from stage2.control import FREE_ACTION_KINDS
from stage2.tactics import HAND_TYPES, RANK_TO_IDX, SUIT_TO_IDX, can_discard_from_obs
from stage5.actions import TAROT_TARGET_SPECS, _card_value_score, _joker_order_score
from stage8.features import (ECON_JOKERS, SCALING_JOKERS, XMULT_JOKERS, PLANET_TO_HAND,
                             _hand_budget, _interest_info, _death_features)
from stage8.mechanics import CENTERS, active, describe, hand_id, rank, suit
from stage8.vocab import ACTION_KIND_TO_ID as ACTION, TOKEN_TYPES, obj_id
from stage8_v23.features import encode_state_tokens_v23
from stage8_v23.arrange import build_joker_plans, _DISCARD_COPY_TARGETS, _SELECT_BLIND_COPY_TARGETS
from .native import CombatBatch, CAND_NUM_DIM, bits, unpack
from .combat import pure_scoring, scoring_orders
from .plan import HandOrder, MAX_FREE, PlanResult, PreviewBudget, all_targets, forced_indices, public_obs, TARGETED

STATE_NUM_DIM = 48
P_DIM = 32
TYPES = TOKEN_TYPES + ("SHOP_OFFER","SHOP_BOOSTER","SHOP_VOUCHER","PACK_CARD","DECK_SUIT","DECK_SPECIAL")
TOK = {name:i for i,name in enumerate(TYPES)}
HAND_OBJ = np.array(list(map(obj_id,HAND_TYPES)),np.int16)
PHASE = {"shop":0,"pack_opening":0,"selecting_hand":1,"blind_select":2,"round_eval":3}
AREAS = (("SHOP_OFFER","jokers","BuyCard"),("SHOP_BOOSTER","boosters","OpenBooster"),
         ("SHOP_VOUCHER","vouchers","RedeemVoucher"),("PACK_CARD","cards","PickPackCard"))
SPECIAL = ("m_bonus","m_mult","m_wild","m_glass","m_steel","m_stone","m_gold","m_lucky",
           "Red","Blue","Purple","Gold","foil","holo","polychrome","negative")
FEATURE_KEYS = ("s_type","s_slot","s_obj","s_num","hand_tok_idx","max_ante_cleared","phase",
                "c_num","c_kind","c_sel","c_obj","c_aux","c_proj","c_entity_tok","c_grp","g_n")


@lru_cache(None)
def static_family(key):
    entry = CENTERS.get(key,{})
    cfg = entry.get("config") or {}
    ex = cfg.get("extra")
    params = {**cfg,**(ex if isinstance(ex,dict) else {})}
    tags = (" ".join(params)+" "+entry.get("effect","")).lower()
    return (entry.get("rarity",0)/4, bool(entry.get("blueprint_compat")),
            "chip" in tags or "bonus" in tags, "mult" in tags,
            "xmult" in tags or "x_mult" in tags or key in XMULT_JOKERS,
            "dollar" in tags or key in ECON_JOKERS, key in SCALING_JOKERS,
            "hand" in tags,"discard" in tags,"repetition" in tags,"odds" in tags,
            hand_id(params.get("type")),suit(params),rank(params),
            entry.get("set")=="Joker",entry.get("set")=="Tarot",entry.get("set")=="Planet",
            entry.get("set")=="Spectral")


def encode_state_tokens_v231(obs,raw_legal=(),*,pre_boss_jokers=(),max_ante_cleared=0,max_est_score=0.):
    obs=public_obs(obs)
    st,so,ss,sn,hand_idx=encode_state_tokens_v23(obs,pre_boss_jokers,phase_code=PHASE[obs["phase"]],
        max_ante_cleared=max_ante_cleared,max_est_score=max_est_score)
    types,objects,slots,nums=[],[],[],[]
    def add(name,key,i,f):
        types.append(TOK[name]); objects.append(key); slots.append(min(i,31)); nums.append(f)
    g=obs["game"]
    if not g.get("last_tarot_planet"):
        add("LAST_TAROT",0,0,np.zeros(48))
    legal={(m[0],m[1]) for m in raw_legal if len(m)>1 and isinstance(m[1],int)}
    for token,area,buy in AREAS:
        pack=token=="PACK_CARD"
        for i,c in enumerate((obs.get("pack" if pack else "shop") or {}).get(area) or []):
            f=np.zeros(48,np.float32)
            if c.get("face_down"):
                add(token,obj_id(None,face_down=True),i+1,f)
                continue
            key=c.get("key","")
            cost=0 if pack else c.get("cost",0)
            shortage=max(0,cost-g["dollars"]+g.get("bankrupt_at",0))
            ed=c.get("edition")
            stkr=c.get("stickers") or {}
            full=False
            if key.startswith("j_"):
                full=len(obs["jokers"])>=g["joker_slots"]
            elif key.startswith("c_") and key!="c_base" and not pack:
                full=len(obs["consumables"])>=g["consumable_slots"]
            f[:16]=(cost/15,c.get("sell_cost",0)/15,ed=="foil",ed=="holo",ed=="polychrome",
                ed=="negative",bool(stkr.get("eternal")),bool(stkr.get("perishable")),
                bool(stkr.get("rental")),shortage==0,(buy,i) in legal,
                not pack and buy=="BuyCard" and ("BuyAndUse",i) in legal,
                full and ed!="negative" and (buy,i) not in legal,shortage/15,rank(c),suit(c))
            f[16:34]=static_family(key)
            f[34:39]=[c.get("seal")==x for x in SPECIAL[8:12]]+[c.get("key")=="m_wild"]
            add(token,obj_id(key),i+1,f)
    counts=np.zeros((4,48),np.float32)
    special=np.zeros(48,np.float32)
    for c in obs.get("deck") or ():
        if c.get("face_down"):
            continue
        u,r=SUIT_TO_IDX.get(c.get("suit")),RANK_TO_IDX.get(c.get("rank"))
        if u is not None and r is not None:
            counts[u,r]+=1
            if c.get("remaining"):
                counts[u,13+r]+=1
        for value in (c.get("key"),c.get("seal"),c.get("edition")):
            if value in SPECIAL:
                t=SPECIAL.index(value)
                special[t]+=1
                if c.get("remaining"):
                    special[t+16]+=1
    for u,f in enumerate(counts):
        f[26:28]=f[:13].sum(),f[13:26].sum()
        add("DECK_SUIT",0,u+1,f/10)
    add("DECK_SPECIAL",0,0,special/10)
    return dict(s_type=np.concatenate((st,types)).astype(np.uint8),
        s_obj=np.concatenate((so,objects)).astype(np.int16),s_slot=np.concatenate((ss,slots)).astype(np.uint8),
        s_num=np.concatenate((sn,nums)).astype(np.float32),hand_tok_idx=hand_idx.astype(np.int16),
        max_ante_cleared=max_ante_cleared,phase="combat" if obs["phase"]=="selecting_hand" else obs["phase"])


def mechanism(obs,perm,kind):
    """Only causal target edges matter. Incidental transpositions are equivalent."""
    js=obs["jokers"]
    if any(j.get("face_down") for j in js):
        return ()
    triggers={"Discard":_DISCARD_COPY_TARGETS,"SelectBlind":_SELECT_BLIND_COPY_TARGETS,
              "NextRound":{"j_perkeo"},"OpenBooster":{"j_hallucination"}}
    allowed=triggers.get(kind)
    edges=[]
    for i,src in enumerate(perm):
        key=js[src].get("key")
        right=perm[i+1] if i+1<len(perm) else -1
        if key=="j_ceremonial" and kind=="SelectBlind":
            edges.append((src,right if right>=0 and not (js[right].get("stickers") or {}).get("eternal") else -1))
        if key in ("j_blueprint","j_brainstorm"):
            dst=right if key=="j_blueprint" else perm[0]
            if dst==src or dst<0 or not CENTERS.get(js[dst].get("key"),{}).get("blueprint_compat"):
                dst=-1
            if allowed is not None and not any(c.get("key") in allowed for c in js):
                continue
            if dst>=0 and allowed is not None and js[dst].get("key") not in allowed|{"j_blueprint","j_brainstorm"}:
                dst=-1
            edges.append((src,dst))
    return tuple(sorted(edges))


def _plans(obs,raw,kind,budget):
    plans=build_joker_plans(obs,raw,[kind],budget)
    if len(plans)<2 or any(j.get("face_down") for j in obs["jokers"]):
        return plans
    by_key={}
    for p in plans:
        sig=mechanism(obs,p.perm,kind)
        if sig not in by_key or len(p.swaps)<len(by_key[sig].swaps):
            by_key[sig]=p
    return list(by_key.values())


def _window(obs):
    """Real indices of a deterministic public 16-card window. None for normal hands."""
    hand=obs.get("hand") or []
    if len(hand)<=16:
        return None
    forced=set(forced_indices(hand))
    order=sorted(range(len(hand)),key=lambda i:(i not in forced,-_card_value_score(hand[i],obs),i))
    return sorted(order[:16])


def _real(mask,keep):
    ids=unpack(int(mask))
    return tuple(keep[i] for i in ids) if keep else ids


def _to_window(a,pos):
    """Real to window hand indices. None if any target lies outside the window."""
    death=a[0]=="DirectedDeath"
    if not death and not (a[0] in TARGETED and len(a)>2 and a[2]):
        return list(a)
    ids=[pos.get(i) for i in (a[2:4] if death else a[2])]
    if None in ids:
        return None
    return [*a[:2],*ids,*a[4:]] if death else [*a[:2],ids,*a[3:]]


class Battle:
    """The full score matrix stays local. Materialize Python plans only for probes/selection."""
    def __init__(self,obs,raw,budget,mode,keep=None,full=None):
        self.keep=keep
        self.obs=obs
        self.disc=can_discard_from_obs(obs,raw)
        self.meter=m=PreviewBudget(full or obs,self.disc,preview=not keep)
        self.pure=pure_scoring(obs["jokers"])
        if self.pure:
            base_plans=build_joker_plans(obs,raw,["PlayHand"],0)
            self.plans=[jp for jp in scoring_orders(obs,raw,base_plans) if len(jp.swaps)<=budget]
            if active(obs)&{"j_blueprint","j_brainstorm"}:
                seen={p.perm for p in self.plans}
                self.plans.extend(p for p in _plans(obs,raw,"PlayHand",budget) if p.perm not in seen)
            self.plans.sort(key=lambda p:len(p.swaps))
        else:
            self.plans=_plans(obs,raw,"PlayHand",budget)
        self.batch=b=CombatBatch(obs,self.disc,[p.perm for p in self.plans],mode)
        self.checked={}
        self.proofs={}
        self.order=None
        if m.base and not self.keep:
            self.order=HandOrder(m.base,obs["hand"],active(obs),_hand_budget(raw,len(obs["hand"]),budget))
            leader=max(range(len(self.plans)),key=lambda i:self.plans[i].score_ratio)
            seen=set()
            held_sig=int(b.attrs[0]|b.attrs[3]|b.attrs[4]|b.attrs[7])
            order=b.legal[np.argsort(-b.selected[b.legal,0],kind="stable")]
            limit=m.limit-1
            for row in order:
                if m.used>=limit:
                    break
                mask=int(b.masks[row])
                sig=(*b.cls[row],held_sig&~mask,mask.bit_count())
                if sig in seen:
                    continue
                seen.add(sig)
                ids=[0,int(b.best[row]),leader]
                if len(self.plans)>1:
                    ids.extend(i for i,p in enumerate(self.plans) if p.tag.startswith("copy_"))
                for i in dict.fromkeys(ids):
                    if m.used>=limit:
                        break
                    self.check(row,i,min(limit,m.used+3))
                    if self.pure and i==0 and row in self.proofs:
                        break
                self.update(row)
        self.rows=b.emit()

    def plan(self,r,i):
        if (r,i) in self.checked:
            return self.checked[r,i]
        e,c=self.batch.scores[r,i]
        return PlanResult.from_joker(self.plans[i],subset=_real(self.batch.masks[r],self.keep),
                                     estimated_score=float(e),heuristic_conservative=float(c))

    def check(self,r,i,limit):
        if (r,i) in self.checked or not self.order or self.meter.used>=limit:
            return
        est,safe=self.order.optimize(self.plan(r,i),self.meter,limit)
        # Unknown stays on the native estimate. Never write None/NaN into
        # the score matrix or mark an unprovable play as checked.
        if safe.engine_lower_bound is None:
            return
        self.checked[r,i]=safe if safe.certified_lethal else est
        if safe.certified_lethal:
            self.proofs.setdefault(r,[]).append(i)

    def update(self,r):
        b=self.batch
        ids=self.proofs.get(r) or [i for i in range(len(self.plans)) if (r,i) in self.checked]
        if not ids:
            return
        i=0 if self.pure and 0 in self.proofs.get(r,()) else max(ids,key=lambda j:(
            self.checked[r,j].estimated_score,-self.checked[r,j].total_swap_cost))
        p=self.checked[r,i]
        b.best[r]=i
        b.selected[r]=p.estimated_score,p.engine_lower_bound
        b.cert[r]=p.certified_lethal
        b.swaps[r]=p.total_swap_cost

    def ids(self,row):
        if self.pure:
            return [int(self.batch.best[row])]
        return self.proofs.get(row) or range(len(self.plans))


def farm_reason(obs,rows,raw):
    """Only extend the decision if a currently attainable event warrants it."""
    cr=obs["current_round"]
    if cr["hands_left"]==1 and not can_discard_from_obs(obs,raw):
        return False
    if any(a[0] in ("UseConsumable","SellCard") for a in raw):
        return True
    # Actual current hand triggers, excluding Bus/Obelisk resets and Green discard penalties.
    if cr["hands_left"]>1 and rows[:,[36,37,38,40,42,43,44,45,46,47,48,49,62,79]].any():
        return True
    if rows[:,[50,51,52,53,54,55,56,77,78]].any():
        return True
    keys=active(obs)
    if cr["hands_left"]>1 and keys & {"j_hiker","j_business","j_midas_mask","j_rough_gem",
                                     "j_8_ball","j_seance","j_vagabond","j_ticket"}:
        for c in obs["hand"]:
            if c.get("debuff") or c.get("face_down"):
                continue
            if ("j_hiker" in keys or ("j_vagabond" in keys and obs["game"]["dollars"]<=4)
                or (c.get("rank") in ("King","Queen","Jack") and keys&{"j_business","j_midas_mask"})
                or (c.get("suit")=="Diamonds" and "j_rough_gem" in keys)
                or (c.get("rank")=="8" and "j_8_ball" in keys)
                or (c.get("key")=="m_gold" and "j_ticket" in keys)):
                return True
        return "j_seance" in keys and bool((rows[:,32]==hand_id("Straight Flush")).any())
    return False


class Choices:
    """List-like action interface over uint16 selections, without hundreds of lists."""
    def __init__(self,kind,sel,other,keep=None):
        self.keep=keep
        self.kind=kind
        self.sel=sel
        self.other=other
        self.start=len(kind)-len(other)

    def __len__(self):
        return len(self.kind)

    def __getitem__(self,i):
        if i<0:
            i+=len(self)
        if i>=self.start:
            return self.other[i-self.start]
        return ["PlayHand" if self.kind[i]==ACTION["PlayHand"] else "Discard",list(_real(self.sel[i],self.keep))]

    def index(self,a):
        if a[0] in ("PlayHand","Discard"):
            match=np.flatnonzero((self.kind==ACTION[a[0]]) & (self.sel==bits([self.keep.index(i) for i in a[1]] if self.keep else a[1])))
            if not len(match):
                raise ValueError(a)
            return int(match[0])
        return self.start+self.other.index(a)


def _targets(obs,raw,budget,pos=None):
    other=[]
    groups=[]
    seen=set()
    hand=obs.get("hand") or []
    budget=_hand_budget(raw,len(hand),budget)
    for a in raw:
        if a[0] in FREE_ACTION_KINDS or a[0] in ("PlayHand","Discard"):
            continue
        key=bc_pilot.canon_action(a)
        if key in seen:
            continue
        seen.add(key)
        if a[0] in TARGETED and len(a)>2 and a[2]:
            card,_=bc_pilot.resolve_card(obs,a)
            targets=all_targets(obs,a,bc_pilot.card_key(card),budget)
        else:
            targets=[list(a)]
        if pos:
            targets=[t for t in targets if _to_window(t,pos)]
        if targets:
            other.extend(targets)
            groups.append(len(targets))
    return other,groups


def _item_rows(obs,actions,pack,start):
    """Shared item semantics plus target-specific deltas. Slots index public entities."""
    hand=obs.get("hand") or []
    keys=active(obs)
    g=obs["game"]
    board=obs.get("blinds") or {}
    current=board.get(g.get("blind_on_deck")) or {}
    lookup={}
    for name in ("JOKER","CONSUMABLE","SHOP_OFFER","SHOP_BOOSTER","SHOP_VOUCHER","PACK_CARD"):
        for j,t in enumerate(np.flatnonzero(pack["s_type"]==TOK[name])):
            lookup[name,j]=t
    loc={"BuyCard":"SHOP_OFFER","BuyAndUse":"SHOP_OFFER","UseConsumable":"CONSUMABLE",
         "PickPackCard":"PACK_CARD","RedeemVoucher":"SHOP_VOUCHER","OpenBooster":"SHOP_BOOSTER"}
    deck=obs.get("deck") or []
    suits=Counter(c.get("suit") for c in deck if c.get("key")!="m_stone")
    main=max(SUIT_TO_IDX,key=lambda s:suits[s])
    dollars=g["dollars"]
    rent=g.get("rental_rate",3)
    burden=rent*sum(bool((j.get("stickers") or {}).get("rental")) for j in obs["jokers"])
    interest=lambda x:_interest_info(x,g.get("interest_cap",25),g.get("interest_amount",1))[0]
    jscore=lambda js: max(1,_joker_order_score(js,tuple(range(len(js)))))
    js=obs["jokers"]
    base=jscore(js)
    for idx,a in enumerate(actions,start):
        x=[a[4],a[1],a[2:4]] if a[0]=="DirectedDeath" else a
        k=x[0]
        card,price=bc_pilot.resolve_card(obs,x)
        card=card or {}
        key=card.get("key","")
        f=pack["c_num"][idx]
        pack["c_kind"][idx]=ACTION[k]
        pack["c_obj"][idx]=obj_id(key,face_down=bool(card.get("face_down")))
        if k=="SellCard":
            tok=("JOKER" if a[1]=="jokers" else "CONSUMABLE",a[2])
        elif k in loc:
            tok=(loc[k],a[1])
        else:
            tok=None
        pack["c_entity_tok"][idx]=lookup.get(tok,-1)
        if key=="c_fool":
            pack["c_aux"][idx]=obj_id(g.get("last_tarot_planet"))
        describe(f,obs,a,keys)
        if k in ("SelectBlind","SkipBlind","RerollBoss"):
            pack["c_obj"][idx]=obj_id(current.get("key") if k=="SelectBlind" else
                current.get("tag") if k=="SkipBlind" else (board.get("Boss") or {}).get("key"))
            f[:6]=(k=="SelectBlind",k=="SkipBlind",hand_id(current.get("orbital_hand")),
                   k=="RerollBoss","v_retcon" in obs.get("vouchers",()),g.get("boss_rerolled",False))
        elif pack["phase"]=="combat":
            f[27:31]=(k=="UseConsumable",key in PLANET_TO_HAND,key in TAROT_TARGET_SPECS,k=="SellCard")
        else:
            stickers=card.get("stickers") or {}
            sell=card.get("sell_cost",0)
            delta= sell if k=="SellCard" else -price if k in ("BuyCard","BuyAndUse","RedeemVoucher","OpenBooster","Reroll") else 0
            dr=rent*((k in ("BuyCard","PickPackCard"))-(k=="SellCard")) if stickers.get("rental") else 0
            net=dollars+delta-burden-dr
            f[1:8]=(price/15,sell/15,(dollars+delta)/50,net/50,
                    (interest(net)-interest(dollars-burden))/5,dr/6,net<g.get("bankrupt_at",0))
            f[9:12]=tuple(bool(stickers.get(t)) for t in ("eternal","perishable","rental"))
            if key.startswith("j_") and k in ("BuyCard","PickPackCard","SellCard"):
                changed=js[:a[2]]+js[a[2]+1:] if k=="SellCard" else js+[card]
                f[12]=math.log(jscore(changed)/base)/2
            f[14:17]=(key in XMULT_JOKERS,key in SCALING_JOKERS,key in ECON_JOKERS)
            f[17:21]=[card.get("edition")==e for e in SPECIAL[12:]]
            f[21]=hand_id(PLANET_TO_HAND.get(key))
            f[23:28]=((g["joker_slots"]-len(js))/5,k=="NextRound",k=="Reroll",k=="OpenBooster",k=="RedeemVoucher")
        if k not in TARGETED or len(x)<3 or not x[2]:
            continue
        ids=x[2]
        pack["c_sel"][idx]=bits(ids)
        cards=[hand[i] for i in ids]
        vals=[_card_value_score(c,obs) for c in cards]
        f[22]=(vals[1]-vals[0] if key=="c_death" else
               1-np.mean(vals) if key=="c_hanged_man" else np.mean(vals))/2
        if key=="c_death":
            _death_features(f,obs,a,9 if pack["phase"]=="combat" else 56)
        effect=TAROT_TARGET_SPECS.get(key,(0,0,""))[2]
        target=effect.split(":")[1] if effect.startswith("suit:") else main
        seen=[c for c in cards if not c.get("face_down")]
        before=suits[target]
        same=sum(c.get("suit")==target and c.get("key")!="m_stone" for c in seen)
        after=before
        count=max(1,len(deck))
        if effect.startswith("suit:") or key=="c_lovers":
            after+=len(seen)-same
        elif key=="c_hanged_man":
            after-=same
        elif key=="c_death" and len(seen)==2:
            after+=int(cards[1].get("suit")==target)-int(cards[0].get("suit")==target)
        fraction=after/max(1,count-(len(cards) if key=="c_hanged_man" else 0))
        f[72:80]=(same/3,before/count,fraction,fraction-before/count,target==main,
                  key=="c_lovers",len(seen)/len(cards),len(cards)/3)


def plan_options(pack,index):
    """Resolve just the chosen bank range. Returned rows are the PPO replay payload."""
    battle=pack["_battle"]
    bank=pack["plan_bank"][int(pack["c_plan"][index])]
    a=pack["actions"][index]
    if a[0]=="PlayHand":
        r=int(pack["_rows"][index])
        ids=battle.ids(r)
        jp=[bank[i] for i in ids]
        plans=[battle.plan(r,i) for i in ids]
    else:
        jp=bank
        plans=[PlanResult.from_joker(p).bind(a) for p in bank]
    feats=np.zeros((len(plans),P_DIM),np.float32)
    for i,(p,j) in enumerate(zip(plans,jp)):
        feats[i,:24]=j.feat
        needed=battle.meter.needed if battle else 1
        feats[i,24:]=(math.log1p(p.estimated_score)/15,min(2,p.estimated_score/needed),
                      min(2,(p.engine_lower_bound or 0)/needed),p.engine_lower_bound is not None,
                      p.certified_lethal,p.total_swap_cost/10, j.tag.startswith("copy_"),
                      j.tag.startswith("dagger_"))
        assert p.total_swap_cost<=pack["_budget"]
    return plans,feats


def resolve_action(pack,a_idx,p_idx=0):
    plans,_=plan_options(pack,a_idx)
    return pack["actions"][a_idx],plans[p_idx]


def _build(obs,raw,*,pre_boss_jokers=(),max_ante_cleared=0,free_in_row=0,
           audit=False,mode=None,game=None):
    full=obs=public_obs(obs)
    keep,pos=_window(obs),None
    if keep:
        pos={i:j for j,i in enumerate(keep)}
        obs={**obs,"hand":[obs["hand"][i] for i in keep]}
    code=PHASE[obs["phase"]]
    budget=MAX_FREE-free_in_row
    assert 0<=budget<=MAX_FREE
    before=game.state_hash() if game is not None else None
    battle=Battle(obs,raw,budget,mode,keep,full) if code==1 else None
    if game is not None:
        assert before==game.state_hash()
    only=False
    nplay=ndisc=0
    max_est=0
    if battle:
        b=battle.batch
        legal=b.legal
        max_est=float(b.selected[legal,0].max())
        only=bool(b.cert[legal].any()) and not farm_reason(obs,battle.rows,raw)
        ix=np.flatnonzero(b.cert[legal]) if only else np.arange(len(legal))
        rows=legal[ix]
        nplay=len(rows)
        ndisc=len(legal) if b.can_disc and not only else 0
    start=nplay+ndisc
    other,sizes=([],[]) if only else _targets(full,raw,budget,pos)
    total=start+len(other)
    if not total:
        raise RuntimeError(f"empty decision at {obs['phase']}")
    if not audit and total==1:
        if nplay and len(battle.ids(rows[0]))==1:
            r=rows[0]
            return (["PlayHand",list(_real(b.masks[r],keep))],battle.plan(r,battle.ids(r)[0])),None
        if other:
            plans=_plans(obs,raw,other[0][0],budget)
            if len(plans)==1:
                return (other[0],PlanResult.from_joker(plans[0]).bind(other[0])),None
    pack=encode_state_tokens_v231(obs,raw,pre_boss_jokers=pre_boss_jokers,
        max_ante_cleared=max_ante_cleared,max_est_score=max_est)
    gn=np.ones(start+len(sizes),np.int32)
    gn[start:]=sizes
    kind=np.zeros(total,np.uint8)
    sel=np.zeros(total,np.uint16)
    bank=[]
    nums=np.zeros((total,80),np.float32)
    cplan=np.zeros(total,np.uint8)
    pack.update(c_num=nums,c_kind=kind,c_obj=np.zeros(total,np.int16),c_aux=np.zeros(total,np.int16),
        c_entity_tok=np.full(total,-1,np.int16),c_sel=sel,c_plan=cplan,plan_bank=bank,
        c_proj=np.full(total,2 if code==1 else 3 if code==0 else 4,np.uint8),
        c_grp=np.repeat(np.arange(len(gn),dtype=np.int32),gn),g_n=gn,
        _budget=budget,_battle=battle,_rows=rows if battle else None,safety_masked=only)
    if battle:
        bank.append(battle.plans)
        kind[:nplay]=ACTION["PlayHand"]
        pack["c_proj"][:nplay]=0
        nums[:nplay]=battle.rows[ix]
        sel[:nplay]=b.masks[rows]
        pack["c_obj"][:nplay]=HAND_OBJ[b.cls[rows,0]]
        if ndisc:
            bank.append(_plans(obs,raw,"Discard",budget))
            kind[nplay:start]=ACTION["Discard"]
            cplan[nplay:start]=1
            pack["c_proj"][nplay:start]=1
            nums[nplay:start]=battle.rows[len(legal):]
            sel[nplay:start]=b.masks[legal]
            pack["c_obj"][nplay:start]=HAND_OBJ[b.cls[legal,0]]
        pack["c_obj"][:start][nums[:start,61].astype(bool)]=0
    if other:
        _item_rows(obs,[_to_window(a,pos) for a in other] if keep else other,pack,start)
        groups={}
        for idx,a in enumerate(other,start):
            which=a[0] if a[0] in ("SelectBlind","OpenBooster","NextRound") else "keep"
            if which not in groups:
                groups[which]=len(bank)
                bank.append(_plans(obs,raw,which,budget))
            cplan[idx]=groups[which]
    if only and audit:
        opts,_=_targets(obs,raw,budget)
        pack["structural"]=(b.masks[legal],battle.disc,opts)
    pack["actions"]=Choices(kind,sel,other,keep)
    return None,pack


def build_combat_decision_v231(obs,raw_legal,**kwargs):
    return _build(obs,raw_legal,**kwargs)


def build_shop_decision_v231(obs,raw_legal,**kwargs):
    return _build(obs,raw_legal,**kwargs)


def build_blind_select_decision_v231(obs,raw_legal,**kwargs):
    return _build(obs,raw_legal,**kwargs)


build_decision_v231=_build
