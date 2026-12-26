"""Public build strength and per-action lift. Reads player_view fields only."""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import numpy as np
import bc_pilot
from stage2.tactics import HAND_TYPES, RANK_TO_IDX, _f
from stage3.fast_tactics import OP_CONST, _EvalContext, _pack_context
from stage8.features import PLANET_TO_HAND
from stage8.mechanics import CENTERS

POOLS,MAX_SEEN,CHUNK,MAX_JOKERS,START_DECK=12,16,16,32,52
DIM,LIFT_DIM=8,4
AMOUNT=(100,300,1000,3200,9000,25000,60000,110000,200000)  # Gold Stake scaling, by ante.
MULT={"bl_small":1,"bl_big":1.5,"bl_needle":1,"bl_wall":4,"bl_final_vessel":6}
RULES={"bl_goad":1,"bl_head":2,"bl_window":4,"bl_club":8,"bl_plant":16,"bl_flint":32,"bl_arm":64,
       "bl_psychic":128}
MODES={"bl_eye":1,"bl_mouth":2}
LEAVE_ONE=("bl_final_heart","bl_final_leaf")
SUIT_BIT={"Spades":1,"Hearts":2,"Diamonds":4,"Clubs":8}
# JokerFlagBits order, then the effects that only score_lift.cpp knows. Ids start at 1.
FLAGS=("j_four_fingers","j_shortcut","j_smeared","j_splash","j_hanging_chad","j_photograph","j_baron",
       "j_mime","j_sock_and_buskin","j_hack","j_scary_face","j_smiley","j_even_steven","j_odd_todd",
       "j_scholar","j_walkie_talkie","j_fibonacci","j_triboulet","j_pareidolia","j_arrowhead",
       "j_onyx_agate","j_lusty_joker","j_greedy_joker","j_wrathful_joker","j_gluttenous_joker",
       "j_shoot_the_moon")
OWN=("j_card_sharp","j_raised_fist","j_ancient","j_idol","j_bloodstone","j_dusk","j_selzer","j_acrobat",
     "j_flower_pot","j_seeing_double","j_loyalty_card","j_mystic_summit","j_wee","j_baseball","j_vampire","j_banner","j_blue_joker")
FX={k:i+1 for i,k in enumerate(FLAGS+OWN)}
COPIERS=("j_blueprint","j_brainstorm")
COPYABLE,COPIER,DEAD,UNCOMMON,BRAIN=256,512,1024,2048,4096
SQUARE,RUNNER,TROUSERS,BUS,OBELISK,VAMPIRE=range(100,106)
ENHANCED={k:i+1 for i,k in enumerate(("m_bonus","m_mult","m_wild","m_glass","m_steel","m_stone","m_gold","m_lucky"))}
PASSIVE={"j_juggler":dict(size=1),"j_troubadour":dict(size=2,hands=-1),"j_stuntman":dict(size=-2),
         "j_merry_andy":dict(size=-1,discards=3),"j_drunkard":dict(discards=1),"j_turtle_bean":dict(size=5)}
VOUCHER={"v_grabber":dict(hands=1),"v_nacho_tong":dict(hands=1),"v_wasteful":dict(discards=1),
         "v_recyclomancy":dict(discards=1),"v_paint_brush":dict(size=1),"v_palette":dict(size=1),
         "v_hieroglyph":dict(ante=-1,hands=-1),"v_petroglyph":dict(ante=-1,discards=-1)}
NATIVE=("stage8_v24/score_lift.cpp","stage8_v231/fast_score_core.hpp")
NEUTRAL={"key":"bl_small","chips":1,"disabled":False}
# Common random numbers: the same positions for every candidate and every state.
_U=np.random.default_rng(24024).random((POOLS,256))


def hidden(j):
    return bool(j.get("debuff") or j.get("face_down"))


def uncommon(j):
    return CENTERS.get(j.get("key"),{}).get("rarity") in (2,"Uncommon")


def _walk(box,path=()):
    for k,v in box.items():
        yield path+(str(k),),v
        if isinstance(v,dict):
            yield from _walk(v,path+(str(k),))


def tarots_used(obs):
    """Tarots used this run, from whichever public counter the view carries."""
    cu=obs.get("consumable_usage")
    if isinstance(cu,dict):
        if "tarot" in cu:
            return _f(cu.get("tarot"))
        if not cu:
            return 0.0
    for path,v in _walk(obs):
        name=path[-1].lower()
        if isinstance(v,(int,float)) and re.search(r"tarots?_(used|usage|count|total)$",name):
            return v
        if isinstance(v,dict) and "usage" in name:
            if "tarot" in {str(k).lower() for k in v}:
                return _f({str(k).lower():x for k,x in v.items()}.get("tarot"))
            if all(str(k).startswith("c_") for k in v):
                return sum(_f(x.get("count") if isinstance(x,dict) else x) for k,x in v.items()
                           if CENTERS.get(k,{}).get("set")=="Tarot")
    raise KeyError(f"no public tarot counter, game keys: {sorted(obs.get('game') or {})}, top keys: {sorted(obs)}")


def skips(obs):
    for path,v in _walk(obs):
        if isinstance(v,(int,float)) and path[-1].lower() in ("skips","blinds_skipped","skip_count"):
            return v
    raise KeyError(f"no public skip counter, game keys: {sorted(obs.get('game') or {})}, top keys: {sorted(obs)}")


def _deck(obs):
    return obs.get("deck") or ()


def _count(obs,prefix):
    return sum(str(c.get("key") or "").startswith(prefix) for c in _deck(obs))


def _own(j,name,default=0.):
    return _f((j.get("ability") or {}).get(name),default)


def _grown(j):
    extra=(j.get("ability") or {}).get("extra")
    return max(0.,_f(extra.get("chips"))) if isinstance(extra,dict) else 0.


def _sell(j):
    return _f(j["sell_cost"]) if j.get("sell_cost") is not None else max(1.,_f(j.get("cost"))//2)


def _pile(obs):
    if obs["phase"]=="selecting_hand":
        return _f(obs.get("deck_size"))
    return max(0,len(_deck(obs))-_f((obs.get("game") or {}).get("hand_size"),8.))


def _chips(v):
    return OP_CONST,float(v),0.,1.


def _mult(v):
    return OP_CONST,0.,float(v),1.


def _times(v):
    return OP_CONST,0.,0.,float(v)


# Jokers whose value depends on the run or on this play. _pack_context reads a stale field or nothing.
# Arguments: the joker, its line, the observation.
DERIVED={
    "j_stone":lambda j,l,o:_chips(25*_count(o,"m_stone")),
    "j_steel_joker":lambda j,l,o:_times(1+.2*_count(o,"m_steel")),
    "j_erosion":lambda j,l,o:_mult(4*max(0,START_DECK-len(_deck(o)))),
    "j_drivers_license":lambda j,l,o:_times(3 if _count(o,"m_")>=16 else 1),
    "j_fortune_teller":lambda j,l,o:_mult(tarots_used(o)),
    "j_throwback":lambda j,l,o:_times(1+.25*skips(o)),
    "j_swashbuckler":lambda j,l,o:_mult(sum(_sell(x) for x in l if x is not j)),
    "j_baseball":lambda j,l,o:_times(1.5**sum(hidden(x) and uncommon(x) for x in l)),
    "j_blue_joker":lambda j,l,o:_chips(2*_pile(o)),
    "j_banner":lambda j,l,o:_chips(0),  # The library adds 30 per discard left at each hand.
    "j_misprint":lambda j,l,o:_mult(11.5),
    "j_caino":lambda j,l,o:_times(max(1.,_own(j,"caino_xmult",1.),_own(j,"x_mult",1.))),
    "j_wee":lambda j,l,o:_chips(_grown(j)),
    "j_green_joker":lambda j,l,o:_mult(_own(j,"mult")+1),
    "j_square":lambda j,l,o:(SQUARE,_grown(j),0.,1.),
    "j_runner":lambda j,l,o:(RUNNER,_grown(j),0.,1.),
    "j_trousers":lambda j,l,o:(TROUSERS,0.,_own(j,"mult"),1.),
    "j_ride_the_bus":lambda j,l,o:(BUS,0.,_own(j,"mult"),1.),
    "j_vampire":lambda j,l,o:(VAMPIRE,0.,0.,max(1.,_own(j,"x_mult",1.))),
    "j_obelisk":lambda j,l,o:(OBELISK,0.,0.,max(1.,_own(j,"x_mult",1.))),
}
_unknown={*FX,*COPIERS,*PASSIVE,*VOUCHER,*DERIVED,"j_chicot","j_burglar","j_oops","v_observatory"}-CENTERS.keys()
assert not _unknown-{"j_caino"},f"keys missing from CENTERS: {_unknown}"
assert uncommon({"key":"j_blackboard"}) and not uncommon({"key":"j_joker"}),"CENTERS rarity is not readable"


@lru_cache(maxsize=1)
def library():
    here=Path(__file__).resolve()
    lib=ct.CDLL(str(here.with_name("libscore_lift.so")))
    p,i,d=ct.c_void_p,ct.c_int,ct.c_double
    lib.sl_stamp.restype=ct.c_char_p
    source=b"".join((here.parents[1]/x).read_bytes() for x in NATIVE)
    if lib.sl_stamp().decode()!=hashlib.sha256(source).hexdigest()[:16]:
        raise RuntimeError("libscore_lift.so is older than its source: run stage8_v24/build.sh")
    assert lib.sl_abi()==ct.sizeof(_EvalContext)
    lib.sl_eval.argtypes=[p,i,p,p,p,i,p,p,d,p,i,i,p,p,p]
    lib.sl_clear.argtypes=[p,p,i,p,p,p,p,d,d,p,i,i,p,i,p,p,i,p,p]
    return lib


def ante_of(obs):
    for box in (obs,obs.get("game") or {},obs.get("round_resets") or {}):
        if isinstance(box.get("ante"),int):
            return box["ante"]
    raise KeyError(f"no ante field, top-level keys: {sorted(obs)}")


def amount(ante):
    return AMOUNT[min(8,max(0,ante))]


def required(ante,key):
    return amount(ante)*MULT.get(key,2)


def with_ability(c):
    """Deck entries carry perma_bonus (Hiker) at the top level, where _pack_context never looks."""
    return c if "ability" in c else dict(c,ability={"perma_bonus":_f(c.get("perma_bonus"))})


def card_key(c):
    """Every card field that _pack_context reads, so tied cards are interchangeable."""
    get=c.get
    a=get("ability") or {}
    return (get("suit") or "",get("rank") or "",get("key") or "",(get("edition") or "").lower(),get("seal") or "",
            bool(get("debuff")),_f(a.get("perma_bonus")),_f(a.get("bonus")))


class Cards(list):
    """Cards in a fixed order, whatever order the view had, with their keys."""
    def __init__(self,cards):
        pairs=[(card_key(c),i,c) for i,c in enumerate(map(with_ability,cards))]
        pairs.sort(key=lambda x:x[:2])
        super().__init__(c for _,_,c in pairs[:255])
        self.keys=tuple(k for k,_,_ in pairs[:255])


def visible_deck(obs):
    return Cards(c for c in _deck(obs) if not c.get("face_down"))


def live(js):
    return {j.get("key") for j in js if not hidden(j)}


def joker_code(j):
    if hidden(j):
        return DEAD
    key=j.get("key")
    if key in COPIERS:
        return COPIER|(BRAIN if key=="j_brainstorm" else 0)
    return FX.get(key,0)|(COPYABLE if CENTERS.get(key,{}).get("blueprint_compat") else 0)|(
        UNCOMMON if uncommon(j) else 0)


def fill(view,ctx):
    if not _pack_context(view,ctx):
        raise ValueError("unsupported native score context")


def odds(obs,line):
    """Probability numerator with this line. Every Oops! All 6s doubles it."""
    count=lambda js:sum(j.get("key")=="j_oops" and not hidden(j) for j in js)
    return _f((obs.get("game") or {}).get("probabilities_normal"),1.)*2.**(count(line)-count(obs["jokers"]))


def finish(ctx,cards,chance):
    """What _pack_context leaves out: the enhancement kind, and Lucky's expected 20 mult at 1 in 5."""
    for i,c in enumerate(cards):
        kind=0 if hidden(c) else ENHANCED.get(c.get("key"),0)
        ctx.cards[i]._pad[0]=kind
        if kind==ENHANCED["m_lucky"]:
            ctx.cards[i].add_mult+=20*min(1.,chance/5)


def pack(view,obs,line,cards,ctx):
    """Packs cards and jokers, then repairs the jokers the shared packer misreads. Returns codes."""
    fill(dict(view,jokers=line,hand=cards),ctx)
    finish(ctx,cards,odds(obs,line))
    alive=[j for j in line if not hidden(j)]
    if ctx.n_jokers!=len(alive) or len(alive)>MAX_JOKERS:
        raise ValueError(f"joker context misaligned: {ctx.n_jokers} packed, {len(alive)} active")
    codes=np.full(MAX_JOKERS,DEAD,np.int32)
    for i,j in enumerate(alive):
        codes[i]=joker_code(j)
        rule=DERIVED.get(j.get("key"))
        if rule:
            o=ctx.jokers[i]
            o.op,o.dc,o.dm,o.dx=rule(j,line,obs)
    return codes


@lru_cache(maxsize=512)
def _packed(keys,smeared,chance):
    """Packed cards, rebuilt from their keys alone, so a cached result cannot depend on the state."""
    names=("suit","rank","key","edition","seal","debuff")
    cards=[dict(zip(names,k),ability=dict(perma_bonus=k[6],bonus=k[7])) for k in keys]
    out=(_EvalContext*((len(cards)+CHUNK-1)//CHUNK))()
    for c,ctx in enumerate(out):
        part=cards[c*CHUNK:(c+1)*CHUNK]
        fill(dict(hand=part,jokers=[{"key":"j_smeared"}] if smeared else []),ctx)
        finish(ctx,part,chance)
    return out


def pack_cards(line,cards,chance):
    """Read-only contexts that hold the cards. Only Smeared Joker and the odds change the packing."""
    keys=cards.keys if isinstance(cards,Cards) else tuple(map(card_key,cards))
    return _packed(keys,"j_smeared" in live(line),chance)


def neutral_view(obs):
    """A fresh blind: shop views still carry the previous round's played-hand marks."""
    hands={h:{k:0 if "round" in k else v for k,v in row.items()} for h,row in obs["hands"].items()}
    cr=dict(obs["current_round"],hands_played=0,discards_used=0)
    return dict(obs,phase="selecting_hand",blind=NEUTRAL,hands=hands,current_round=cr)


def _target(x):
    return {"suit":x} if isinstance(x,str) else x or {}


def targets(obs,cards,pools,lines):
    """[2,pools,3] Ancient suit, Idol rank, Idol suit. Row 0: as shown now. Row 1: a later round.

    A target the view does not show is averaged: suits in turn, Idol cards drawn from the deck.
    """
    out=np.zeros((2,pools,3),np.int32)
    out[...,1]=-1
    if not any(live(line)&{"j_ancient","j_idol"} for line in lines):
        return out
    normal=[c for c in cards if c.get("rank") in RANK_TO_IDX and c.get("key")!="m_stone"]
    for k in range(pools):
        out[:,k,0]=1<<k%4
        if normal:
            c=normal[int(_U[k,255]*len(normal))]
            out[:,k,1:]=RANK_TO_IDX[c["rank"]],SUIT_BIT.get(c.get("suit"),0)
    cr=obs["current_round"]
    if cr.get("ancient_card"):
        out[0,:,0]=SUIT_BIT.get(_target(cr["ancient_card"]).get("suit"),0)
    if cr.get("idol_card"):
        idol=_target(cr["idol_card"])
        out[0,:,1:]=RANK_TO_IDX.get(idol.get("rank"),-1),SUIT_BIT.get(idol.get("suit"),0)
    return out


def observatory(obs,used=None):
    weight=np.ones(12)
    for j,c in enumerate(obs.get("consumables") or ()):
        if c.get("key") in PLANET_TO_HAND and not hidden(c) and j!=used:
            weight[HAND_TYPES.index(PLANET_TO_HAND[c["key"]])]*=1.5
    return weight


MEMO=2048
_done={}


def run(obs,cards,lines,jobs,tx=None,picks=None,aims=None):
    """Jobs: line, rule, planet, hand size, cards seen, hands, mode, skipped joker (-1 none), aim row,
    and the discards the blind starts with.

    Returns blind totals [P,K], one-hand scores [P,K] and per-type means [P,12].
    """
    lib=library()
    memo=picks is None and aims is None
    jobs=np.array(jobs,np.int32).reshape(-1,10)
    tx=np.ones((len(jobs),12)) if tx is None else np.ascontiguousarray(tx,np.float64)
    n=len(cards)
    if picks is None:
        picks=np.argsort(_U[:,:n],axis=1)[:,:min(n,MAX_SEEN,int(jobs[:,4].max()))]
    picks=np.ascontiguousarray(picks,np.uint8)
    pools,m=picks.shape
    jobs[:,4]=np.clip(jobs[:,4],1,m)
    aims=np.ascontiguousarray(targets(obs,cards,pools,lines) if aims is None else aims,np.int32)
    out=np.empty((len(jobs),pools)),np.empty((len(jobs),pools)),np.empty((len(jobs),12))
    view=neutral_view(obs)
    groups={}
    for i,line in enumerate(lines):  # Only these jokers may change how a card is packed.
        keys=live(line)
        groups.setdefault(("j_smeared" in keys,odds(obs,line)),[]).append(i)
    for (_,chance),ids in groups.items():
        rows=np.flatnonzero(np.isin(jobs[:,0],ids))
        if not len(rows):
            continue
        deck=pack_cards(lines[ids[0]],cards,chance)
        packed=(_EvalContext*len(ids))()
        codes=np.empty((len(ids),MAX_JOKERS),np.int32)
        where={}
        for j,i in enumerate(ids):
            codes[j]=pack(view,obs,lines[i],cards[:1],packed[j])
            alive=[q for q,x in enumerate(lines[i]) if not hidden(x)]
            where[i]=j,{old:new for new,old in enumerate(alive)}
        sub=jobs[rows]
        for r in sub:
            j,index=where[int(r[0])]
            r[0]=j
            r[7]=index.get(int(r[7]),-1)
        if memo:
            # A job's result depends on nothing but this key. Rerolls and repeated hands ask again.
            head=(cards.keys,"j_smeared" in live(lines[ids[0]]),chance,aims.tobytes())
            sides=[(bytes(packed[j]),codes[j].tobytes()) for j in range(len(ids))]
            names=[(head,sides[r[0]],r[1:].tobytes(),tx[i].tobytes()) for i,r in zip(rows,sub)]
            hits=[_done.get(k) for k in names]
            for i,hit in zip(rows,hits):
                if hit is not None:
                    for x,y in zip(out,hit):
                        x[i]=y
            todo=[k for k,hit in enumerate(hits) if hit is None]
            if not todo:
                continue
            rows,names,sub=rows[todo],[names[k] for k in todo],np.ascontiguousarray(sub[todo])
        part=[np.empty((len(rows),x.shape[1])) for x in out]
        weights=np.ascontiguousarray(tx[rows])
        code=lib.sl_eval(deck,len(deck),packed,codes.ctypes.data,sub.ctypes.data,len(sub),
            weights.ctypes.data,aims.ctypes.data,1+.5*min(1.,chance/2),picks.ctypes.data,pools,m,
            *(x.ctypes.data for x in part))
        if code:
            raise RuntimeError(f"sl_eval failed: {code}")
        for x,y in zip(out,part):
            x[rows]=y
        if memo:
            while len(_done)>MEMO:
                del _done[next(iter(_done))]
            for k,name in enumerate(names):
                _done[name]=tuple(y[k].copy() for y in part)
    return out


def _shift(b,delta,sign=1):
    return dict(b,**{k:b[k]+sign*v for k,v in (delta or {}).items()})


def after(obs,b,a):
    """The modelled result of one action, or None when score_lift has no estimate."""
    kind,js=a[0],b["line"]
    if kind=="SellCard":
        if a[1]!="jokers" or js[a[2]].get("face_down"):
            return None
        gone=js[a[2]]
        delta=None if gone.get("debuff") else PASSIVE.get(gone.get("key"))
        return _shift(dict(b,line=js[:a[2]]+js[a[2]+1:]),delta,-1)
    if kind=="RedeemVoucher":
        key=obs["shop"]["vouchers"][a[1]].get("key")
        if key=="v_observatory":
            return dict(b,observatory=True)
        return _shift(b,VOUCHER[key]) if key in VOUCHER else None
    if kind not in ("BuyCard","BuyAndUse","PickPackCard","UseConsumable"):
        return None
    card,_=bc_pilot.resolve_card(obs,a)
    if not card or card.get("face_down"):
        return None
    key=card.get("key") or ""
    if key.startswith("j_"):
        return _shift(dict(b,line=js+[card]),PASSIVE.get(key))
    used=a[1] if kind=="UseConsumable" else None
    if key=="c_black_hole":
        return dict(b,planet=12)
    if key in PLANET_TO_HAND:
        return dict(b,planet=HAND_TYPES.index(PLANET_TO_HAND[key]),used=used)
    return None


def base_spec(obs):
    g,cr=obs["game"],obs["current_round"]
    combat=obs["phase"]=="selecting_hand"
    return dict(line=list(obs["jokers"]),planet=-1,size=g.get("hand_size",8),ante=ante_of(obs),
        hands=cr["hands_left"]+(cr.get("hands_played",0) if combat else 0),
        discards=cr.get("discards_left",2)+(cr.get("discards_used",0) if combat else 0),
        observatory="v_observatory" in (obs.get("vouchers") or ()),used=None)


def _log(x):
    return np.clip(np.log2(np.maximum(x,1e-6)),-6,6)/3


def evaluate(obs,actions=()):
    """State features [DIM] and per-action lifts [len(actions), LIFT_DIM].

    State: neutral total vs Big, boss total vs boss, boss clear fraction, strong single hand vs
    boss, neutral total vs the next ante's boss, hand-type breadth, boss lower quartile, spread.
    Lift: log ratio of the neutral and boss margins, change in clear fraction, modelled flag.
    """
    lifts=np.zeros((len(actions),LIFT_DIM),np.float32)
    cards=visible_deck(obs)
    if not cards:
        return np.zeros(DIM,np.float32),lifts
    boss=((obs.get("blinds") or {}).get("Boss") or {}).get("key")
    later=int(obs["game"].get("blind_on_deck")!="Boss")  # Ancient and Idol change every round.
    base=base_spec(obs)
    specs,owner=[base],[]
    for i,a in enumerate(actions):
        s=after(obs,base,a)
        if s:
            specs.append(s)
            owner.append(i)
    combat=obs["phase"]=="selecting_hand"
    lines,index,jobs,tx,plain,bossy=[],{},[],[],[],[]
    known={}
    def add(job,weight):
        """Most bosses change nothing that is modelled here, so their job repeats the neutral one."""
        key=job,tuple(weight)
        if key not in known:
            known[key]=len(jobs)
            jobs.append(job)
            tx.append(weight)
        return known[key]
    need_n,need_b,hands_n=[],[],[]
    for s in specs:
        line=s["line"]
        li=index.setdefault(id(line),len(lines))
        if li==len(lines):
            lines.append(line)
        keys=live(line)
        burglar=0 if combat else sum(not hidden(j) and j.get("key")=="j_burglar" for j in line)
        hands=max(1,s["hands"]+3*burglar)
        discards=0 if burglar else max(0,s["discards"])
        size=max(1,s["size"])
        weight=observatory(obs,s["used"]) if s["observatory"] else np.ones(12)
        plain.append(add((li,0,s["planet"],size,size+1+discards,hands,0,-1,0,discards),weight))
        b=None if "j_chicot" in keys else boss
        hold=max(1,size-(b=="bl_manacle"))
        # The Needle spends every discard on one hand. The Water has none.
        seen=hold+1+(0 if b=="bl_water" else discards*(2 if b=="bl_needle" else 1))
        skipped=range(len(line)) if b in LEAVE_ONE and line else (-1,)
        aim=later if keys&{"j_ancient","j_idol"} else 0
        bossy.append([add((li,RULES.get(b,0),s["planet"],hold,seen,1 if b=="bl_needle" else hands,
                           MODES.get(b,0),k,aim,0 if b=="bl_water" else discards),weight) for k in skipped])
        hands_n.append(hands)
        need_n.append(1.5*amount(s["ante"]))
        need_b.append(amount(s["ante"])*(min(2,MULT.get(boss,2)) if b is None else MULT.get(b,2)))
    totals,single,types=run(obs,cards,lines,jobs,np.stack(tx))
    if boss=="bl_final_heart":  # A random joker is disabled each hand.
        tb=np.stack([totals[r].mean(0) for r in bossy])
        sb=np.stack([single[r].mean(0) for r in bossy])
    else:  # Verdant Leaf: sell the least useful joker. Otherwise there is one row.
        pick=[max(r,key=lambda i:totals[i].mean()) for r in bossy]
        tb,sb=totals[pick],single[pick]
    need_n,need_b=np.array(need_n),np.array(need_b)
    margin_n,margin_b=totals[plain].mean(1)/need_n,tb.mean(1)/need_b
    clear=(tb>=need_b[:,None]).mean(1)
    kinds=np.sort(types[plain[0]])[::-1]
    one=single[plain[0]]
    state=np.array([_log(margin_n[0]),_log(margin_b[0]),clear[0],_log(np.quantile(sb[0],.9)/need_b[0]),
        _log(totals[plain[0]].mean()/(2*amount(base["ante"]+1))),
        kinds[:hands_n[0]].sum()/max(1,hands_n[0]*kinds[0]),_log(np.quantile(tb[0],.25)/need_b[0]),
        min(2,one.std()/max(1,one.mean()))],np.float32)
    if owner:
        ratio=lambda x:np.clip(np.log2(np.maximum(x[1:],1e-9)/max(x[0],1e-9)),-3,3)/2
        lifts[owner]=np.stack((ratio(margin_n),ratio(margin_b),clear[1:]-clear[0],np.ones(len(owner))),1)
    return state,lifts
