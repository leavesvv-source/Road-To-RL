"""Public scoring ABI and independent slow reference. Only PreviewBudget certifies."""
import ctypes as ct
from functools import lru_cache
from itertools import combinations
import math
import os
from pathlib import Path

import numpy as np
from stage2.tactics import (HAND_TYPES, RANK_TO_IDX, _STRAIGHT_WINS_CACHE,
                            _effective_suits, estimate_play_score)
from stage3.fast_tactics import _EvalContext, _pack_context
from stage5.actions import _card_value_score
from stage8.mechanics import _matches, active, classify, outcome
from .plan import public_obs, forced_indices

CAND_NUM_DIM = 80
JOKERS = "green_joker square trousers ride_the_bus obelisk runner wee vampire space supernova dna sixth_sense burnt trading castle mail idol ancient hit_the_road faceless".split()
HAND_ID = {h:i for i,h in enumerate(HAND_TYPES)}


def bits(indices):
    return sum(1<<int(i) for i in indices)


@lru_cache(maxsize=8192)
def unpack(mask):
    return tuple(i for i in range(mask.bit_length()) if mask>>i&1)


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(Path(__file__).with_name("libfast_combat.so")))
    ptr, integer = ct.c_void_p, ct.c_int
    assert lib.fcv_abi()==ct.sizeof(_EvalContext)
    lib.fcv_score.argtypes = [ptr,integer,integer,ptr,ptr,ptr]
    lib.fcv_emit.argtypes = [ptr]*4+[ct.c_double,integer]+[ptr]*6+[integer]
    lib.fcv_windows.argtypes = [integer,ptr,integer]
    lib.fcv_windows.restype = None
    for mode,key in enumerate(((False,5),(False,4),(True,5),(True,4))):
        wins = np.array([bits(w) for w in reversed(_STRAIGHT_WINS_CACHE[key])],np.uint16)
        assert 0<len(wins)<=256
        lib.fcv_windows(mode,wins.ctypes.data,len(wins))
    return lib


def public_pool(obs):
    # Jackdaw marks concealed hand cards as remaining already. Never subtract
    # hidden identities or add them twice. Fail closed for incomplete exports.
    pool = [c for c in obs["deck"] if c.get("remaining") and not c.get("face_down")]
    expected = obs["deck_size"] + sum(bool(c.get("face_down")) for c in obs["hand"])
    if len(pool)<expected:
        return [c for c in obs["deck"] if not c.get("face_down")]
    return pool


def metadata(obs,can_disc):
    hand, keys, cr = obs["hand"],active(obs),obs["current_round"]
    g,bl = obs["game"],obs["blind"]
    boss = bl["key"] if not bl.get("disabled") else None
    flags = [not cr.get("hands_played"),not cr.get("discards_used"),
             len(obs["consumables"])<g.get("consumable_slots",2),can_disc,
             boss=="bl_ox",boss=="bl_arm",boss=="bl_tooth",boss=="bl_hook",
             boss=="bl_psychic",boss=="bl_eye",boss=="bl_mouth" and not bl.get("mouth_hand"),
             boss=="bl_serpent"]
    pool = public_pool(obs)
    suits,ranks = [0]*4,[0]*13
    smeared = "j_smeared" in keys
    for c in pool:
        if c.get("key")=="m_stone":
            continue
        sm = _effective_suits(c,smeared)
        for u in range(4):
            suits[u] += (sm>>u)&1
        rank = RANK_TO_IDX.get(c.get("rank"))
        if rank is not None:
            ranks[rank]+=1
    todo = {(j.get("ability") or {}).get("to_do_poker_hand") for j in obs["jokers"] if not j.get("debuff")}
    meta = np.array([cr["hands_left"],bits(forced_indices(hand)),
        bits(HAND_ID[h] for h in todo if h in HAND_ID), HAND_ID.get(g.get("most_played_hand"),-1),
        len(pool),obs["deck_size"],g.get("hand_size",len(hand))-len(hand),
        bits(i for i,on in enumerate(flags) if on),bits(i for i,k in enumerate(JOKERS) if "j_"+k in keys),
        *(obs["hands"][h].get("played",0) for h in HAND_TYPES),*suits,*ranks],np.int32)
    attrs = [0]*24
    for i,c in enumerate(hand):
        key, rank, seal = c.get("key"),c.get("rank"),c.get("seal")
        ok = not c.get("debuff") and not c.get("face_down")
        face = rank in ("Jack","Queen","King")
        values = (key=="m_steel",key=="m_glass",seal=="Red",seal=="Blue",key=="m_gold",
            seal=="Purple",face,rank=="King",c.get("debuff"),c.get("face_down"),
            c.get("suit") in ("Spades","Clubs"),ok and (face or "j_pareidolia" in keys),
            ok and rank=="2",rank=="6",ok and key not in (None,"c_base"),ok and seal=="Blue",
            ok and key=="m_gold",ok and seal=="Purple",
            _matches(c,cr.get("castle_card"),keys),_matches(c,cr.get("mail_card"),keys),
            ok and _matches(c,cr.get("idol_card"),keys),ok and _matches(c,cr.get("ancient_card"),keys),
            rank=="Jack",ok and seal=="Gold")
        for j,on in enumerate(values):
            if on:
                attrs[j] |= 1<<i
    return meta,np.asarray(attrs,np.uint16),np.array([_card_value_score(c,obs) for c in hand],np.float32)


class CombatBatch:
    """Two passes over all subsets. Between them the planner may replace whole rows."""
    def __init__(self,obs,can_disc,perms=None,mode=None):
        self.obs = obs = public_obs(obs)
        self.mode = mode or os.getenv("BALATRO_COMBAT","native")
        if self.mode not in ("native","py","shadow"):
            raise ValueError(self.mode)
        self.n = n = len(obs["hand"])
        if not 1<=n<=16:
            raise ValueError(f"16-bit combat mask requires 1..16 cards, got {n}")
        self.can_disc = can_disc
        self.meta,self.attrs,self.val = metadata(obs,can_disc)
        self.needed = max(1,obs["blind"]["chips"]-obs["game"]["chips"])
        js = obs["jokers"]
        perms = perms or [tuple(range(len(js)))]
        views = [dict(obs,jokers=[js[i] for i in perm]) for perm in perms]
        count = sum(math.comb(n,k) for k in range(1,6))
        self.masks = np.empty(count,np.uint16)
        self.cls = np.empty((count,2),np.uint16)
        self.scores = np.empty((count,len(views),2),np.float64)
        if self.mode!="py":
            contexts = (_EvalContext*len(views))()
            for view,ctx in zip(views,contexts):
                if not _pack_context(view,ctx):
                    raise ValueError("unsupported native score context")
            self.ctx = contexts
            size = library().fcv_score(contexts,len(views),count,self.masks.ctypes.data,
                                        self.cls.ctypes.data,self.scores.ctypes.data)
            assert size==count
        if self.mode!="native":
            masks,cls,scores = self._reference_scores(views)
            if self.mode=="py":
                self.masks,self.cls,self.scores = masks,cls,scores
            else:
                np.testing.assert_array_equal(masks,self.masks)
                np.testing.assert_array_equal(cls,self.cls)
                np.testing.assert_allclose(scores,self.scores,atol=1e-5,rtol=0)
        self.legal = np.flatnonzero((self.masks & self.meta[1])==self.meta[1])
        self.best = self.scores[:,:,0].argmax(1)
        self.selected = self.scores[np.arange(count),self.best].copy()
        self.cert = np.zeros(count,np.uint8)
        self.swaps = np.zeros(count,np.uint8)

    def _reference_scores(self,views):
        keys = active(self.obs)
        masks,cls,scores = [],[],[]
        for k in range(1,6):
            for sub in combinations(range(self.n),k):
                name,sc = classify(self.obs["hand"],sub,keys)
                masks.append(bits(sub))
                cls.append((HAND_ID[name],bits(sc)))
                scores.append([estimate_play_score(view,sub)[:2] for view in views])
        return np.array(masks,np.uint16),np.array(cls,np.uint16),np.array(scores,np.float64)

    def emit(self,out=None):
        count = len(self.legal)*(1+self.can_disc)
        if out is None:
            out = np.empty((count,CAND_NUM_DIM),np.float32)
        assert out.flags.c_contiguous and out.dtype==np.float32 and out.shape==(count,CAND_NUM_DIM)
        if self.mode!="py":
            ptr = lambda x:x.ctypes.data
            size = library().fcv_emit(self.ctx,ptr(self.meta),ptr(self.attrs),ptr(self.val),
                self.needed,len(self.masks),ptr(self.masks),ptr(self.cls),ptr(self.selected),
                ptr(self.cert),ptr(self.swaps),ptr(out),count)
            assert size==count
        if self.mode!="native":
            ref = self._reference_emit()
            if self.mode=="py":
                out[:]=ref
            else:
                np.testing.assert_allclose(out,ref,rtol=0,atol=9.99e-6)
        return out

    def _reference_emit(self):
        obs, n, keys = self.obs,self.n,active(self.obs)
        flags = int(self.meta[7])
        hook,psychic,eye,mouth,serpent = [bool(flags&(1<<i)) for i in range(7,12)]
        K = 12 if eye or mouth else 1
        dp = np.full((K,1<<n),-np.inf,np.float32)
        dp[:,0]=0
        dp[self.cls[:,0] if K>1 else 0,self.masks] = self.selected[:,0]
        for b in range(n):
            t=dp.reshape(-1,2,1<<b)
            np.maximum(t[:,1],t[:,0],out=t[:,1])
        top = max(self.legal,key=lambda i:tuple(self.selected[i]))
        high = self.selected[top,0]
        any_lethal = bool(self.cert[self.legal].any())
        nd = self.needed
        a = list(map(int,self.attrs))
        hands,_,_,_,pool,deck,extra = map(int,self.meta[:7])
        vals = list(map(float,self.val))
        suits,ranks = list(map(int,self.meta[21:25])),list(map(int,self.meta[25:]))
        result = np.zeros(((1+self.can_disc)*len(self.legal),80),np.float32)
        for j,i in enumerate(self.legal):
            m,ht,sc = int(self.masks[i]),*map(int,self.cls[i])
            sub = unpack(m)
            k = len(sub)
            keep = (1<<n)-1-m
            ct_ = lambda index,mask=m:(a[index]&mask).bit_count()
            e,c = self.selected[i]
            for disc in range(1+self.can_disc):
                f=result[j+disc*len(self.legal)]
                f[1],f[9],f[20]=k/5,min(1.5,ct_(0,keep)/4),any_lethal
                if not disc:
                    f[0]=1
                    f[2:9]=(min(1.5,math.log1p(e)/15),e/max(1,high),min(2,e/nd),min(2,c/nd),
                            self.cert[i],min(3,e*hands/nd),i==top)
                    f[10:20]=(ct_(1)/4,min(1.5,ct_(2)/3),min(1.5,ct_(3,keep)/2),
                        min(1.5,ct_(4,keep)/3),bool(keep) and ct_(10,keep)==n-k,
                        "j_square" in keys and k==4,ct_(6)/5,min(1.5,ct_(7,keep)/4),ct_(8)/5,ct_(9)/5)
                    f[21],f[26]=any_lethal and not self.cert[i],self.swaps[i]/10
                else:
                    dv = sum(vals[t] for t in sub)
                    f[22],f[4],f[10],f[12]=1,min(2,high/nd),min(1.5,ct_(1,keep)/4),min(1.5,ct_(5)/2)
                    f[25:27]=(max(0,min(1.5,(sum(vals)-dv)/(2*max(1,n-k)))),min(1.5,dv/(2*k)))
                    d=max(0,min(deck,pool,3 if serpent else k+extra))
                    held=[obs["hand"][t] for t in unpack(keep)]
                    held=[c for c in held if not c.get("face_down") and
                          (c.get("key")!="m_stone" or c.get("debuff"))]
                    def hit(M,r):
                        return sum(math.comb(M,x)*math.comb(pool-M,d-x)
                                   for x in range(max(0,r),d+1))/math.comb(pool,d)
                    freq=[sum(bool(_effective_suits(c,"j_smeared" in keys)&(1<<u)) for c in held) for u in range(4)]
                    f[75]=max(hit(s,(4 if "j_four_fingers" in keys else 5)-freq[u]) for u,s in enumerate(suits))
                    f[76]=hit(sum(ranks[r] for r in {RANK_TO_IDX[c["rank"]] for c in held}),1)
                outcome(f,obs,["Discard" if disc else "PlayHand",sub],keys)
                last=not disc and hands==1
                unknown=not last and ((not disc and hook) or (psychic and n-k<5) or
                                      (not disc and K>1 and bool(m&a[9])))
                rest=0 if last or unknown else max(float(dp[t,keep]) for t in range(K)
                    if disc or not ((eye and ht==t) or (mouth and ht!=t)))
                f[72:75]=min(1.5,math.log1p(rest)/15),min(2,((0 if disc else e)+rest)/nd),unknown
                f[77]=ct_(22) if disc and "j_hit_the_road" in keys else 0
                f[78]=disc and "j_faceless" in keys and ct_(11)>=3
                f[79]=ct_(23,sc) if not disc and not f[33] and not f[61] else 0
        return result
