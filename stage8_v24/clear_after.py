"""Chance to clear the blind after each play or discard, from public cards only."""
from __future__ import annotations
import numpy as np
from stage3.fast_tactics import _EvalContext
from stage8.vocab import ACTION_KIND_TO_ID
from stage8_v24 import score_lift as S

SAMPLES=8
DRAWN=3          # Extra cards one remaining discard is worth. Checked by test_clear_after.
MAX_HAND=12      # Larger hands leave no room for draws in a 16-card pool.
EXTRA_DIM=18     # Shop lift 4, clear chance 4, exact score now 2, build state 8.


def _extra(discards,hands):
    return min(4,round(DRAWN*max(0,discards)/hands)) if hands>0 else 0


def draw_pile(obs):
    """Cards that may still be drawn. Ones drawn face down stay marked, so this can exceed deck_size."""
    return S.Cards(c for c in obs.get("deck") or () if c.get("remaining") and not c.get("face_down"))


def loyalty(line):
    """Hands to play before Loyalty Card fires, or -1. Several cards share the average instead."""
    left={int(j["ability"]["loyalty_remaining"]) for j in line
          if j.get("key")=="j_loyalty_card" and not S.hidden(j)}
    return left.pop() if len(left)==1 else -1


def clear_chance(obs,masks,plays,debug=False):
    """[n,3]: clear chance, mean log2 margin, score now. Masks are bit sets of hand slots.

    With debug, also returns the best next hand [n,SAMPLES], the sorted draw pile and the draws.
    """
    hand,line=list(obs["hand"]),list(obs["jokers"])
    n,pile=len(hand),draw_pile(obs)
    left=min(len(pile),int(obs["deck_size"]))
    if not 1<=n<=MAX_HAND:
        raise ValueError(f"unsupported hand size {n}")
    g,cr,b=obs["game"],obs["current_round"],obs["blind"]
    key=None if b.get("disabled") else b.get("key")
    size=max(1,int(g.get("hand_size",8)))
    hands,discards=int(cr["hands_left"]),int(cr.get("discards_left",0))
    after_play,after_drop=_extra(discards,hands-1),_extra(discards-1,hands)
    q=min(left,S.MAX_SEEN-n,max(0,size-n)+5+max(after_play,after_drop))
    f=min(left,S.MAX_SEEN,size+after_play)
    order=np.argsort(S._U[:SAMPLES,:len(pile)],axis=1).astype(np.uint8)
    picks=np.ascontiguousarray(order[:,:q])
    fresh=np.ascontiguousarray(order[:,::-1][:,:f])
    ctx=(_EvalContext*1)()
    codes=S.pack(obs,obs,line,hand,ctx[0])
    deck=S.pack_cards(line,pile,S.odds(obs,line))
    # _pack_context has already applied The Flint to the hand levels.
    spot=np.array([S.RULES.get(key,0)&~S.RULES["bl_flint"],S.MODES.get(key,0),size,hands,discards,
                   3 if key=="bl_serpent" else 0,ctx[0].banned_hand_mask,after_play,after_drop,loyalty(line),left],np.int32)
    tx=S.observatory(obs) if "v_observatory" in (obs.get("vouchers") or ()) else np.ones(12)
    aimed=S.live(line)&{"j_ancient","j_idol"}
    aims=np.ascontiguousarray(S.targets(obs,S.visible_deck(obs) if aimed else [],SAMPLES,[line])[0])
    masks=np.ascontiguousarray(masks,np.uint32)
    plays=np.ascontiguousarray(plays,np.uint8)
    out=np.empty((len(masks),3))
    after=np.empty((len(masks),SAMPLES)) if debug else None
    need=max(1.,float(b["chips"])-float(g.get("chips") or 0))
    code=S.library().sl_clear(ctx,deck,len(deck),codes.ctypes.data,spot.ctypes.data,tx.ctypes.data,
        aims.ctypes.data,1+.5*min(1.,S.odds(obs,line)/2),need,picks.ctypes.data,SAMPLES,q,
        fresh.ctypes.data,f,masks.ctypes.data,plays.ctypes.data,len(masks),out.ctypes.data,
        after.ctypes.data if debug else None)
    if code:
        raise RuntimeError(f"sl_clear failed: {code}")
    return (out,after,pile,picks) if debug else out


def extras(obs,actions):
    """[n,EXTRA_DIM] actor inputs, one row per action. The last eight columns also feed the critic."""
    return features(obs,actions)[0]


def features(obs,actions):
    """The rows of extras, and the attainable score of each play or discard row (None for huge hands).

    Actions are a plain list, or the Choices of a packed decision, which already hold card masks.
    """
    now=None
    out=np.zeros((len(actions),EXTRA_DIM),np.float32)
    if hasattr(actions,"sel"):
        first,rest,rows=actions.start,actions.other,range(actions.start)
        masks,plays=actions.sel[:first],actions.kind[:first]==ACTION_KIND_TO_ID["PlayHand"]
    else:
        first,rest,rows=0,actions,[i for i,a in enumerate(actions) if a[0] in ("PlayHand","Discard")]
        masks=[sum(1<<int(i) for i in actions[r][1]) for r in rows]
        plays=np.array([actions[r][0]=="PlayHand" for r in rows])
    out[:,10:],out[first:,:4]=S.evaluate(obs,rest)
    if len(rows) and 1<=len(obs["hand"])<=MAX_HAND:
        x=clear_chance(obs,masks,plays)
        need=max(1.,float(obs["blind"]["chips"])-float(obs["game"].get("chips") or 0))
        now=x[:,2]
        out[rows,4:10]=np.stack((x[:,0],np.clip(x[:,1],-6,6)/3,x[:,0]-x[:,0].max(),np.ones(len(rows)),
            np.where(plays,S._log(now/need),0),now/max(1.,now.max())),1)
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite V2.4 features")
    return out,now
