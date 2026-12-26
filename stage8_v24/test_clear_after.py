"""Check clear_after: exact scores now (all bosses), exact next hands, calibration, speed."""
from __future__ import annotations
import argparse
from collections import defaultdict
import random
import time
import numpy as np
from stage8_v24 import score_lift as S
from stage8_v24.clear_after import MAX_HAND, clear_chance, draw_pile, loyalty
from stage8_v24.harvest import add_args, harvest, parallel
from stage8_v24.test_score_lift import WATCH, aims_for, bounded, exact, subsets, table

BONUS={"m_bonus":30,"m_stone":50}
MULT={"m_mult":4,"m_lucky":20}
FACE_DOWN={"bl_house","bl_wheel","bl_fish","bl_mark"}  # Their hidden cards stay marked as remaining.


def moves(obs):
    subs=[list(s) for s in subsets(len(obs["hand"]))]
    out=[["PlayHand",s] for s in subs]
    if obs["current_round"].get("discards_left",0)>0:
        out+=[["Discard",s] for s in subs]
    return out


def arrays(actions):
    return [sum(1<<i for i in a[1]) for a in actions],[a[0]=="PlayHand" for a in actions]


def usable(obs):
    """The engine can judge these: known cards, and jokers whose score is not random growth."""
    return (len(obs["hand"])==8 and len(obs["jokers"])<=3 and not S.live(obs["jokers"])&(WATCH-{"j_loyalty_card"})
        and not any(c.get("face_down") or c.get("forced") for c in [*obs["hand"],*obs["jokers"]]))


def legal(obs):
    return [s for s in subsets(len(obs["hand"])) if obs["blind"]["key"]!="bl_psychic" or len(s)==5]


def score_now(obs):
    """Worst ratios of our score to the engine's over every legal play of one board."""
    subs,line=legal(obs),list(obs["jokers"])
    mine=clear_chance(obs,[sum(1<<i for i in s) for s in subs],[True]*len(subs))[:,2]
    aims=aims_for(obs,line)
    lo,hi=table(obs,line,subs,aims,refine=0)
    ratio=np.where(np.maximum(mine,hi)>0,bounded(mine,lo,hi),1.)
    for q in np.flatnonzero(np.abs(ratio-1)>.005):  # The shared card order may not suit this play.
        a,b=exact(obs,line,subs[q],aims)
        ratio[q]=bounded(mine[q],max(a,lo[q]),max(b,hi[q])) if max(mine[q],b)>0 else 1.
    return ratio


def in_hand(card,like):
    """A drawn deck entry as the hand view would show it."""
    key=card["key"] or "c_base"
    ability=dict(like["ability"],bonus=BONUS.get(key,0),mult=MULT.get(key,0),x_mult=2 if key=="m_glass" else 1,
                 h_x_mult=1.5 if key=="m_steel" else 0,perma_bonus=card.get("perma_bonus") or 0)
    return dict(like,ability=ability,debuff=False,face_down=False,forced=False,
                **{k:card[k] for k in ("key","rank","suit","front","edition","seal")})


def next_hand(task):
    """With one discard left, the next hand is exactly the kept cards plus the draws."""
    o,sub=task
    o=dict(o,current_round=dict(o["current_round"],discards_left=1))
    _,after,pile,picks=clear_chance(o,[sum(1<<i for i in sub)],[False],debug=True)
    draws=max(0,o["game"].get("hand_size",8)-(8-len(sub)))
    drawn=[pile[i] for i in picks[0,:draws]]
    deck=[dict(c) for c in o["deck"]]
    for c in drawn:
        same=next(d for d in deck if d["remaining"] and S.card_key(S.with_ability(d))==S.card_key(c))
        same["remaining"]=False
    hand=[c for i,c in enumerate(o["hand"]) if i not in sub]+[in_hand(c,o["hand"][0]) for c in drawn]
    view=dict(o,hand=hand,deck=deck,deck_size=o["deck_size"]-len(drawn),discard_size=o["discard_size"]+len(sub),
              current_round=dict(o["current_round"],discards_left=0,
                                 discards_used=o["current_round"].get("discards_used",0)+1))
    line=list(o["jokers"])
    lo,hi=table(view,line,subsets(len(hand)),aims_for(view,line))
    return float(bounded(after[0,0],lo.max(),hi.max()))


def predict(obs):
    masks,plays=arrays(moves(obs))
    t=time.thread_time()  # CPU time, which does not depend on what else is running.
    x=clear_chance(obs,masks,plays)
    ms=1e3*(time.thread_time()-t)
    need=obs["blind"]["chips"]-(obs["game"].get("chips") or 0)
    return x[:,0].max(),float(x[:,2].max()*obs["current_round"]["hands_left"]>=need),ms


def check(name,x,tail=.01):
    x=np.asarray(x)
    off=np.mean(np.abs(x-1)>.03)
    print(f"{name} n={len(x)} outside 3%: {off:.2%}, p1/p50/p99 {np.round(np.quantile(x,(.01,.5,.99)),3)}")
    return off<=tail


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    ap.add_argument("--boards",type=int,default=400)
    args=ap.parse_args()
    rows,beaten=harvest(args)
    fights=[(seed,before,o) for seed,before,o,_,_ in rows
            if o["phase"]=="selecting_hand" and 1<=len(o["hand"])<=MAX_HAND]
    rng=random.Random(24)
    for _,_,o in fights[::20]:
        extra=len(draw_pile(o))-o["deck_size"]
        assert extra==0 or (extra>0 and o["blind"]["key"] in FACE_DOWN),"'remaining' does not mark the draw pile"

    good=[o for _,_,o in fights if usable(o)]
    plain=[o for o in good if o["blind"]["key"] in ("bl_small","bl_big")]
    bosses=defaultdict(list)
    for o in good:
        if o["blind"]["key"] not in ("bl_small","bl_big") and not o["blind"].get("disabled"):
            bosses[o["blind"]["key"]].append(o)
    boards=rng.sample(plain,min(args.boards//2,len(plain)))
    for key in sorted(bosses):
        boards+=rng.sample(bosses[key],min(len(bosses[key]),max(4,args.boards//2//len(bosses))))
    phase=defaultdict(list)  # Loyalty Card fires every sixth hand. Cover each point of its cycle.
    for o in good:
        if loyalty(o["jokers"])>=0:
            phase[loyalty(o["jokers"])].append(o)
    assert 0 in phase,"no board where Loyalty Card is about to fire, raise --games"
    cycle=[(k,o) for k in sorted(phase) for o in rng.sample(phase[k],min(4,len(phase[k])))]
    for k,ratio in zip((k for k,_ in cycle),parallel(score_now,[o for _,o in cycle],args.procs,1)):
        assert np.abs(ratio-1).max()<.03,f"Loyalty Card with {k} hands to go: ratio {ratio.min()}..{ratio.max()}"
    print("Loyalty Card phase: PASS, boards by hands to go",{k:len(v) for k,v in sorted(phase.items())})
    found=defaultdict(list)
    for o,ratio in zip(boards,parallel(score_now,boards,args.procs,2)):
        found[o["blind"]["key"]].extend(ratio)
    fine=[check(f"score now, {k}",found[k]) for k in sorted(found)]
    normal=[o for o in plain if not any(c.get("debuff") for c in o["hand"])
            and not S.live(o["jokers"])&{"j_loyalty_card"}]
    tasks=[(o,rng.choice(subsets(8))) for o in rng.sample(normal,min(args.boards,len(normal)))]
    fine.append(check("best next hand",parallel(next_hand,tasks,args.procs,4)))

    o=plain[0]
    for chips,want in ((1,1),(1e12,0)):
        view=dict(o,blind=dict(o["blind"],chips=chips),game=dict(o["game"],chips=0))
        x=clear_chance(view,*arrays(moves(view)))[:,0]
        assert (x==want).all(),f"clear chance must be {want} for a requirement of {chips}"
    richer=dict(o,deck=[dict(c,perma_bonus=(c.get("perma_bonus") or 0)+50) for c in o["deck"]])
    assert clear_chance(richer,*arrays(moves(o)))[:,1].mean()>clear_chance(o,*arrays(moves(o)))[:,1].mean(),\
        "permanent card bonuses in the draw pile are ignored"

    some=fights[::3]
    p,naive,ms=map(np.array,zip(*parallel(predict,[o for *_,o in some],args.procs)))
    won=np.array([beaten[s]>b for s,b,_ in some],float)
    boss=np.array([o["blind"]["key"] not in ("bl_small","bl_big") for *_,o in some])
    for a in np.arange(0,1.01,.125):
        hit=np.abs(p-a)<.0625
        if hit.any():
            print(f"  predicted {a:.3f}: cleared {won[hit].mean():.3f} of {hit.sum()}")
    for name,m in (("all",np.ones(len(p),bool)),("boss",boss)):
        b=[np.mean((x[m]-won[m])**2) for x in (p,naive,np.full(len(won),won[m].mean()))]
        print(f"Brier {name}: clear_after={b[0]:.4f} score*hands={b[1]:.4f} constant={b[2]:.4f}")
        assert b[0]<min(b[1:]),"clear_after must beat the feature it replaces"
    print(f"speed mean={ms.mean():.2f} p95={np.quantile(ms,.95):.2f} max={ms.max():.1f} ms")
    assert all(fine),"scores disagree with the engine"
    assert ms.mean()<4
    print("PASS")


if __name__=="__main__":
    main()
