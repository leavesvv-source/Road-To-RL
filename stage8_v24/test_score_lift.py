"""Judge score_lift against the exact engine: jokers, copies, combos, random lines, blinds, speed."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import ctypes as ct
from itertools import combinations, permutations
import json
from pathlib import Path
import pickle
import random
import time
import numpy as np
from stage2.tactics import RANK_TO_IDX
from stage3.fast_tactics import _EvalContext
from stage8.hand_order import _shadow
from stage8.mechanics import CENTERS
from stage8_v24 import score_lift as S
from stage8_v24.harvest import CACHE, add_args, harvest, jokers_of, parallel

# Averaged by design, or changed by the play in ways score_lift does not model. Never asserted.
WATCH={"j_loyalty_card","j_midas_mask","j_hiker","j_space","j_misprint","j_lucky_cat","j_dna",
       "j_sixth_sense"}
RANDOM={"j_misprint","j_bloodstone","j_space"}
REQUIRED={"j_card_sharp","j_blackboard","j_raised_fist","j_blueprint","j_brainstorm"}
COMBOS=(("j_hanging_chad","j_photograph"),("j_mime","j_baron"),("j_mime","j_shoot_the_moon"),
        ("j_mime","j_raised_fist"),("j_blackboard","j_raised_fist"),("j_blackboard","j_half"),
        ("j_sock_and_buskin","j_photograph"),("j_pareidolia","j_photograph"),("j_smeared","j_blackboard"),
        ("j_splash","j_hack"),("j_splash","j_half"),("j_four_fingers","j_shortcut"),
        ("j_baseball","j_fibonacci"),("j_baseball","j_blueprint","j_fibonacci"),
        ("j_ride_the_bus","j_scary_face"),("j_swashbuckler","j_blueprint"),
        ("j_brainstorm","j_cavendish","j_joker"),("j_brainstorm","j_photograph","j_smiley"),
        ("j_blueprint","j_brainstorm","j_photograph"),("j_blueprint","j_hanging_chad","j_photograph"),
        ("j_blueprint","j_brainstorm","j_baron"),("j_blueprint","j_mime","j_baron"))
LOW,HIGH=.97,1.03


def subsets(n):
    return [s for k in range(1,min(5,n)+1) for s in combinations(range(n),k)]


def aims_for(view,line):
    """Reads the Ancient suit and Idol card from engine previews. The view may not show them."""
    out=np.zeros((2,S.POOLS,3),np.int32)
    out[...,1]=-1
    for card in line:
        key=card.get("key")
        if key not in ("j_ancient","j_idol"):
            continue
        bare,armed=(_shadow(dict(view,jokers=x)) for x in ([],[dict(card,edition=None)]))
        for i,c in enumerate(view["hand"]):
            if c.get("key") in ("m_wild","m_stone"):
                continue
            if armed.preview_play([i],rolls="low").total>1.2*bare.preview_play([i],rolls="low").total:
                suit=S.SUIT_BIT[c["suit"]]
                if key=="j_ancient":
                    out[...,0]=suit
                else:
                    out[...,1],out[...,2]=RANK_TO_IDX[c["rank"]],suit
    return out


def multiplies(c,keys,aims):
    """Does this card multiply when played?"""
    ancient,rank,suit=(int(x) for x in aims[0,0])
    bit=15 if c.get("key")=="m_wild" else S.SUIT_BIT.get(c.get("suit"),0)
    return bool(c.get("key")=="m_glass" or str(c.get("edition") or "").lower()=="polychrome"
        or ("j_triboulet" in keys and c.get("rank") in ("King","Queen")) or ("j_bloodstone" in keys and bit&2)
        or bit&ancient or (bit&suit and RANK_TO_IDX.get(c.get("rank"))==rank))


def stays(c,keys):
    """Order of held cards: additions, then cards that also multiply, then plain factors."""
    factor=c.get("key")=="m_steel" or ("j_baron" in keys and c.get("rank")=="King")
    return 0 if not factor else 1 if "j_shoot_the_moon" in keys and c.get("rank")=="Queen" else 2


def preview(view,line,order,subs,noisy):
    """Engine (low, high) totals with the hand in this order."""
    place={c:p for p,c in enumerate(order)}
    game=_shadow(dict(view,jokers=list(line),hand=[view["hand"][i] for i in order]))
    out=np.zeros((2,len(subs)))
    for q,s in enumerate(subs):
        idx=sorted(place[i] for i in s)
        out[0,q]=game.preview_play(idx,rolls="low").total
        out[1,q]=game.preview_play(idx,rolls="high").total if noisy else out[0,q]
    return out


def is_noisy(view,line):
    return bool(S.live(line)&RANDOM or any(c.get("key")=="m_lucky" for c in view["hand"]))


def exact(view,line,sub,aims):
    """(low, high) of one play, with the hand and jokers arranged for this very play."""
    keys,hand=S.live(line),view["hand"]
    held=[i for i in range(len(hand)) if i not in sub]
    lowest=min((RANK_TO_IDX.get(hand[i].get("rank"),99) for i in held),default=99)
    def low(i):  # Raised Fist prefers its card early, but takes the last of equal cards.
        return "j_raised_fist" in keys and RANK_TO_IDX.get(hand[i].get("rank"))==lowest
    def arranged(rule):  # Of equal cards a debuffed one goes first, so that Raised Fist takes a live one.
        return tuple(sorted(held,key=lambda i:(rule(i),not hand[i].get("debuff"))))
    helds={arranged(lambda i:stays(hand[i],keys))}
    if "j_raised_fist" in keys:
        for rule in (lambda i:(0 if low(i) and not stays(hand[i],keys) else 1 if low(i) else 2,stays(hand[i],keys)),
                     lambda i:(1 if low(i) else stays(hand[i],keys),stays(hand[i],keys)),
                     lambda i:(1 if low(i) else stays(hand[i],keys),-stays(hand[i],keys))):
            helds.add(arranged(rule))
    played=sorted(sub,key=lambda i:multiplies(hand[i],keys,aims))
    fronts={tuple(played),tuple(sorted(sub,key=lambda i:(multiplies(hand[i],keys,aims),-i)))}
    if keys&{"j_hanging_chad","j_photograph"}:
        fronts|={(i,*(x for x in played if x!=i)) for i in played}
    noisy,best=is_noisy(view,line),np.zeros(2)
    for order in permutations(line):
        for f in fronts:
            for h in helds:
                best=np.maximum(best,preview(view,order,[*f,*h],[sub],noisy)[:,0])
    return best


def table(view,line,subs,aims,refine=6):
    """Engine (low, high) totals of each subset, maximised over joker order and card order.

    One shared hand order serves all subsets first. The leaders are then arranged one by one.
    """
    keys,hand=S.live(line),view["hand"]
    base=sorted(range(len(hand)),key=lambda i:2*multiplies(hand[i],keys,aims)+stays(hand[i],keys))
    fronts=[base]
    if keys&{"j_hanging_chad","j_photograph"}:
        fronts+=[[i]+[x for x in base if x!=i] for i in base]
    noisy,best=is_noisy(view,line),np.zeros((2,len(subs)))
    for order in permutations(line):
        for front in fronts:
            best=np.maximum(best,preview(view,order,front,subs,noisy))
    for q in np.argsort(-best[1])[:refine]:
        best[:,q]=np.maximum(best[:,q],exact(view,line,subs[q],aims))
    return best[0],np.maximum(best[0],best[1])


def ours(view,line,hands=2,mode=0,aims=None):
    cards=list(view["hand"])
    n=len(cards)
    picks=np.tile(np.arange(n,dtype=np.uint8),(S.POOLS,1))
    total,single,_=S.run(dict(view,jokers=line),cards,[line],[(0,0,-1,n,n,hands,mode,-1,0,view["current_round"]["discards_left"])],picks=picks,aims=aims)
    return total[0,0],single[0,0]


def bounded(mine,lo,hi):
    """One means the estimate lies inside the engine's roll bounds. The engine rounds totals down."""
    mine=np.floor(mine+1e-6)
    return mine/np.maximum(1e-9,np.minimum(np.maximum(mine,lo),hi))


def judgeable(view,line):
    """Vampire turns a Stone back into its hidden rank, for which the engine puts a stand-in.

    Such scores mean nothing, so the Stones become Bonus cards of a known rank.
    """
    if "j_vampire" not in S.live(line):
        return view
    look=lambda c:tuple(c.get(k) for k in ("key","edition","seal"))
    known=dict(key="m_bonus",rank="7",suit="Clubs",front="C_7")
    hand,deck=list(view["hand"]),list(view["deck"])
    for i,c in enumerate(hand):
        if c["key"]=="m_stone":  # The engine wants every hand card to be in the deck view too.
            same=[j for j,d in enumerate(deck) if not d["remaining"] and look(d)==look(c)]
            j=min(same,key=lambda j:deck[j].get("suit")!=c.get("suit"))
            hand[i],deck[j]=dict(c,**known,ability=dict(c["ability"],bonus=30)),dict(deck[j],**known)
    return dict(view,hand=hand,deck=deck)


def ratio(view,line,hands=2):
    view=judgeable(view,line)
    aims=aims_for(view,line)
    lo,hi=table(view,line,subsets(len(view["hand"])),aims)
    return float(bounded(ours(view,line,hands,aims=aims)[1],lo.max(),hi.max()))


def last_hand(obs):
    return dict(obs,current_round=dict(obs["current_round"],hands_left=1,discards_left=0))


def split(rows):
    """Shop states with their actions, clean first hands, and any mismatch in blind requirements."""
    shop,fights=[],[]
    bad,shown=Counter(),Counter()
    for _,_,o,actions,_ in rows:
        for key,field in (("j_ancient","ancient_card"),("j_idol","idol_card")):
            if key in S.live(o["jokers"]):
                shown[key,bool(o["current_round"].get(field))]+=1
        if o["phase"] in ("shop","pack_opening"):
            shop.append((o,actions.other))
        elif o["phase"]=="selecting_hand":
            b,cr=o["blind"],o["current_round"]
            if not b.get("disabled") and S.required(S.ante_of(o),b["key"])!=b["chips"]:
                bad[S.ante_of(o),b["key"],b["chips"]]+=1
            if (b["key"] in ("bl_small","bl_big") and not cr.get("hands_played") and not cr.get("discards_used")
                    and len(o["hand"])==8 and not any(c.get("face_down") or c.get("debuff") for c in o["hand"])):
                fights.append(o)
    assert not bad,f"blind requirement mismatch: {bad.most_common(5)}"
    print("owned Ancient/Idol states, by whether the view shows the target:",dict(shown))
    return shop,fights


def check_views(shop):
    stale=0
    for obs,_ in shop[::3]:
        cards=S.visible_deck(obs)[:16]
        raw,clean=_EvalContext(),_EvalContext()
        S.fill(dict(obs,phase="selecting_hand",blind=S.NEUTRAL,hand=cards),raw)
        S.fill(dict(S.neutral_view(obs),hand=cards),clean)
        stale+=any(raw.hand_played_this_round)
        assert not any(clean.hand_played_this_round),"previous round leaks into the neutral view"
    rng=random.Random(1)
    for obs,actions in shop[::10]:
        deck=[dict(c,remaining=not c.get("remaining")) for c in obs["deck"]]
        rng.shuffle(deck)
        for a,b in zip(S.evaluate(obs,actions),S.evaluate(dict(obs,deck=deck),actions)):
            assert np.array_equal(a,b),"deck order or draw state changes the features"
    obs=next(o for o,_ in shop if len(o["deck"])>=40)
    richer=dict(obs,deck=[dict(c,perma_bonus=(c.get("perma_bonus") or 0)+50) for c in obs["deck"]])
    assert S.evaluate(richer)[0][0]>S.evaluate(obs)[0][0],"permanent card bonuses in the deck are ignored"
    print(f"views: PASS, bit-identical under deck shuffles, stale marks cleared in {stale} states")


def check_sequences(view,jokers):
    """Identical pools make whole-blind totals exact multiples of one hand."""
    first=lambda k:jokers[k][0]
    plain=ours(view,[],3)
    assert np.isclose(plain[0],3*plain[1])
    assert np.isclose(ours(view,[],3,2)[0],3*plain[1])            # The Mouth repeats one type.
    assert plain[1]<=ours(view,[],3,1)[0]<3*plain[1]              # The Eye cannot.
    sharp=ours(view,[first("j_card_sharp")],3)
    assert np.isclose(sharp[0],7*sharp[1]),"Card Sharp must be X1, X3, X3"
    if jokers.get("j_acrobat"):
        line=[first("j_acrobat")]
        total,one=ours(view,line,3)
        assert np.isclose(total,5*one) and np.isclose(ours(view,line,1)[1],3*one)
    for copier in S.COPIERS:
        line=[first(copier),first("j_card_sharp"),first("j_raised_fist")]
        scores=[ours(view,list(p),3)[0] for p in permutations(line)]
        assert np.allclose(scores,scores[0]),"strength must not depend on the current joker order"
        assert scores[0]>ours(view,line[1:],3)[0]*1.5,"an owned copier must amplify the best target"
    print("sequences: PASS")


def judge(task):
    """One oracle case: (group, name, view, line, hands)."""
    group,name,view,line,hands=task
    try:
        return group,name,ratio(view,line,hands),None
    except (KeyError,ValueError) as error:
        return group,name,None,f"{name}: {error!r}"[:200]


def cost(shop):
    """CPU time, which does not depend on what else the machine is running."""
    out=[]
    for obs,actions in shop:
        t=time.thread_time()
        S.evaluate(obs,actions)
        out.append(1e3*(time.thread_time()-t))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    ap.add_argument("--lines",type=int,default=300)
    ap.add_argument("--pairs",type=int,default=6000)
    ap.add_argument("--triples",type=int,default=1500)
    ap.add_argument("--out",type=Path,default=Path("results/stage8_v24/score_lift_oracle.json"))
    args=ap.parse_args()
    rows,_=harvest(args)
    shop,fights=split(rows)
    jokers,editions=jokers_of(rows)
    missing=REQUIRED-jokers.keys()
    assert not missing,f"never seen, raise --games: {missing}"
    print(f"{len(shop)} shop states, {len(fights)} clean fights, {len(jokers)} joker keys, editions {sorted(editions)}")
    rng=random.Random(24)
    check_views(shop)
    check_sequences(fights[0],jokers)
    spent=cost(rng.sample(shop,min(1500,len(shop))))

    tasks=[]
    copier={k:jokers[k][0] for k in S.COPIERS}
    for key in sorted(jokers):
        for card in jokers[key]:
            view=rng.choice(fights)
            tasks.append(("case",key,view,[card],2))
            tasks.append(("case",key+"@last",last_hand(view),[card],1))
        if key not in S.COPIERS and CENTERS[key].get("blueprint_compat"):
            view=rng.choice(fights)
            tasks.append(("case",key+"+blueprint",view,[copier["j_blueprint"],card],2))
            tasks.append(("case",key+"+brainstorm",view,[card,copier["j_brainstorm"]],2))
    skipped=[]
    for combo in COMBOS:
        if any(not jokers.get(k) for k in combo):
            skipped.append(combo)
            continue
        for _ in range(12):
            tasks.append(("case","/".join(combo),rng.choice(fights),[jokers[k][0] for k in combo],2))
    owned=Counter(k for o in fights for k in S.live(o["jokers"]))
    print("owned share of WATCH jokers:",{k:f"{owned[k]/len(fights):.1%}" for k in sorted(WATCH)})
    real=[o for o in fights if 2<=len(o["jokers"])<=4 and not S.live(o["jokers"])&WATCH]
    for o in rng.sample(real,min(args.lines,len(real))):
        tasks.append(("real","/".join(sorted(S.live(o["jokers"]))),o,list(o["jokers"]),2))
    pool=sorted(jokers.keys()-WATCH)
    for group,size,count in (("pair",2,args.pairs),("triple",3,args.triples)):
        for _ in range(count):
            keys=rng.sample(pool,size)
            line=[dict(rng.choice(jokers[k]),edition=rng.choice([None,None,*editions.values()])) for k in keys]
            tasks.append((group,"/".join(sorted(keys)),rng.choice(fights),line,2))
    results=parallel(judge,tasks,args.procs)

    failed=[(r,t) for (*_,r,_),t in zip(results,tasks) if r is not None and not LOW<=r<=HIGH]
    (CACHE/"failed_lines.pkl").write_bytes(pickle.dumps(failed))
    rejected=[e for *_,e in results if e]
    report,groups={},defaultdict(list)
    for group,name,r,error in results:
        if error:
            continue
        if group=="case":
            lo,hi=report.get(name,(np.inf,0.))
            report[name]=min(lo,r),max(hi,r)
        else:
            groups[group].append((r,name))
    off={k:v for k,v in report.items() if v[0]<LOW or v[1]>HIGH}
    watched=lambda name:any(k in WATCH for k in name.replace("@last","").replace("+","/").split("/"))
    for title,part in (("WATCH",{k:v for k,v in off.items() if watched(k)}),
                       ("FAIL",{k:v for k,v in off.items() if not watched(k)})):
        for k,(lo,hi) in sorted(part.items(),key=lambda kv:kv[1][0]):
            print(f"{title:5s} {k:45s} ours/engine {lo:.3f}..{hi:.3f}")
    print(f"checked {len(report)} cases, skipped combos {skipped}, rejected {rejected[:5]}")
    good=[]
    for group,part in groups.items():
        x=np.array([r for r,_ in part])
        wrong=[(r,n) for r,n in part if not LOW<=r<=HIGH]
        blame=Counter(k for _,n in wrong for k in n.split("/"))
        q=np.quantile(x,(.001,.01,.5,.99,.999))
        print(f"{group} n={len(x)} outside 3%: {len(wrong)} ({len(wrong)/len(x):.2%}), "
              f"p0.1/p1/p50/p99/p99.9 {np.round(q,3)}, blame {blame.most_common(8)}")
        for r,n in sorted(wrong,key=lambda v:-abs(np.log(max(v[0],1e-9))))[:6]:
            print(f"   {r:.3f} {n}")
        good.append(len(wrong)<=.005*len(x))
    print(f"speed mean={np.mean(spent):.3f} ms p95={np.quantile(spent,.95):.3f} ms")
    args.out.write_text(json.dumps(dict(report=report,rejected=rejected,
        outside={g:sorted(v for v in p if not LOW<=v[0]<=HIGH) for g,p in groups.items()},
        unseen=sorted(k for k in CENTERS if k.startswith("j_") and k not in jokers)),indent=1),encoding="utf-8")
    problems=[k for k in off if not watched(k)]
    assert not problems,f"{len(problems)} mis-scored cases, see {args.out}"
    assert not rejected,"the engine or the packer rejected some lines"
    assert all(good),"more than 0.5% of random or real lines are off by over 3%"
    assert np.mean(spent)<2
    print("PASS")


if __name__=="__main__":
    main()
