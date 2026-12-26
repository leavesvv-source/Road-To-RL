"""Replays finished tapes: does polish reach the attainable score on the real engine?"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time
import numpy as np
from jackdaw.core.game import Game
from stage2.control import BACK, STAKE, raw_legal_actions
from stage8_v231.features import build_decision_v231
from stage8_v231.plan import PlanResult, Positions, execute, public_obs
from stage8_v24 import fast_plan, score_lift as S
from stage8_v24.clear_after import MAX_HAND, clear_chance
from stage8_v24.harvest import parallel
from stage8_v24.polish import polish
from stage8_v24.test_score_lift import WATCH, is_noisy


def usable(o):
    return (len(o["hand"])<=MAX_HAND and not any(c.get("face_down") for c in [*o["hand"],*o["jokers"]])
        and not S.live(o["jokers"])&(WATCH-{"j_loyalty_card"}) and not is_noisy(o,o["jokers"])
        and o["blind"]["key"] not in ("bl_final_heart","bl_hook"))


def total(game):
    return (game.player_view(1).get("last_score") or {}).get("total")


def replay(task):
    """(ante, needed, attainable, played, polished, ms, changed, hands left, jokers) per judged play."""
    seed,tape=task
    fast_plan.install()
    game,out,at=Game.new(BACK,STAKE,seed),[],0
    while at<len(tape):
        end=at
        while tape[end][0].startswith("Swap"):
            end+=1
        if tape[end][0]!="PlayHand":
            for move in tape[at:end+1]:
                game.step(move)
            at=end+1
            continue
        o=public_obs(game.player_view(1))
        if usable(o):
            pos=Positions.fold(len(o["hand"]),len(o["jokers"]),tape[at:end])
            sub=tuple(sorted(pos.hand_new_to_old[i] for i in tape[end][1]))
            pack=build_decision_v231(o,raw_legal_actions(game),pre_boss_jokers=[],max_ante_cleared=0,audit=True)[1]
            jokers=tuple((m[0],m[1]) for m in tape[at:end] if m[0].startswith("SwapJ"))
            plan=PlanResult(pos.joker_new_to_old,jokers,tuple(m[1] for m in tape[at:end] if m[0]=="SwapHandLeft"),subset=sub)
            best=float(clear_chance(o,[sum(1<<i for i in sub)],[True])[0,2])
            t=time.thread_time()
            new=polish(pack["_battle"],plan,best,10)
            ms=1e3*(time.thread_time()-t)
            trial=game.clone()
            execute(trial,[],o,["PlayHand",list(sub)],new)
            better=total(trial)
        else:
            better=None
        for move in tape[at:end+1]:
            game.step(move)
        at=end+1
        if better is not None and total(game) is not None:
            out.append((int(o["game"]["ante"]),o["blind"]["chips"]-(o["game"].get("chips") or 0),best,total(game),
                        better,ms,new is not plan,o["current_round"]["hands_left"],"/".join(sorted(S.live(o["jokers"])))))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path("results/stage8_v24/critic_data"))
    ap.add_argument("--games",type=int,default=400)
    ap.add_argument("--procs",type=int,default=4)
    args=ap.parse_args()
    tapes={}
    for path in sorted(args.data.glob("part_*.tapes.json.gz")):
        if len(tapes)<args.games:
            tapes.update(json.load(gzip.open(path,"rt")))
    rows=[r for part in parallel(replay,list(tapes.items())[:args.games],args.procs) for r in part]
    ante,need,best,old,new,ms,changed,hands=(np.array(x,float) for x in list(zip(*rows))[:8])
    scale=np.maximum(1,np.floor(best+1e-6))
    # Clearing plays keep the policy's order, and a hand that The Eye bans scores zero in any order.
    open_=(old<need)&(best>=1)
    late=open_&(ante>=5)
    for name,x in (("played",old/scale),("polished",new/scale)):
        print(f"{name}: below 97% of attainable: {np.mean(x[open_]<.97):.2%} of plays, from ante 5 {np.mean(x[late]<.97):.2%}, "
              f"mean {np.minimum(1,x[open_]).mean():.4f}, from ante 5 {np.minimum(1,x[late]).mean():.4f}")
    kill=lambda x:x>=need
    print(f"{len(rows)} plays, {int(changed.sum())} rearranged. Clears gained {int((kill(new)&~kill(old)).sum())}, "
          f"lost {int((~kill(new)&kill(old)).sum())}, gained on the last hand {int((kill(new)&~kill(old)&(hands==1)).sum())}")
    left=Counter(k for r,x,o in zip(rows,new/scale,open_) if o and x<.97 for k in r[-1].split("/"))
    print("still short:",left.most_common(8))
    worse=np.mean(new<old*.999)
    print(f"worse than before: {worse:.3%}, cost mean {ms.mean():.2f} ms per play, p99 {np.quantile(ms,.99):.1f}")
    assert worse<.002 and not (~kill(new)&kill(old)).any()
    assert np.mean((new/scale)[open_]<.97)<.005
    print("PASS")


if __name__=="__main__":
    main()
