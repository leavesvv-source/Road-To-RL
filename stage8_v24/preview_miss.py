"""How often does ranking plays by the native score miss the engine's best play?

Uses the stage3 scorer, which shares _pack_context with V2.3.1, in the current joker and hand order.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tempfile
import numpy as np
from stage3.fast_tactics import estimate_play_score_fast
from stage8.hand_order import _shadow
from stage8_v231 import make_v23_seeds
from stage8_v231.eval import evaluate as play
from stage8_v231.rollout import configure, load_actor, temp_args, temperatures
from stage8_v24 import score_lift as S
from stage8_v24.collect import tap
from stage8_v24.test_score_lift import subsets

TOPS=(1,4,8,11,16,24,48)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--games",type=int,default=64)
    ap.add_argument("--boards",type=int,default=1000)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--out",type=Path,default=Path("results/stage8_v24/preview_miss.json"))
    temp_args(ap)
    args=ap.parse_args()
    configure(True)
    boards=[]
    def keep(ep,p):
        o=p["_obs"]
        if p["phase"]=="combat" and len(o["hand"])<=9 and not any(c.get("face_down") for c in o["hand"]):
            boards.append(o)
    with tempfile.TemporaryDirectory() as tmp, tap(keep):
        play(load_actor(args.ckpt,args.device),make_v23_seeds("S8V24MISS",args.games),Path(tmp)/"x",0,16,
             temperatures(args),greedy=True,verify=False)
    boards=random.Random(24).sample(boards,min(args.boards,len(boards)))
    kept={n:[] for n in TOPS}
    seen,missed=Counter(),Counter()
    for obs in boards:
        forced={i for i,c in enumerate(obs["hand"]) if c.get("forced")}
        psychic=(obs["blind"].get("key")=="bl_psychic" and not obs["blind"].get("disabled"))
        subs=[s for s in subsets(len(obs["hand"])) if forced.issubset(s) and (not psychic or len(s)==5)]
        if not subs:
            continue
        rows=[estimate_play_score_fast(obs,s) for s in subs]
        order=np.argsort([0. if r[3] else -r[0] for r in rows],kind="stable")
        game=_shadow(obs)
        truth=np.array([float(game.preview_play(list(s),rolls="low").total) for s in subs])
        if truth.max()<=0:
            continue
        for n in TOPS:
            kept[n].append(truth[order[:n]].max()/truth.max())
        keys=S.live(obs["jokers"])
        seen.update(keys)
        if kept[11][-1]<.99:
            missed.update(keys)
    report={n:dict(miss=float(np.mean(np.array(v)<.99)),mean_kept=float(np.mean(v)),
                   p01_kept=float(np.quantile(v,.01))) for n,v in kept.items()}
    for n,r in report.items():
        print(f"top {n:2d}: miss {r['miss']:.2%}, mean score kept {r['mean_kept']:.4f}, p01 {r['p01_kept']:.3f}")
    blame=sorted(((missed[k]/seen[k],seen[k],k) for k in missed if seen[k]>=10),reverse=True)[:15]
    for rate,n,key in blame:
        print(f"  {key:25s} miss rate at top 11: {rate:.1%} of {n} boards")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(boards=len(kept[1]),top=report,blame=blame),indent=1),encoding="utf-8")


if __name__=="__main__":
    main()
