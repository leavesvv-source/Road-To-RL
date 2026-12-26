"""The shop search must stay fair, must not touch the live game, and must guess like the real game deals.

python -m stage8_v24.test_search --ckpt policy.pt [--data results/stage8_v24/critic_data]
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import time
import torch
import torch.multiprocessing as mp
from jackdaw.core.game import Game
from stage2.control import BACK, STAKE
from stage8.hand_order import public_obs
from stage8_v231 import make_v23_seeds
from stage8_v231.rollout import configure
from stage8_v24 import fast_plan
from stage8_v24.model_v24 import load_critic, load_v24
from stage8_v24.search import Searcher, rebuild
from stage8_v24.transport import Episode

RANDOM=("Reroll","OpenBooster")
STICKERS=("eternal","perishable","rental")


def dealt(before,after,act):
    """Countable facts about the cards that came out."""
    if act[0]=="Reroll":
        tag,cards=act[0],after["shop"]["jokers"]
    else:
        tag=before["shop"]["boosters"][act[1]]["key"].rsplit("_",1)[0]
        cards=(after.get("pack") or {}).get("cards") or []
    owned={c.get("key") for c in before["jokers"]}
    yield tag,"count",len(cards)
    yield tag,"dollars",after["game"]["dollars"]-before["game"]["dollars"]
    for c in cards:
        key=str(c.get("key"))
        yield tag,"key",key
        for k in ("cost","edition","seal"):
            yield tag,k,str(c.get(k))
        if key.startswith("j_"):
            yield tag,"stickers",tuple(k for k in STICKERS if (c.get("stickers") or {}).get(k))
            yield tag,"owned",key in owned


def replay_part(path):
    real,guess,n=Counter(),Counter(),0
    with gzip.open(path,"rt") as f:
        tapes=json.load(f)
    for seed,tape in tapes.items():
        g=Game.new(BACK,STAKE,seed)
        for act in tape:
            if act[0] not in RANDOM or g.phase.value!="shop":
                g.step(act)
                continue
            o=public_obs(g.player_view(1))
            g.step(act)
            copies=rebuild(o,2)
            if copies is None:
                continue
            n+=1
            other=copies[n%2]
            other.step(act)
            real.update(dealt(o,public_obs(g.player_view(1)),act))
            guess.update(dealt(o,public_obs(other.player_view(1)),act))
    return real,guess,n


def test_guesses_match_real_deals(cfg):
    """Same shops: what the real game dealt against what a rebuilt game deals."""
    with mp.get_context("spawn").Pool(cfg.procs) as pool:
        parts=pool.map(replay_part,[cfg.data/f"part_{k:04d}.tapes.json.gz" for k in range(cfg.parts)],chunksize=1)
    real,guess=(sum((p[i] for p in parts),Counter()) for i in range(2))
    groups={}
    for k in real.keys()|guess.keys():
        groups.setdefault(k[:2],[]).append(k)
    worst=0
    for name,keys in sorted(groups.items()):
        r,s=sum(real[k] for k in keys),sum(guess[k] for k in keys)
        assert r and s,name
        big=[k for k in keys if real[k]+guess[k]>=10]
        chi=sum((real[k]*math.sqrt(s/r)-guess[k]*math.sqrt(r/s))**2/(real[k]+guess[k]) for k in big)
        z=(chi-max(1,len(big)-1))/math.sqrt(2*max(1,len(big)-1))
        worst=max(worst,z)
        assert z<5,f"{name}: guesses differ from real deals, z={z:.1f}"
    print(f"  {sum(p[2] for p in parts)} deals, {len(groups)} distributions, worst z {worst:.1f}")


def test_rebuild_reads_only_the_view(cfg):
    """Equal public views give equal guesses, whatever the ids of the cards or the seed of the live game."""
    with gzip.open(cfg.data/"part_0000.tapes.json.gz","rt") as f:
        seed,tape=next((s,t) for s,t in json.load(f).items() if ["Reroll"] in t)
    live=Game.new(BACK,STAKE,seed)
    for act in tape[:tape.index(["Reroll"])]:
        live.step(act)
    o=public_obs(live.player_view(1))
    assert o["phase"]=="shop" and o["shop"]["jokers"]
    changed=json.loads(json.dumps(o))
    for zone in (changed["jokers"],changed["consumables"],*(changed["shop"][k] for k in ("jokers","boosters","vouchers"))):
        for c in zone:
            c["id"]=c["id"]*7+1
    before=live.state_hash()
    a,b=rebuild(o,3),rebuild(changed,3)
    assert [x.state_hash() for x in a]==[x.state_hash() for x in b]
    assert len({x.state_hash() for x in a})==3 and before not in {x.state_hash() for x in a}
    for x in a:
        x.step(["Reroll"])
    shelves={json.dumps([c["key"] for c in x.player_view(1)["shop"]["jokers"]]) for x in a}
    live.step(["Reroll"])
    print(f"  three guesses give {len(shelves)} different shelves")
    assert len(shelves)>1


def test_dry_search_changes_nothing(cfg):
    """A search that may not decide leaves whole games equal to those of the policy alone."""
    configure(True)
    fast_plan.install()
    actor=load_v24(cfg.ckpt,cfg.device)
    critic=load_critic(torch.load(cfg.ckpt,map_location="cpu",weights_only=False)).to(cfg.device).eval()
    seeds=make_v23_seeds("S8V24SEARCHTEST",cfg.games)
    ends=[]
    for depth in ("none","action","shop","blind"):
        s=Searcher(actor,critic,depth,3,3,2.,10.,.6,dry=True)
        games=[Episode(x,polish=True) for x in seeds]
        live=games
        while live:
            choice=s.play(live)
            if depth!="none":
                choice=s.search(live,[tuple(c) for c in choice])
            for e,c in zip(live,choice):
                e.step(*c)
            live=[e for e in live if e.pack is not None]
        ends.append([e.g.state_hash() for e in games])
        tried=sum(e.stats["searched"] for e in games)
        print(f"  depth {depth}: {tried} searches, {sum(e.stats['changed'] for e in games)} would change")
        assert (tried>0)==(depth!="none") and all(e.result(True)["verified"] for e in games)
    assert all(x==ends[0] for x in ends)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--data",type=Path,default=Path("results/stage8_v24/critic_data"))
    ap.add_argument("--parts",type=int,default=2,help="recorded files of 250 games each")
    ap.add_argument("--procs",type=int,default=2)
    ap.add_argument("--games",type=int,default=6)
    ap.add_argument("--device",default="cuda:0")
    cfg=ap.parse_args()
    for test in (test_rebuild_reads_only_the_view,test_guesses_match_real_deals,test_dry_search_changes_nothing):
        start=time.perf_counter()
        test(cfg)
        print(f"PASS {test.__name__} {time.perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
