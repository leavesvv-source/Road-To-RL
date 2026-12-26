"""Shop search. Each likely action is tried on games rebuilt from the public view with new seeds.

--depth action  values the state right after the action (S1a),
--depth shop    lets the greedy policy finish the shop first (S1b),
--depth blind   also plays the next blind (S1c).

The live game is never cloned and its seed is never read: `rebuild` gets the public view and nothing else, and
its seeds are hashes of that view. The policy's own choice stands unless another one is clearly better.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.multiprocessing as mp
from jackdaw.core.game import Game
from stage8.hand_order import public_obs
from stage8_v231 import make_v23_seeds
from stage8_v231.eval import save_json, summary
from stage8_v231.features import resolve_action
from stage8_v231.model import collate_ragged_v231, collate_state_v231, two_level_greedy, two_level_logp
from stage8_v231.rollout import configure, plan_logp
from stage8_v24 import fast_plan
from stage8_v24.model_v24 import load_critic, load_v24
from stage8_v24.rollout import infer, power_of
from stage8_v24.transport import (ANTE_REWARDS, C_COLS, MAX_PLANS, PHASE_TO_GROUP, S_COLS, Episode, plan_table)

# "search" is for choosing settings. The gates only confirm a setting that is already fixed.
SETS={"search":("S8V24SEARCH",20000),"gate":("S8GATE",2000),"gate2":("S8GATE2",5000)}
KEEP=("format","phase","game","blind","blinds","current_round","hands","deck","deck_size","discard_size",
      "vouchers","tags","consumable_usage")
SHOPPING=("shop","pack_opening")
ONE=(1.,1.,1.)


def rebuild(o,samples):
    """`samples` guesses at the hidden rest of a public shop state. None if something shown is face down."""
    o=public_obs(o)
    assert o["phase"]=="shop"
    zones=[*(o.get(k) or [] for k in ("jokers","hand","consumables","play")),*o["shop"].values()]
    if any(c.get("face_down") for z in zones if isinstance(z,list) for c in z):
        return None
    label=itertools.count(1)
    def clean(cards):  # Card ids of the live game depend on its seed.
        return [dict(c,id=next(label)) for c in cards or ()]
    view={k:o[k] for k in KEEP}
    view["run"]={k:o["run"][k] for k in ("back","challenge","stake","win_ante","won")}
    view.update({k:clean(o.get(k)) for k in ("jokers","hand","consumables","play")})
    view.update(shop={k:clean(o["shop"][k]) for k in ("jokers","boosters","vouchers")},
                pack=None,last_play=None,last_score=None)
    key=hashlib.sha256(json.dumps(view,sort_keys=True).encode()).hexdigest()[:24]
    return [Game.from_player_view(view,seed=f"{key}{k}") for k in range(samples)]


def streams(g):
    return g.to_dict()["rng"]["streams"]


class Branch(Episode):
    """A rebuilt game that takes one action and may then be played on by the policy."""
    def __init__(self,game,root,act,plan):
        self.seed,self.polish,self.vk,self.g=root.seed+"/branch",root.polish,1,game
        self.stats,self.tape,self.decisions=Counter(),[],1
        self.cleared,self.memory=root.cleared,root.memory
        self.a4,self.missed,self.boundaries=0,False,0
        self.start,self.obs=root.cleared,root.obs
        self.apply(act,plan)
        self.advance()

    def done(self,depth):
        if self.pack is None or depth=="action":
            return True
        if self.pack["phase"] in SHOPPING:
            return depth=="blind" and self.stats["blinds"]>0
        return depth=="shop" or self.stats["blinds"]>0

    def earned(self):
        return sum(ANTE_REWARDS[self.start:self.cleared])


def view_of(ep):
    """What Slot.view gives the policy, without the shared memory."""
    p=ep.pack
    ptr,feat=plan_table(p)
    return {**{k:np.asarray(p[k],dt) for cols in (S_COLS,C_COLS) for k,(dt,*_) in cols.items()},
            "p_ptr":ptr,"p_feat":feat,"g_n":np.asarray(p["g_n"],np.int32),
            "hand_tok_idx":np.asarray(p["hand_tok_idx"],np.int16),"max_ante_cleared":ep.cleared}


class Searcher:
    def __init__(self,actor,critic,depth,samples,width,margin,beta,sure,dry=False,limit=192):
        self.actor,self.critic,self.device=actor,critic,next(actor.parameters()).device
        self.depth,self.samples,self.width,self.margin,self.beta,self.sure,self.dry,self.limit=(
            depth,samples,width,margin,beta,sure,dry,limit)

    def play(self,eps):
        """Greedy (action, plan) of the policy for each game."""
        out=[]
        for i in range(0,len(eps),self.limit):
            part=eps[i:i+self.limit]
            phase=np.array([PHASE_TO_GROUP[e.pack["phase"]] for e in part])
            out.extend(infer(self.actor,[view_of(e) for e in part],phase,ONE,np.zeros((len(part),2)),True)[0].tolist())
        return out

    @torch.no_grad()
    def options(self,eps):
        """Per game: the likeliest actions as (action, plan, log-probability), the greedy one first."""
        views=[view_of(e) for e in eps]
        n=len(views)
        b=collate_ragged_v231(views)
        b["c_extra"]=torch.from_numpy(np.concatenate([v["c_extra"] for v in views]))
        b={k:x.to(self.device) for k,x in b.items()}
        z,cls,emb=self.actor(b)
        lp=two_level_logp(z,b["c_grp"],b["g_state"],b["g_n"],1.,n)
        first=two_level_greedy(z,b["c_grp"],b["g_state"],b["g_n"],n).tolist()
        ptr=b["ptr"].tolist()
        picks=[]
        for s in range(n):
            row=lp[ptr[s]:ptr[s+1]]
            top=(row.topk(min(self.width,len(row))).indices+ptr[s]).tolist()
            for c in [first[s]]+[c for c in top if c!=first[s]][:self.width-1]:
                picks.append((s,c,c-ptr[s],float(lp[c])))
        state=torch.tensor([p[0] for p in picks],device=self.device)
        chosen=torch.tensor([p[1] for p in picks],device=self.device)
        table=[views[s]["p_ptr"][i] for s,_,i,_ in picks]
        plans=np.zeros((len(picks),MAX_PLANS,32),np.float32)
        mask=np.zeros((len(picks),MAX_PLANS),bool)
        for k,((s,*_),(at,m)) in enumerate(zip(picks,table)):
            plans[k,:m]=views[s]["p_feat"][at:at+m]
            plans[k,m:]=views[s]["p_feat"][at]
            mask[k,:m]=True
        c=dict(plans=torch.from_numpy(plans).to(self.device),pmask=torch.from_numpy(mask).to(self.device),
               temp=torch.ones(len(picks),device=self.device))
        best=plan_logp(self.actor,cls[state],emb[chosen],c).argmax(1).tolist()
        out=[[] for _ in eps]
        for (s,_,i,l),p in zip(picks,best):
            out[s].append((i,p,l))
        return out

    @torch.no_grad()
    def values(self,branches):
        out=np.array([b.earned() for b in branches],np.float64)
        live=[i for i,b in enumerate(branches) if b.pack is not None]
        for k in range(0,len(live),1024):
            ids=live[k:k+1024]
            views=[{**{c:branches[i].pack[c] for c in (*S_COLS,"hand_tok_idx","c_extra")},
                    "max_ante_cleared":branches[i].cleared} for i in ids]
            b=collate_state_v231(views,self.device)
            b["power"]=power_of(views).to(self.device)
            out[ids]+=self.critic(b)[0].double().cpu().numpy()
        return out

    def search(self,eps,greedy):
        """Improved choices, one per game. `greedy` holds the policy's own."""
        out=list(greedy)
        eps=[(i,e) for i,e in enumerate(eps) if e.pack["phase"]=="shop"]
        if not eps:
            return out
        jobs=[]
        for (i,e),opts in zip(eps,self.options([e for _,e in eps])):
            assert opts[0][:2]==tuple(greedy[i]),(opts[0],greedy[i])
            likely=sorted((math.exp(o[2]) for o in opts),reverse=True)
            if len(opts)<2 or likely[0]-likely[1]>=self.sure:
                continue
            guesses=rebuild(e.obs,self.samples)
            if guesses is None:
                e.stats["hidden"]+=1
                continue
            e.stats["searched"]+=1
            before=streams(guesses[0])
            rows=[]
            for a,p,_ in opts:
                act,plan=resolve_action(e.pack,a,p)
                row=[]
                for g in guesses:
                    row.append(Branch(g.clone(),e,act,plan))
                    if len(row)==1 and self.depth=="action" and streams(row[0].g)==before:
                        break  # Nothing random happened, so every sample is the same.
                rows.append(row)
            jobs.append((i,e,opts,rows))
        every=[b for *_,rows in jobs for row in rows for b in row]
        todo=[b for b in every if not b.done(self.depth)]
        while todo:
            for b,(a,p) in zip(todo,self.play(todo)):
                b.step(a,p)
            todo=[b for b in todo if not b.done(self.depth)]
        value=dict(zip(map(id,every),self.values(every))) if every else {}
        for i,e,opts,rows in jobs:
            e.stats["branches"]+=sum(map(len,rows))
            q=np.stack([np.broadcast_to([value[id(b)] for b in row],self.samples) for row in rows])
            gain=q-q[0]
            mean,err=gain.mean(1),gain.std(1,ddof=1)/math.sqrt(self.samples)
            ok=mean>self.margin*err+1e-9
            ok[0]=True
            score=np.where(ok,np.array([o[2] for o in opts])+self.beta*mean,-np.inf)
            k=int(score.argmax())
            if k:
                if not self.dry:
                    out[i]=opts[k][:2]
                e.stats["changed"]+=1
                e.stats["gain"]+=float(mean[k])
                name=lambda j:e.pack["actions"][opts[j][0]][0]
                e.stats[f"{name(0)}>{name(k)}"]+=1
        return out


def play_part(rank,cfg,seeds,out):
    torch.set_num_threads(1)
    configure(True)
    fast_plan.install()
    actor=load_v24(cfg.ckpt,cfg.device)
    critic=load_critic(torch.load(cfg.ckpt,map_location="cpu",weights_only=False)).to(cfg.device).eval()
    s=Searcher(actor,critic,cfg.depth,cfg.samples,cfg.width,cfg.margin,cfg.beta,cfg.sure,cfg.dry)
    todo=list(reversed(seeds[rank::cfg.workers]))
    games,rows,start=[],[],time.perf_counter()
    while games or todo:
        while todo and len(games)<cfg.envs:
            games.append(Episode(todo.pop(),polish=cfg.polish))
        choice=s.play(games)
        if cfg.depth!="none":
            choice=s.search(games,[tuple(c) for c in choice])
        for e,(a,p) in zip(games,choice):
            e.step(a,p)
            if e.pack is None:
                rows.append(e.result(True))
                if len(rows)%25==0:
                    print(f"[{rank}] {len(rows)} games, {sum(r['won'] for r in rows)} won, "
                          f"{(time.perf_counter()-start)/len(rows):.2f} s per game",flush=True)
        games=[e for e in games if e.pack is not None]
    tmp=out/f".part_{rank}.tmp"
    tmp.write_text(json.dumps(rows,default=lambda v:v.item()))
    os.replace(tmp,out/f"part_{rank}.json")


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--out-dir",type=Path,required=True)
    ap.add_argument("--seed-set",choices=sorted(SETS),default="search")
    ap.add_argument("--n-games",type=int,default=1000)
    ap.add_argument("--first",type=int,default=0)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--envs",type=int,default=16)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--polish",action="store_true")
    ap.add_argument("--depth",choices=("none","action","shop","blind"),required=True)
    ap.add_argument("--samples",type=int,default=8)
    ap.add_argument("--width",type=int,default=6,help="how many of the likeliest actions are tried")
    ap.add_argument("--sure",type=float,default=.6,help="no search if the top two probabilities differ by this")
    ap.add_argument("--margin",type=float,default=2.,help="standard errors a gain needs")
    ap.add_argument("--beta",type=float,default=10.,help="weight of a gain in value against log-probability")
    ap.add_argument("--dry",action="store_true",help="search and count, but keep the policy's choices")
    cfg=ap.parse_args()
    prefix,count=SETS[cfg.seed_set]
    assert 0<=cfg.first and cfg.first+cfg.n_games<=count and cfg.samples>=2
    seeds=make_v23_seeds(prefix,count)[cfg.first:cfg.first+cfg.n_games]
    cfg.out_dir.mkdir(parents=True,exist_ok=True)
    for old in cfg.out_dir.glob("part_*.json"):
        old.unlink()
    start=time.perf_counter()
    jobs=mp.start_processes(play_part,(cfg,seeds,cfg.out_dir),nprocs=cfg.workers,join=False,start_method="spawn")
    while not jobs.join():
        pass
    rows=[r for k in range(cfg.workers) for r in json.loads((cfg.out_dir/f"part_{k}.json").read_text())]
    rows.sort(key=lambda r:r["seed"])
    assert [r["seed"] for r in rows]==sorted(seeds) and all(r["verified"] for r in rows)
    total=Counter()
    for r in rows:
        total.update({k:v for k,v in r.items() if k in ("searched","changed","branches","gain","hidden") or ">" in k})
    result=dict(summary(rows,time.perf_counter()-start),search={k:str(v) for k,v in vars(cfg).items()},**total)
    save_json(cfg.out_dir/"games.json",rows)
    save_json(cfg.out_dir/"summary.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
