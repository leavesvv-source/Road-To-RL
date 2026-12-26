"""Zenith-3 only. Replay actual tapes, train on public decisions, never add the label."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

if __name__=="__main__" or not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k,"1")

import numpy as np
import torch
from jackdaw.core.game import Game
from stage2.control import BACK, STAKE, FREE_ACTION_KINDS, raw_legal_actions, is_win_state
from stage5.actions import perm_to_swaps
from stage7.combat import capture_public_joker_keys
from stage8_v231.features import (FEATURE_KEYS, P_DIM, build_decision_v231, plan_options, mechanism)
from stage8_v231.native import bits
from stage8_v231.model import BalatroV231Actor, collate_ragged_v231, two_level_logp, two_level_greedy
from stage8_v231.plan import Positions, MAX_FREE, public_obs, execute, TARGETED, forced_indices

DEFAULT_TAPES=Path(__file__).resolve().parents[1]/"data/blue-8/tapes.jsonl.gz"
BUCKETS=("PlayHand","Discard","CombatTarot","PackTarot","SellCard","Shop","BlindRound","p_head","p_non_id")


def bucket(phase,act):
    k=act[0]
    if k in ("PlayHand","Discard","SellCard"):
        return k
    if k in TARGETED or k=="DirectedDeath":
        if phase=="selecting_hand":
            return "CombatTarot"
        if phase=="pack_opening" and (k=="DirectedDeath" or len(act)>2 and act[2]):
            return "PackTarot"
    return "BlindRound" if phase in ("blind_select","round_eval") else "Shop"


def augment(obs,raw,act,perm,rng):
    """Randomize the initial order. Both the scramble and recovery must be feasible."""
    js=obs["jokers"]
    if len(js)<2 or any(j.get("face_down") or (j.get("stickers") or {}).get("pinned") for j in js):
        return obs,raw,act,perm
    legal={a[1] for a in raw if a[0]=="SwapJokersLeft"}
    if not legal:
        return obs,raw,act,perm
    for _ in range(5):
        order=list(range(len(js)))
        rng.shuffle(order)
        inv=Positions((),tuple(order)).inverse()
        target=tuple(inv.joker_new_to_old[t] for t in perm)
        moves=perm_to_swaps(order)
        restore=perm_to_swaps(target)
        if moves and max(len(moves),len(restore))<=MAX_FREE and all(i in legal for _,i in moves+restore):
            if act[:2]==["SellCard","jokers"]:
                act=inv.map(act)
            return dict(obs,jokers=[js[i] for i in order]),[inv.map(a) if a[0]=="SellCard" else a for a in raw],act,target
    return obs,raw,act,perm


def _audit_claims(game,obs,pack,stats):
    battle=pack["_battle"]
    if not battle:
        return
    for row,indices in battle.proofs.items():
        for i in indices:
            p=battle.plan(row,i)
            assert p.certified_lethal and p.engine_lower_bound>=battle.meter.needed
            clone=game.clone()
            execute(clone,[],obs,["PlayHand",list(p.subset)],p)
            stats["claims_checked"]+=1
            stats["false_certified_lethal"]+=int(clone.phase.value!="round_eval")


def extract_one(rec,prob=0.,seed=17,check=False):
    g=Game.new(BACK,STAKE,rec["seed"])
    rng=random.Random(str(seed)+rec["seed"])
    samples,stats=[],Counter()
    cleared=0
    boss=[]
    tape=rec["tape"]
    carry=None
    pos=0
    while pos<len(tape) and g.phase.value!="game_over" and not is_win_state(g.phase.value,int(g.ante),bool(g.won)):
        obs=public_obs(g.player_view(11))
        raw=raw_legal_actions(g)
        phase=obs["phase"]
        ante=int(g.ante)
        bod=obs["game"]["blind_on_deck"]
        if phase=="blind_select" and bod=="Boss":
            boss=capture_public_joker_keys(obs)
        start=pos
        while pos<len(tape) and tape[pos][0] in FREE_ACTION_KINDS:
            pos+=1
        moves=tape[start:pos]
        if pos==len(tape):
            for m in moves:
                g.step(m)
            break
        mv=tape[pos]
        pos+=1
        # A public sort can contain indistinguishable ties. Rebase the hand at
        # the final sort, retaining every joker swap from before that sort.
        sort=max((i for i,m in enumerate(moves) if m[0]=="SortHand"),default=-1)
        if sort>=0:
            trial=g.clone()
            for m in moves[:sort+1]:
                trial.step(m)
            obs=dict(obs,hand=public_obs(trial.player_view(11))["hand"])
            raw=raw_legal_actions(trial)
            fold=[m for m in moves[:sort+1] if m[0].startswith("SwapJokers")]+moves[sort+1:]
        else:
            fold=moves
        mapping=Positions.fold(len(obs.get("hand") or ()),len(obs["jokers"]),fold)
        act=mapping.normalize(obs,mv)
        perm=mapping.joker_new_to_old
        if act[0] in TARGETED and len(act)>2 and act[2]:
            act=[*act[:2],sorted(set(act[2])|set(forced_indices(obs["hand"])))]
        # Carry deferred setup through e.g. a shop purchase or a discard.
        # Track positions only while the public lineup remains identifiable.
        if carry:
            prior,order=carry
            js=obs["jokers"]
            if ([j.get("key") for j in js[:len(prior)]]==prior and
                    not any(j.get("face_down") or (j.get("stickers") or {}).get("pinned") for j in js)):
                order=order+tuple(range(len(order),len(js)))
                trans=Positions((),order)
                obs=dict(obs,jokers=[js[t] for t in trans.inverse().joker_new_to_old])
                if act[0]=="SellCard":
                    act=trans.map(act)
                raw=[trans.map(a) if a[0]=="SellCard" else a for a in raw]
                perm=tuple(order[t] for t in perm)
        carry=None
        if (perm!=tuple(range(len(perm))) and not any(j.get("face_down") for j in obs["jokers"])
            and (act[0] not in ("SelectBlind","PlayHand","Discard","NextRound","OpenBooster")
                 or mechanism(obs,perm,act[0])==mechanism(obs,tuple(range(len(perm))),act[0]))):
            carry=([obs["jokers"][i].get("key") for i in perm],perm)
        orig=obs
        if prob and rng.random()<prob:
            obs,raw,act,perm=augment(obs,raw,act,perm,rng)
            stats["augmented"]+=int(orig is not obs)
        _,pack=build_decision_v231(obs,raw,pre_boss_jokers=boss,max_ante_cleared=cleared,
                                   audit=True,game=g if check else None)
        if check and obs is orig and sort<0 and not moves and obs["jokers"]==g.player_view(11)["jokers"]:
            _audit_claims(g,obs,pack,stats)
        cat=bucket(phase,act)
        stats[cat+"_total"]+=1
        stats["decisions"]+=1
        try:
            a=pack["actions"].index(act)
        except ValueError:
            a=-1
        if a<0:
            structural=False
            if pack["safety_masked"]:
                masks,disc,opts=pack["structural"]
                if act[0] in ("PlayHand","Discard"):
                    structural=(disc or act[0]=="PlayHand") and bits(act[1]) in masks
                else:
                    structural=act in opts
            if structural:
                stats["safety_excluded"]+=1
                stats[cat+"_covered"]+=1
                stats[cat+"_safety"]+=1
            else:
                stats["missing_"+act[0]]+=1
        else:
            stats[cat+"_covered"]+=1
            plans,nums=plan_options(pack,a)
            target=mechanism(obs,perm,act[0])
            matches=np.array([mechanism(obs,p.joker_perm,act[0])==target for p in plans],bool)
            strategic=act[0] in ("PlayHand","Discard","SelectBlind","OpenBooster","NextRound")
            changed=target!=mechanism(obs,tuple(range(len(perm))),act[0])
            if strategic and target and (len(plans)>1 or changed):
                for k in (["p_head","p_non_id"] if changed else ["p_head"]):
                    stats[k+"_total"]+=1
                    stats[k+"_covered"]+=int(matches.any())
            if len(pack["actions"])>1 or len(plans)>1:
                slim={k:pack[k] for k in FEATURE_KEYS}
                samples.append((slim,a,nums,matches))
        for m in moves:
            g.step(m)
        g.step(mv)
        if phase=="selecting_hand" and g.phase.value=="round_eval" and bod=="Boss":
            cleared=max(cleared,min(8,ante))
    assert not rec.get("final_state_hash") or rec["final_state_hash"]==g.state_hash(),rec["seed"]
    stats["games"]+=1
    return samples,stats


def report(stats):
    cov={}
    for k in BUCKETS:
        n=stats[k+"_total"]
        hit=stats[k+"_covered"]
        cov[k]={"hits":hit,"n":n,"rate":hit/n if n else None,"excluded":stats[k+"_safety"]}
    cov.update(games=stats["games"],decisions=stats["decisions"],augmented=stats["augmented"],
               claims_checked=stats["claims_checked"],false_certified_lethal=stats["false_certified_lethal"],
               safety_exclusion_rate=stats["safety_excluded"]/max(1,stats["decisions"]),
               missing={k:v for k,v in stats.items() if k.startswith("missing_")})
    return cov


def records(path=DEFAULT_TAPES,limit=500):
    from itertools import islice
    with gzip.open(path,"rt") as f:
        return [json.loads(row) for row in islice(f,limit)]


def _extract(args):
    rec,split,prob,seed,check=args
    train=split=="train"
    data,stats=extract_one(rec,prob if train else 0.,seed,check)
    if train:
        return split,data,stats,[],Counter()
    shuffled,extra=extract_one(rec,1.,seed+1)
    return split,data,stats,shuffled,extra


def dataset(tapes,workers=1,seed=17,prob=.30,check=False):
    seeds=sorted({r["seed"] for r in tapes})
    random.Random(seed).shuffle(seeds)
    val=set(seeds[:max(1,len(seeds)//10)])
    jobs=[(r,"val" if r["seed"] in val else "train",prob,seed,check) for r in tapes]
    sets={k:[] for k in ("train","val","shuffled")}
    stats={k:Counter() for k in sets}
    def collect(it):
        for i,(split,rows,st,extra,add) in enumerate(it):
            sets[split].extend(rows)
            sets["shuffled"].extend(extra)
            stats[split].update(st)
            stats["shuffled"].update(add)
            if (i+1)%25==0:
                print(f"extracted {i+1}/{len(jobs)} games",flush=True)
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as executor:
            collect(executor.map(_extract,jobs))
    else:
        collect(map(_extract,jobs))
    total=stats["train"]+stats["val"]
    summary={k:report(st) for k,st in stats.items()}
    summary["all"]=report(total)
    return sets,summary


def batches(rows,batch_size,max_rows):
    batch=[]
    count=0
    for sample in rows:
        n=len(sample[0]["c_kind"])
        if batch and (count+n>max_rows or len(batch)==batch_size):
            yield batch
            batch,count=[],0
        batch.append(sample)
        count+=n
    if batch:
        yield batch


def run_epoch(actor,rows,device,batch_size=256,opt=None,max_rows=120000):
    train=opt is not None
    actor.train(train)
    totals=torch.zeros(7,device=device,dtype=torch.float64)
    for chunk in batches(rows,batch_size,max_rows):
        feats,labels,plans,hits=zip(*chunk)
        b=collate_ragged_v231(feats,device)
        n=len(chunk)
        target=torch.as_tensor(labels,device=device)+b["ptr"][:-1]
        valid=[i for i,match in enumerate(hits) if len(match)>1 and match.any()]
        if train:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            z,cls,emb=actor(b)
            args=b["c_grp"],b["g_state"],b["g_n"]
            lp=two_level_logp(z,*args,1.,n)
            loss=-lp[target].mean()
            ploss=z.new_zeros(())
            ptop=z.new_zeros(())
            if valid:
                shape=(len(valid),max(len(plans[i]) for i in valid))
                p=np.zeros((*shape,P_DIM),np.float32)
                mask=np.zeros(shape,bool)
                correct=np.zeros(shape,bool)
                for j,i in enumerate(valid):
                    l=len(plans[i])
                    p[j,:l],mask[j,:l],correct[j,:l]=plans[i],True,hits[i]
                ids=torch.tensor(valid,device=device)
                correct=torch.as_tensor(correct,device=device)
                logits=actor.score_plans(cls[ids],emb[target[ids]],torch.as_tensor(p,device=device),
                                         torch.as_tensor(mask,device=device))
                ploss=(logits.logsumexp(1)-logits.masked_fill(~correct,-torch.inf).logsumexp(1)).mean()
                ptop=correct.gather(1,logits.argmax(1,keepdim=True)).sum()
            if train:
                (loss+0.25*ploss).backward()
                nnorm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
                opt.step()
        with torch.no_grad():
            pred=two_level_greedy(z,*args,n)
            totals[0]+=loss*n
            totals[1]+=(pred==target).sum()
            totals[2]+=n
            totals[3]+=ploss*len(valid)
            totals[4]+=ptop
            totals[5]+=len(valid)
            if train:
                totals[6]+=nnorm
    nll,acc,n,pnll,pacc,np_,norm=totals.tolist()
    if not n or not math.isfinite(nll+pnll+norm):
        raise RuntimeError(f"empty or nonfinite BC metrics: {totals}")
    return dict(nll=nll/n,top1=acc/n,n=int(n),p_nll=pnll/max(np_,1),
                p_top1=pacc/max(np_,1),p_n=int(np_))


def train(tapes,out,*,workers=1,device="cpu",epochs=12,batch_size=256,lr=5e-4,
          seed=17,augment_prob=.3,check=False,max_rows=120000):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.mha.set_fastpath_enabled(False)
    if str(device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    rng=random.Random(seed)
    start=time.monotonic()
    sets,coverage=dataset(tapes,workers,seed,augment_prob,check)
    out=Path(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.with_suffix(".coverage.json").write_text(json.dumps(coverage,indent=2))
    print("coverage",json.dumps(coverage["all"]),flush=True)
    if coverage["all"]["false_certified_lethal"]:
        raise RuntimeError("failed real lethal audit")
    if coverage["all"]["safety_exclusion_rate"]>.02:
        print("WARNING safety exclusions exceed 2%",flush=True)
    actor=BalatroV231Actor().to(device)
    opt=torch.optim.AdamW(actor.parameters(),lr=lr,weight_decay=.01,fused=str(device).startswith("cuda"))
    best=float("inf")
    for epoch in range(1,epochs+1):
        rng.shuffle(sets["train"])
        metrics={k:run_epoch(actor,s,device,batch_size,opt if k=="train" else None,max_rows)
                 for k,s in sets.items()}
        print(epoch,round(time.monotonic()-start,2),json.dumps(metrics),flush=True)
        if metrics["val"]["nll"]<best:
            best=metrics["val"]["nll"]
            tmp=out.with_suffix(".tmp")
            torch.save(dict(version="v231_actor_bc",actor_state=actor.state_dict(),epoch=epoch,
                            metrics=metrics,coverage=coverage,seed=seed,augment_prob=augment_prob),tmp)
            tmp.replace(out)
    return coverage,metrics


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tapes",type=Path,default=DEFAULT_TAPES)
    ap.add_argument("--max-tapes",type=int,default=500)
    ap.add_argument("--out",type=Path,default=Path("results/stage8_v231/v231_actor_bc.pt"))
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--batch",type=int,default=256)
    ap.add_argument("--max-rows",type=int,default=120000)
    ap.add_argument("--lr",type=float,default=5e-4)
    ap.add_argument("--epochs",type=int,default=12)
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--augment-prob",type=float,default=.30)
    ap.add_argument("--check",action="store_true",help="Counterfactual execution of certified plans on game clones")
    args=ap.parse_args()
    train(records(args.tapes,args.max_tapes),args.out,workers=args.workers,device=args.device,
          epochs=args.epochs,batch_size=args.batch,lr=args.lr,seed=args.seed,
          augment_prob=args.augment_prob,check=args.check,max_rows=args.max_rows)


if __name__=="__main__":
    main()
