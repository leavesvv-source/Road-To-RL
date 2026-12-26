"""Learn from the recorded games of Zenith-3, starting from a policy of the main run.

extract  replays tapes and stores every decision as the actor would see it. Observations are the public
         view only: a tape's seed is used to replay the game and is never part of the data.
fit      trains the actor on these decisions, at the temperatures it plays with.
score    agreement of any checkpoint with the held-out games, by phase and ante.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import time
import numpy as np
import torch
import torch.multiprocessing as mp
import stage8_v231.features as F
import stage8_v231.pretrain as P
from stage8_v23 import PHASE_TO_GROUP
from stage8_v231.model import collate_state_v231, two_level_greedy
from stage8_v231.rollout import action_logp, configure, plan_logp
from stage8_v24 import fast_plan
from stage8_v24.clear_after import features
from stage8_v24.model_v24 import BalatroV24Actor, fingerprint, load_v24, save_v24
from stage8_v24.rollout import CAND, ResidentBatch
from stage8_v24.transport import C_COLS, MAX_PLANS, S_COLS

T0=(.35,.50,.30)
TRACK=re.compile(r'"track": ?"([a-z]+)-(\d)"')
META=("ante","blind","dollars")
BLINDS={"Small":0,"Big":1,"Boss":2}


# ---- extraction ------------------------------------------------------------------------------------------------

def install():
    """Give the audited V2.3.1 tape reader the V2.4 side inputs and a few labels for the reports."""
    fast_plan.install()
    build=F.build_decision_v231
    def with_extra(obs,raw,**kw):
        forced,pack=build(obs,raw,**kw)
        pack["c_extra"]=features(obs,pack["actions"])[0]
        g=obs["game"]
        pack["_meta"]=(g["ante"],BLINDS[g["blind_on_deck"]],g["dollars"])
        return forced,pack
    P.build_decision_v231,P.plan_options=with_extra,F.plan_options
    P.FEATURE_KEYS=(*F.FEATURE_KEYS,"c_extra","_meta")


def small(x):
    """Half precision, but never silently out of range."""
    y=np.asarray(x,np.float32).astype(np.float16)
    assert np.isfinite(y).all()
    return y


def pack_rows(rows):
    """Decisions of several games as flat arrays."""
    feats,label,plans,hits,game=zip(*rows)
    out={k:np.concatenate([small(f[k]) if dt=="f4" else np.asarray(f[k],dt) for f in feats])
         for cols in (S_COLS,C_COLS) for k,(dt,*_) in cols.items() if k!="c_plan"}
    n=len(rows)
    out.update(n_s=np.array([len(f["s_type"]) for f in feats],np.int32),
               n_c=np.array([len(f["c_kind"]) for f in feats],np.int32),
               n_g=np.array([len(f["g_n"]) for f in feats],np.int32),
               n_h=np.array([len(f["hand_tok_idx"]) for f in feats],np.int32),
               g_n=np.concatenate([np.asarray(f["g_n"],np.int32) for f in feats]),
               hand_tok_idx=np.concatenate([np.asarray(f["hand_tok_idx"],np.int16) for f in feats]),
               max_ante_cleared=np.array([f["max_ante_cleared"] for f in feats],np.int32),
               phase=np.array([PHASE_TO_GROUP[f["phase"]] for f in feats],np.uint8),
               act=np.array(label,np.int32),game=np.array(game,np.int32),
               meta=np.array([f["_meta"] for f in feats],np.float32))
    # The plan loss needs a real choice and at least one plan that does what the teacher did.
    real=[len(h)>1 and bool(h.any()) for h in hits]
    out["n_p"]=np.array([len(h) if r else 0 for h,r in zip(hits,real)],np.int32)
    assert out["n_p"].max(initial=0)<=MAX_PLANS
    out["p_feat"]=np.concatenate([np.zeros((0,F.P_DIM),np.float16),*(small(p) for p,r in zip(plans,real) if r)])
    out["p_hit"]=np.concatenate([np.zeros(0,bool),*(h for h,r in zip(hits,real) if r)])
    assert len(out["act"])==n and (out["act"]<out["n_c"]).all()
    return out


def write_shard(path,arrays,note):
    raw=io.BytesIO()
    np.savez(raw,note=np.array(json.dumps(note)),**arrays)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(zstd.compress(raw.getbuffer(),level=3))
    os.replace(tmp,path)


def read_shard(path):
    with np.load(io.BytesIO(zstd.decompress(path.read_bytes())),allow_pickle=False) as z:
        out={k:z[k] for k in z.files}
    return out,json.loads(str(out.pop("note")))


def select(path,tracks):
    """The chosen tapes without the parts nobody needs."""
    out=[]
    with gzip.open(path,"rt") as f:
        for line in f:
            m=TRACK.search(line[:600])
            if m and f"{m[1]}-{m[2]}" in tracks:
                d=json.loads(line)
                out.append({k:d[k] for k in ("track","back","stake","seed","tape","final_state_hash","end_reason")})
    return out


def plan_shards(tapes,cfg):
    """Held-out games are blue-8 only and picked by a hash of the seed, so more tracks never move them."""
    key=lambda r:hashlib.sha256(f"hold:{r['seed']}".encode()).hexdigest()
    blue=sorted((r for r in tapes if r["track"]=="blue-8"),key=key)
    held={r["seed"] for r in blue[:cfg.hold]}
    train=sorted((r for r in tapes if r["seed"] not in held),key=key)
    random.Random(17).shuffle(train)
    cut=lambda rs,name:[(f"{name}_{i//cfg.shard:04d}",rs[i:i+cfg.shard]) for i in range(0,len(rs),cfg.shard)]
    return cut(blue[:cfg.hold],"val")+cut(train,"train")


def extract_worker(rank,cfg,jobs):
    torch.set_num_threads(1)
    install()
    for name,records in jobs[rank::cfg.procs]:
        path=cfg.out/f"{name}.npz.zst"
        if path.exists():
            continue
        start=time.perf_counter()
        rows,stats,games=[],Counter(),[]
        for i,rec in enumerate(records):
            P.BACK,P.STAKE=rec["back"],rec["stake"]
            got,st=P.extract_one(rec,cfg.shuffle if name.startswith("train") else 0.,17)
            rows.extend((*r,i) for r in got)
            stats.update(st)
            games.append((rec["track"],rec["end_reason"]=="won"))
        write_shard(path,pack_rows(rows),dict(games=games,stats=dict(stats)))
        print(f"[{rank}] {name} {len(records)} games {len(rows)} decisions {time.perf_counter()-start:.1f}s "
              f"{path.stat().st_size/1e6:.1f}MB missing "
              f"{ {k:v for k,v in stats.items() if k.startswith('missing_')} } safety {stats['safety_excluded']}",flush=True)


def extract(cfg):
    cfg.out.mkdir(parents=True,exist_ok=True)
    note=dict(tracks=sorted(cfg.tracks),hold=cfg.hold,shard=cfg.shard,shuffle=cfg.shuffle,limit=cfg.limit,
              files=fingerprint())
    source=cfg.out/"source.json"
    if source.exists() and json.loads(source.read_text())!=note:
        raise SystemExit(f"{cfg.out} holds data made with other settings or feature code, use a new --out")
    tapes=select(cfg.tapes,set(cfg.tracks))
    jobs=plan_shards(tapes,cfg)[:cfg.limit]
    print(f"{len(tapes)} games, {len(jobs)} shards",Counter(r["track"] for r in tapes).most_common(),flush=True)
    source.write_text(json.dumps(note,indent=1))
    mp.start_processes(extract_worker,(cfg,jobs),nprocs=cfg.procs,start_method="spawn")
    (cfg.out/"done").write_text(str(len(jobs)))


# ---- training --------------------------------------------------------------------------------------------------

def to_part(a,device):
    """One shard in the layout ResidentBatch keeps. Floats stay in half precision until they are gathered."""
    n=len(a["act"])
    ends={k:np.r_[0,a[k].cumsum()] for k in ("n_s","n_h","n_p")}
    feats=[{**{k:a[k][ends["n_s"][i]:ends["n_s"][i+1]] for k in S_COLS},
            "hand_tok_idx":a["hand_tok_idx"][ends["n_h"][i]:ends["n_h"][i+1]],
            "max_ante_cleared":int(a["max_ante_cleared"][i])} for i in range(n)]
    b=collate_state_v231(feats,"cpu")
    b["s_num"]=b["s_num"].half()
    first=np.r_[0,a["n_c"].cumsum()[:-1]]
    b["power"]=torch.zeros(n,1)  # An input of the critic only.
    for k in CAND:
        x=a[k]
        b[k]=torch.from_numpy(x if x.dtype in (np.float16,np.int64) else x.astype(np.int64))
    b["old_a"]=torch.zeros(len(a["c_kind"]),dtype=torch.uint8)
    b["g_n"]=torch.from_numpy(a["g_n"].astype(np.int64))
    plans=np.zeros((n,MAX_PLANS,F.P_DIM),np.float16)
    mask=np.zeros((n,MAX_PLANS),bool)
    hits=np.zeros((n,MAX_PLANS),bool)
    mask[:,0]=hits[:,0]=True  # One plan: log-probability zero, loss zero.
    for i in np.flatnonzero(a["n_p"]):
        s=slice(*ends["n_p"][i:i+2])
        m=a["n_p"][i]
        plans[i,:m],mask[i,:m],hits[i,:m]=a["p_feat"][s],True,a["p_hit"][s]
    phase=torch.from_numpy(a["phase"].astype(np.int64))
    b.update(phase=phase,temp=torch.tensor(T0)[phase],plans=torch.from_numpy(plans),pmask=torch.from_numpy(mask),
             act=torch.from_numpy(a["act"].astype(np.int64)),pi=torch.zeros(n,dtype=torch.int64),
             old_p=torch.from_numpy(hits),old_lp=torch.zeros(n))
    assert (first+a["act"]<len(a["c_kind"])).all()
    return {k:v.to(device) for k,v in b.items()},a["n_c"].astype(np.int64),a["n_g"].astype(np.int64)


class Pool(ResidentBatch):
    """Several shards on the device. old_p holds which plans do what the teacher did."""
    def __init__(self,paths,device):
        parts,counts,groups,meta=[],[],[],[]
        for path in paths:
            a,note=read_shard(path)
            part,nc,ng=to_part(a,device)
            parts.append(part)
            counts.append(nc)
            groups.append(ng)
            track=np.array([t for t,_ in note["games"]])[a["game"]]
            won=np.array([w for _,w in note["games"]])[a["game"]]
            meta.append((a["meta"],track,won,a["n_p"]>0))
        rows=np.split(np.arange(sum(map(len,counts))),np.cumsum([len(c) for c in counts])[:-1])
        super().__init__(parts,counts,groups,rows,[])
        self.meta,self.track,self.won,self.real_plan=(np.concatenate(x) for x in zip(*meta))

    def gather(self,indices):
        b=super().gather(indices)
        return {k:v.float() if v.dtype==torch.float16 else v for k,v in b.items()}


def terms(actor,b):
    """Per decision: the teacher's action and plan as log-probabilities, and all action log-probabilities."""
    z,cls,emb=actor(b)
    lp=action_logp(z,b)
    chosen=b["ptr"][:-1]+b["act"]
    pl=plan_logp(actor,cls,emb[chosen],b).masked_fill(~b["pmask"],-torch.inf)
    return z,lp,lp[chosen],pl.masked_fill(~b["old_p"],-torch.inf).logsumexp(1)


@torch.no_grad()
def measure(actor,pool,limit):
    """Rows of (action log-probability, plan log-probability, same choice)."""
    actor.eval()
    order=pool.by_length(np.arange(len(pool.counts)))
    out=[]
    for ids in pool.chunks(order,limit,2048):
        b=pool.gather(ids)
        z,_,la,lplan=terms(actor,b)
        best=two_level_greedy(z,b["c_grp"],b["g_state"],b["g_n"],len(ids))-b["ptr"][:-1]
        out.append(torch.stack((la,lplan,(best==b["act"]).float()),1))
    return torch.cat(out).cpu().numpy()[np.argsort(order)]


def table(rows,pool):
    """Agreement by phase and, for the shop, by ante."""
    phase,ante=pool.data["phase"].cpu().numpy(),pool.meta[:,0]
    line=lambda m:dict(n=int(m.sum()),nll=round(float(-rows[m,0].mean()),4),top1=round(float(rows[m,2].mean()),4)) if m.any() else None
    out=dict(all=line(phase>=0),combat=line(phase==0),shop=line(phase==1),other=line(phase==2),
             shop_a1_3=line((phase==1)&(ante<=3)),shop_a4_6=line((phase==1)&(ante>=4)&(ante<=6)),
             shop_a7_8=line((phase==1)&(ante>=7)))
    m=pool.real_plan
    out["plan"]=dict(n=int(m.sum()),nll=round(float(-rows[m,1].mean()),4)) if m.any() else None
    return out


def shards(folder,kind):
    paths=sorted(folder.glob(f"{kind}_*.npz.zst"))
    assert paths,f"no {kind} shards in {folder}"
    assert json.loads((folder/"source.json").read_text())["files"]==fingerprint(),"other feature code"
    return paths


def score(cfg):
    configure(True)
    pool=Pool(shards(cfg.data,"val"),torch.device(cfg.device))
    for path in cfg.ckpt:
        print(path.name,json.dumps(table(measure(load_v24(path,cfg.device),pool,cfg.max_cands),pool)),flush=True)


def fit(cfg):
    configure(True)
    torch.manual_seed(cfg.seed)
    device=torch.device(cfg.device)
    cfg.out.mkdir(parents=True,exist_ok=True)
    base=torch.load(cfg.init,map_location="cpu",weights_only=False)
    actor=BalatroV24Actor(*cfg.arch).to(device) if cfg.arch else load_v24(cfg.init,device)
    print(f"actor {actor.arch}, {sum(p.numel() for p in actor.parameters())/1e6:.2f}M parameters",flush=True)
    ref=load_v24(cfg.init,device).requires_grad_(False) if cfg.anchor else None
    opt=torch.optim.AdamW(actor.parameters(),lr=cfg.lr,weight_decay=.01,fused=device.type=="cuda")
    train,val=shards(cfg.data,"train"),Pool(shards(cfg.data,"val"),device)
    rng=np.random.default_rng(cfg.seed)
    plan=[c for _ in range(cfg.epochs) for c in np.array_split(rng.permutation(len(train)),max(1,round(len(train)/cfg.pool)))]
    log=(cfg.out/"fit.jsonl").open("a")
    def report(done,seen,extra):
        row=dict(done=round(done,3),seen=seen,**extra,val=table(measure(actor,val,cfg.max_cands),val))
        log.write(json.dumps(row)+"\n")
        log.flush()
        print(json.dumps(row),flush=True)
        return row
    keep={k:base[k] for k in ("critic_state","config") if k in base}  # So that every evaluation tool can load it.
    def save(name,row):
        save_v24(cfg.out/f"{name}.pt",actor,**keep,temperatures=list(T0),teach={k:str(v) for k,v in vars(cfg).items()},row=row)
    best=report(0,0,{})["val"]["all"]["nll"]
    seen,start=0,time.perf_counter()
    with ThreadPoolExecutor(1) as loader:
        load=lambda k:loader.submit(Pool,[train[i] for i in plan[k]],device)
        coming=load(0)
        for k in range(len(plan)):
            pool=coming.result()
            coming=load(k+1) if k+1<len(plan) else None
            weight=torch.from_numpy(np.where(pool.track=="blue-8",cfg.blue,1.).astype(np.float32)).to(device)
            order=rng.permutation(len(pool.counts))
            total,steps=torch.zeros(3,device=device),0
            actor.train()
            for at in range(0,len(order)-cfg.batch+1,cfg.batch):
                done=(k+at/len(order))/len(plan)
                for g in opt.param_groups:
                    g["lr"]=cfg.lr*min(1,done*50+.02)*(.02+.98*.5*(1+math.cos(math.pi*done)))
                opt.zero_grad(set_to_none=True)
                ids=pool.by_length(order[at:at+cfg.batch])
                mass=weight[torch.as_tensor(ids,device=device)].sum()
                for part in pool.chunks(ids,cfg.max_cands,cfg.batch//4):
                    b=pool.gather(part)
                    w=weight[torch.as_tensor(part,device=device)]/mass
                    _,lp,la,lplan=terms(actor,b)
                    loss=-(w*(la+cfg.plan*lplan)).sum()
                    kl=lp.new_zeros(())
                    if ref is not None:
                        with torch.no_grad():
                            old=action_logp(ref(b)[0],b)
                        kl=(w*lp.new_zeros(len(part)).index_add(0,b["c_state"],old.exp()*(old-lp))).sum()
                    (loss+cfg.anchor*kl).backward()
                    total+=torch.stack((-(w*la).sum(),-(w*lplan).sum(),kl)).detach()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                steps+=1
            seen+=steps*cfg.batch
            del pool
            if (k+1)%cfg.report==0 or k+1==len(plan):
                nll,pnll,kl=(total/max(1,steps)).tolist()
                row=report((k+1)/len(plan),seen,dict(train_nll=round(nll,4),train_plan=round(pnll,4),kl=round(kl,4),
                                                    sec=round(time.perf_counter()-start)))
                save("last",row)
                if row["val"]["all"]["nll"]<best:
                    best=row["val"]["all"]["nll"]
                    save("best",row)
    save("final",row)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=ap.add_subparsers(dest="what",required=True)
    a=sub.add_parser("extract")
    a.add_argument("--tapes",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--tracks",nargs="+",required=True,help="such as blue-8 red-8")
    a.add_argument("--hold",type=int,default=60,help="blue-8 games kept for validation")
    a.add_argument("--shard",type=int,default=20,help="games per file")
    a.add_argument("--shuffle",type=float,default=.3,help="share of decisions shown with a shuffled joker order")
    a.add_argument("--procs",type=int,default=4)
    a.add_argument("--limit",type=int,help="only this many files, for a trial")
    b=sub.add_parser("fit")
    b.add_argument("--data",type=Path,required=True)
    b.add_argument("--init",type=Path,required=True)
    b.add_argument("--out",type=Path,required=True)
    b.add_argument("--arch",type=int,nargs=2,metavar=("WIDTH","LAYERS"),help="a new actor of this size instead of --init's weights")
    b.add_argument("--epochs",type=int,default=4)
    b.add_argument("--pool",type=int,default=24,help="files on the device at a time")
    b.add_argument("--batch",type=int,default=2048)
    b.add_argument("--lr",type=float,default=4e-4)
    b.add_argument("--plan",type=float,default=.25,help="weight of the joker-order loss")
    b.add_argument("--blue",type=float,default=1.,help="weight of blue-8 decisions")
    b.add_argument("--anchor",type=float,default=0.,help="weight of the KL to the starting policy")
    b.add_argument("--report",type=int,default=5,help="pools between validations")
    b.add_argument("--seed",type=int,default=17)
    c=sub.add_parser("score")
    c.add_argument("--data",type=Path,required=True)
    c.add_argument("--ckpt",type=Path,nargs="+",required=True)
    for p in (b,c):
        p.add_argument("--device",default="cuda:0")
        p.add_argument("--max-cands",type=int,default=400000)
    cfg=ap.parse_args()
    dict(extract=extract,fit=fit,score=score)[cfg.what](cfg)


if __name__=="__main__":
    main()
