"""Critic size x score_lift on game-disjoint splits, with paired per-game intervals."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from zlib import crc32
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stage8_v231 import ANTE_REWARDS
from stage8_v231.calibrate import audit, survival_loss
from stage8_v231.model import Encoder
from stage8_v24.score_lift import DIM

# width, layers, score_lift, next-blind head
ARMS={"d128":(128,2,False,False),"d128_sl":(128,2,True,False),"d256":(256,3,False,False),
      "d256_sl":(256,3,True,False),"d256_sl_next":(256,3,True,True)}


class CriticV24(Encoder):
    """Same (value, probs, logits) contract as V2.3.1. Needs b['power'] when enabled."""
    def __init__(self,d=128,layers=2,power=True,aux=False):
        super().__init__(layers,d)
        if d!=128:
            block=nn.TransformerEncoderLayer(d,d//32,4*d,dropout=0.,activation="gelu",
                                             batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(block,layers,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.power=nn.Linear(DIM,d) if power else None
        self.aux=aux
        self.head=nn.Sequential(nn.Linear(d,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,9))
        self.register_buffer("weights",torch.tensor(ANTE_REWARDS))
        self.register_buffer("idx",torch.arange(8))

    def all_heads(self,b):
        x=self.state_in(torch.cat((self.obj_emb(b["s_obj"]),self.type_emb(b["s_type"]),
                                   self.slot_emb(b["s_slot"]),b["s_num"]),-1))
        cls=self.cls.expand(len(x),-1,-1)
        if self.power is not None:
            cls=cls+self.power(b["power"])[:,None]
        x=self.encoder(torch.cat((cls,x),1),src_key_padding_mask=F.pad(~b["s_mask"],(1,0)))
        out=self.head(x[:,0])
        probs=out[:,:8].sigmoid()
        remaining=self.idx[None,:]>=b["max_ante_cleared"][:,None]
        return (probs*remaining*self.weights).sum(-1),probs,out[:,:8],out[:,8]

    def forward(self,b):
        return self.all_heads(b)[:3]


class Data:
    def __init__(self,path,device):
        parts=[np.load(p) for p in sorted(path.glob("part_*.npz")) if ".tmp" not in p.name]
        if not parts:
            raise FileNotFoundError(f"no part_*.npz in {path}")
        cat=lambda k:np.concatenate([p[k] for p in parts])
        put=lambda x:torch.from_numpy(x).to(device)
        self.device=device
        self.game,self.t,self.cross,self.phase,self.ante=map(cat,("game","t","cross","phase","ante"))
        n=cat("n").astype(np.int64)
        self.n,self.ptr=put(n),put(np.r_[0,n.cumsum()[:-1]])
        self.tok={k:put(cat(k)) for k in ("type","slot","obj","num")}
        self.mac,self.power=put(cat("mac").astype(np.int64)),put(cat("power"))
        cleared=put(cat("cleared").astype(np.int64))
        self.y=(torch.arange(8,device=device)[None]<cleared[:,None]).float()
        self.next=put(((cat("total")>self.cross)|cat("won")).astype(np.float32))
        rate=float(self.next.mean())
        assert .5<rate<.995,f"next-blind base rate {rate:.3f}, check Episode.boundaries"
        fold=np.array([crc32(f"split:{g}".encode())%10 for g in range(int(self.game.max())+1)])[self.game]
        self.split={"test":put(np.flatnonzero(fold==0)),"val":put(np.flatnonzero(fold==1)),
                    "train":put(np.flatnonzero(fold>1))}

    def batch(self,ix):
        n=self.n[ix]
        pos=torch.arange(int(n.max()),device=self.device)[None]
        mask=pos<n[:,None]
        flat=torch.where(mask,self.ptr[ix][:,None]+pos,0)
        b={"s_"+k:torch.where(mask,self.tok[k][flat].long(),0) for k in ("type","slot","obj")}
        b.update(s_num=self.tok["num"][flat].float()*mask[...,None],s_mask=mask,
                 max_ante_cleared=self.mac[ix],power=self.power[ix])
        return b


@torch.no_grad()
def predict(model,data,ix,size=4096):
    model.eval()
    out=[]
    for part in ix.split(size):
        v,p,_,nxt=model.all_heads(data.batch(part))
        out.append((v,p,nxt.sigmoid()))
    return [torch.cat(x) for x in zip(*out)]


def fit(data,arm,seed,args):
    torch.manual_seed(seed)
    model=CriticV24(*ARMS[arm]).to(data.device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-2)
    train,val=data.split["train"],data.split["val"]
    steps=max(1,args.epochs*(len(train)//args.batch))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/500)*.5*(1+math.cos(math.pi*min(1,s/steps))))
    gen=torch.Generator(data.device).manual_seed(seed)
    best,state=math.inf,None
    for epoch in range(args.epochs):
        model.train()
        order=train[torch.randperm(len(train),generator=gen,device=data.device)]
        for ix in order.split(args.batch):
            if len(ix)<args.batch:
                continue
            _,_,logits,nxt=model.all_heads(data.batch(ix))
            loss=survival_loss(logits,data.y[ix])
            if model.aux:
                loss=loss+.25*F.binary_cross_entropy_with_logits(nxt,data.next[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
        score=float(F.binary_cross_entropy(predict(model,data,val)[1],data.y[val]))
        print(f"{arm} seed={seed} epoch={epoch} val_bce={score:.5f}",flush=True)
        if score<best:
            best,state=score,{k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


def local_value(data,ix,value,ret):
    """Does V(s')-V(s) inside one shop predict the final outcome beyond V(s)?"""
    ix=ix.cpu().numpy()
    order=np.lexsort((data.t[ix],data.game[ix]))
    a,b=order[:-1],order[1:]
    ga,gb=ix[a],ix[b]
    ok=((data.game[ga]==data.game[gb])&(data.t[gb]==data.t[ga]+1)&(data.phase[ga]==1)
        &(data.phase[gb]==1)&(data.cross[ga]==data.cross[gb]))
    a,b=a[ok],b[ok]
    return float(np.corrcoef(value[b]-value[a],ret[a]-value[a])[0,1]),int(ok.sum())


def paired(delta,game,rng,draws=2000):
    _,g=np.unique(game,return_inverse=True)
    total,count=np.bincount(g,delta),np.bincount(g)
    pick=rng.integers(0,len(count),(draws,len(count)))
    return np.quantile(total[pick].sum(1)/count[pick].sum(1),(.025,.975)).tolist()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--arms",nargs="+",default=list(ARMS),choices=list(ARMS))
    ap.add_argument("--seeds",type=int,default=2)
    ap.add_argument("--epochs",type=int,default=6)
    ap.add_argument("--batch",type=int,default=1024)
    ap.add_argument("--lr",type=float,default=3e-4)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=Data(args.data,torch.device(args.device))
    test=data.split["test"]
    ids=test.cpu().numpy()
    y,nxt=data.y[test].cpu(),data.next[test].cpu()
    remaining=torch.arange(8)[None]>=data.mac[test].cpu()[:,None]
    ret=(torch.tensor(ANTE_REWARDS)*y*remaining).sum(1)
    phase,ante=torch.from_numpy(data.phase[ids]),torch.from_numpy(data.ante[ids])
    print({k:len(v) for k,v in data.split.items()},"test games",len(np.unique(data.game[ids])),flush=True)
    report,losses={},{}
    for arm in args.arms:
        runs,loss=[],[]
        for seed in range(args.seeds):
            path=args.out/f"{arm}_s{seed}.pt"
            if path.exists():  # A rerun only repeats the evaluation.
                model=CriticV24(*ARMS[arm]).to(data.device)
                model.load_state_dict(torch.load(path,weights_only=False)["critic_state"])
            else:
                model=fit(data,arm,seed,args)
                torch.save(dict(critic_state=model.state_dict(),config=ARMS[arm]),path)
            v,p,q=[x.cpu() for x in predict(model,data,test)]
            r=audit(v,ret,phase,ante,p,y)
            r["reach_a8_bce"]=r["bce"][6]
            r["dv_corr"],r["dv_pairs"]=local_value(data,test,v.numpy(),ret.numpy())
            if model.aux:
                r["next_bce"]=float(F.binary_cross_entropy(q,nxt))
                r["next_base"]=float(F.binary_cross_entropy(nxt.mean().expand_as(nxt),nxt))
            runs.append(r)
            loss.append(F.binary_cross_entropy(p,y,reduction="none").numpy())
        losses[arm]=np.mean(loss,0)
        report[arm]={"runs":runs,**{k:float(np.mean([r[k] for r in runs])) for k in
            ("val_bce","a8_bce","reach_a8_bce","shop_ev","comb_ev","dv_corr")}}
    rng=np.random.default_rng(0)
    for name,ref in (("d128_sl","d128"),("d256","d128"),("d256_sl","d256"),
                     ("d256_sl","d128_sl"),("d256_sl_next","d256_sl")):
        if name in losses and ref in losses:
            for label,pick in (("win",lambda x:x[:,7]),("mean",lambda x:x.mean(1))):
                a,b=pick(losses[name]),pick(losses[ref])
                lo,hi=paired(a-b,data.game[ids],rng)
                key=f"{name}-vs-{ref}/{label}"
                report[key]=dict(relative=float((a-b).mean()/b.mean()),ci=[lo/b.mean(),hi/b.mean()])
                print(f"{key:32s} {100*report[key]['relative']:+.2f}% "
                      f"[{100*lo/b.mean():+.2f}, {100*hi/b.mean():+.2f}]")
    for arm in args.arms:
        print(arm,{k:round(v,4) for k,v in report[arm].items() if k!="runs"})
    (args.out/"report.json").write_text(json.dumps(report,indent=1,default=float),encoding="utf-8")


if __name__=="__main__":
    main()
