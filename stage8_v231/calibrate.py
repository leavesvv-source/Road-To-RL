"""Fit survival probabilities on a fixed cohort with episode-disjoint validation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage8_v231.rollout import configure, load_actor, run_fixed, temp_args, temperatures
from stage8_v231.model import BalatroV231Critic,collate_state_v231
from stage8_v231.eval import save_json,summary
from stage8_v231 import make_v23_seeds
import numpy as np
import torch
import torch.nn.functional as F


def survival_loss(logits,target):
    p=logits.sigmoid()
    return F.binary_cross_entropy_with_logits(logits,target)+.02*(p[:,1:]-p[:,:-1]).relu().mean()


def ev(pred,actual):
    return 1-(pred-actual).var(unbiased=False)/actual.var(unbiased=False).clamp_min(1e-10)


def audit(pred,actual,phase,ante,prob,y):
    def metric(mask):
        if mask.sum()<2 or actual[mask].var()<1e-10:
            return None
        return float(ev(pred[mask],actual[mask]))
    result={}
    for i,name in enumerate(("comb","shop","other")):
        m=phase==i
        result[name+"_ev"]=metric(m)
        if result[name+"_ev"] is not None and pred[m].var()>1e-10:
            result[name+"_corr"]=float(torch.corrcoef(torch.stack([pred[m],actual[m]]))[0,1])
    for k in range(3,7):
        mask=(phase==1)&(ante==k)
        result[f"a{k}_shop_ev"]=metric(mask)
        result[f"a{k}_shop_n"]=int(mask.sum())
    base=y.mean(0).expand_as(y)
    bce=F.binary_cross_entropy(prob,y,reduction="none").mean(0)
    base_bce=F.binary_cross_entropy(base,y,reduction="none").mean(0)
    result.update(val_bce=float(bce.mean()),a8_bce=float(bce[-1]),a8_base=float(base_bce[-1]),
                  bce=bce.tolist(),base_bce=base_bce.tolist(),pred_mean=float(pred.mean()),ret_mean=float(actual.mean()))
    result["ev_gate"]=all((result[f"a{k}_shop_ev"] or 0)>0 for k in range(3,7))
    return result


def calibrate(actor,out,*,games=5000,workers=12,envs=10,temp=(.25,.4,.25),rate=.12,
              batch=512,epochs=4,lr=1e-4,validate_every=25,patience=6,seed=17):
    assert games>=2 and 0<rate<=1
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    seeds=make_v23_seeds("S8V231CAL",games)
    rows,samples=run_fixed(actor,seeds,workers,envs,temp,seed,sample_rate=rate,verify=False)
    cohort=summary(rows,time.perf_counter()-start)
    cohort.update(sample_n=len(samples),sample_rate=len(samples)/cohort["decisions"],temperatures=temp)
    save_json(out.with_suffix(".games.json"),rows)
    print("cohort",json.dumps(cohort),flush=True)
    rng=np.random.default_rng(seed)
    val_seeds=set(rng.permutation(games)[:max(1,games//10)])
    samples.sort(key=lambda x:x[0])
    val=[x for x in samples if x[0] in val_seeds]
    train=[x for x in samples if x[0] not in val_seeds]
    if not val or not train:
        raise ValueError("empty calibration split, increase --games")
    device=next(actor.parameters()).device
    torch.manual_seed(seed)
    model=BalatroV231Critic().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,fused=device.type=="cuda")
    def pack(data):
        b=collate_state_v231([x[-1] for x in data],device)
        y=torch.tensor([rows[x[0]]["cleared"] for x in data],device=device)
        return b,(model.idx[None,:]<y[:,None]).float()
    val_batches=[pack(val[i:i+batch]) for i in range(0,len(val),batch)]
    phase=torch.tensor([x[1] for x in val])
    ante=torch.tensor([x[2] for x in val])
    @torch.no_grad()
    def validate():
        model.eval()
        vs,ys,ps,rets=[],[],[],[]
        for b,y in val_batches:
            v,p,_=model(b)
            vs.append(v)
            ys.append(y)
            ps.append(p)
            rets.append((model.weights*y*(model.idx>=b["max_ante_cleared"][:,None])).sum(-1))
        model.train()
        return audit(torch.cat(vs).cpu(),torch.cat(rets).cpu(),phase,ante,torch.cat(ps).cpu(),torch.cat(ys).cpu())
    step=stale=0
    history=[]
    best=None
    for epoch in range(epochs):
        rng.shuffle(train)
        for i in range(0,len(train),batch):
            b,y=pack(train[i:i+batch])
            loss=survival_loss(model(b)[2],y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step+=1
            if step%validate_every and i+batch<len(train):
                continue
            r=validate()
            r["step"]=step
            history.append(r)
            print(step,r["val_bce"],r["shop_ev"],r["comb_ev"],r["ev_gate"],flush=True)
            key=(not r["ev_gate"],r["val_bce"])
            if best is None or key<(not best["ev_gate"],best["val_bce"]):
                best=r
                stale=0
                tmp=out.with_suffix(".tmp")
                torch.save(dict(critic_state=model.state_dict(),metrics=r,cohort=cohort,seed=seed),tmp)
                tmp.replace(out)
            else:
                stale+=1
            if stale>=patience:
                break
        if stale>=patience:
            break
    report=dict(cohort=cohort,best=best,history=history,val_n=len(val),train_n=len(train))
    save_json(out.with_suffix(".json"),report)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path("results/stage8_v231/v231_critic_init.pt"))
    ap.add_argument("--games","--n-games",type=int,default=5000)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--envs-per-worker",type=int,default=10)
    ap.add_argument("--rate",type=float,default=.12)
    ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--batch",type=int,default=512)
    ap.add_argument("--epochs",type=int,default=4)
    ap.add_argument("--validate-every",type=int,default=25)
    ap.add_argument("--patience",type=int,default=6)
    temp_args(ap)
    c=ap.parse_args()
    configure(c.strict_fp32)
    r=calibrate(load_actor(c.ckpt,c.device),c.out,games=c.games,workers=c.workers,
        envs=c.envs_per_worker,temp=temperatures(c),rate=c.rate,batch=c.batch,epochs=c.epochs,
        lr=c.lr,validate_every=c.validate_every,patience=c.patience,seed=c.seed)
    if c.games>=5000 and not r["best"]["ev_gate"]:
        raise SystemExit("A3-A6 within-ante shop EV gate failed, inspect calibration report before PPO")


if __name__=="__main__":
    main()
