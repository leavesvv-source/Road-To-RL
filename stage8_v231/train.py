"""Single-mainline PPO on device-resident ragged batches, with exact resume."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import signal
import sys
import time
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage8_v231.transport import ABPool
from stage8_v231.rollout import (action_logp, collect, configure, load_actor, plan_logp,
                                 temp_args, temperatures)
from stage8_v231.model import BalatroV231Critic, _distribution
from stage8_v231.calibrate import survival_loss
from stage8_v231 import V231_VERSION
import numpy as np
import torch
import torch.nn.functional as F

LOGP_TOLERANCE=1e-4
LOGP_EXIT_CODE=17


class LogpMismatch(AssertionError):
    pass


def adapt_lr(mult,ema,kl):
    """Three-update EMA of the realized post-update KL. Target band 0.006-0.008."""
    ema=kl if ema is None else .5*ema+.5*kl
    factor=.5 if ema>.015 else .8 if ema>.010 else 1.15 if ema<.005 else 1.
    return min(4.,max(.5,mult*factor)),ema


def policy_terms(actor,b):
    """Log-probabilities of all actions and stored choices, plus both entropy levels."""
    n=len(b["temp"])
    z,cls,emb=actor(b)
    between,within=_distribution(z,b["c_grp"],b["g_state"],b["g_n"],b["temp"],n)
    lp=between[b["c_grp"]]+within
    chosen=b["ptr"][:-1]+b["act"]
    pl=plan_logp(actor,cls,emb[chosen],b).masked_fill(~b["pmask"],0.)
    joint=lp[chosen]+pl.gather(1,b["pi"][:,None]).flatten()
    outer=z.new_zeros(n).index_add(0,b["g_state"],-between.exp()*between)
    with torch.no_grad():
        inner=z.new_zeros(len(between)).index_add(0,b["c_grp"],-within.exp()*within)
        inner=z.new_zeros(n).index_add(0,b["g_state"],between.exp()*inner)
    return lp,pl,joint,outer,inner


@torch.no_grad()
def replay(actor,buf,limit):
    """Per state: joint logp change, exact action KL, plan KL given the executed action."""
    rows=[]
    for ids in buf.chunks(np.arange(len(buf.counts)),limit):
        b=buf.gather(ids)
        lp,pl,joint,_,_=policy_terms(actor,b)
        old=b["old_a"]
        action=lp.new_zeros(len(ids)).index_add(0,b["c_state"],old.exp()*(old-lp))
        plan=(b["old_p"].exp()*(b["old_p"]-pl)*b["pmask"]).sum(1)
        rows.append(torch.stack((joint-b["old_lp"],action,plan),1))
    return torch.cat(rows)


def masked_mean(x,mask):
    return float(x[mask].mean()) if bool(mask.any()) else None


def explained_variance(pred,actual):
    if len(actual)<2:
        return None
    var=actual.var(unbiased=False)
    return float(1-(actual-pred).var(unbiased=False)/var) if float(var)>1e-10 else None


@torch.no_grad()
def critic_audit(critic,buf):
    """Pre-update values against survival targets, which bootstrap only unfinished tails."""
    d=buf.data
    prob,y=d["surv"][:,7],d["target"][:,7]
    remaining=critic.idx[None,:]>=buf.state["max_ante_cleared"][:,None]
    ret=(d["target"]*remaining*critic.weights).sum(1)
    shop,comb=d["phase"]==1,d["phase"]==0
    return dict(pre_a8_bce=float(F.binary_cross_entropy(prob,y)),
                pre_a8_base=float(F.binary_cross_entropy(y.mean().expand_as(y),y)),
                pre_shop_ev=explained_variance(d["value"][shop],ret[shop]),
                pre_comb_ev=explained_variance(d["value"][comb],ret[comb]))


def ppo_update(actor,critic,actor_opt,critic_opt,buf,cfg,version,ref=None):
    # Stateless per-version shuffling makes a resumed update identical.
    rng=np.random.default_rng((cfg.seed,version))
    n=len(buf.counts)
    actor_total=torch.zeros(6,device=buf.device)
    critic_total=torch.zeros(2,device=buf.device)
    actor_steps=critic_steps=0
    stopped=False
    for _ in range(cfg.epochs):
        order=rng.permutation(n)
        for start in range(0,n,cfg.minibatch):
            ids=order[start:start+cfg.minibatch]
            m_tot=len(ids)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            stat=torch.zeros(5,device=buf.device)
            critic_loss=torch.zeros((),device=buf.device)
            for chunk in buf.chunks(ids,cfg.max_cands_per_microbatch):
                b=buf.gather(chunk)
                w=len(chunk)/m_tot
                closs=survival_loss(critic(b)[2],b["target"])
                (closs*w).backward()
                critic_loss+=closs.detach()*w
                if stopped:
                    continue
                lp,_,joint,outer,inner=policy_terms(actor,b)
                log_ratio=joint-b["old_lp"]
                ratio=log_ratio.exp()
                adv=b["adv"]
                pi_loss=-torch.minimum(ratio*adv,ratio.clamp(1-cfg.clip,1+cfg.clip)*adv).mean()
                loss=pi_loss-cfg.ent_coef*outer.mean()
                if ref is not None:
                    with torch.no_grad():
                        ref_lp=action_logp(ref(b)[0],b)
                    kl=lp.new_zeros(len(chunk)).index_add(0,b["c_state"],ref_lp.exp()*(ref_lp-lp))
                    loss=loss+cfg.ref_kl*(kl*(b["phase"]!=0)).mean()
                (loss*w).backward()
                with torch.no_grad():
                    stat+=w*torch.stack((pi_loss,outer.mean(),inner.mean(),
                        (ratio-1-log_ratio).mean(),((ratio-1).abs()>cfg.clip).float().mean()))
            gn=torch.nn.utils.clip_grad_norm_(critic.parameters(),cfg.critic_grad_norm,
                                              error_if_nonfinite=True)
            critic_opt.step()
            critic_total+=torch.stack((critic_loss,gn.detach()))
            critic_steps+=1
            if stopped:
                continue
            if actor_steps and float(stat[3])>cfg.kl_stop:
                stopped=True
                continue
            gn=torch.nn.utils.clip_grad_norm_(actor.parameters(),cfg.actor_grad_norm,
                                              error_if_nonfinite=True)
            actor_opt.step()
            actor_total+=torch.cat((stat,gn.detach()[None]))
            actor_steps+=1
    actor_opt.zero_grad(set_to_none=True)
    critic_opt.zero_grad(set_to_none=True)
    names=("pi_loss","ent_between","ent_within","path_kl","clipfrac","gn_actor")
    out=dict(zip(names,(actor_total/max(1,actor_steps)).tolist()))
    out.update(zip(("critic_loss","gn_critic"),(critic_total/max(1,critic_steps)).tolist()))
    out.update(actor_steps=actor_steps,early_stop=int(stopped))
    return out


def atomic_save(path,value):
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    tmp.replace(path)


def latest_resume(out):
    files=sorted(Path(out).glob("resume_*.pt"))
    return files[-1] if files else None


def trim_log(path,update):
    """Drop rows written after the checkpoint, including a torn final line."""
    if not path.exists():
        return
    keep=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row=json.loads(line)
        except ValueError:
            continue
        if row["update"]<=update:
            keep.append(line+"\n")
    path.write_text("".join(keep),encoding="utf-8")


def append(path,rows):
    if rows:
        with path.open("a",encoding="utf-8") as f:
            f.writelines(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in rows)


def rounded(row):
    return {k:round(v,6) if isinstance(v,float) else v for k,v in row.items()}


def episode_stats(done):
    n=max(1,len(done))
    cash=[r["a4_cash"] for r in done if r["a4_cash"] is not None]
    return dict(batch_eps=len(done),batch_wins=sum(r["won"] for r in done),
        batch_rbl=sum(r.get("reached_blind_idx",0) for r in done)/n,
        **{f"batch_a{k}":sum(r["ante"]>=k for r in done)/n for k in (5,6,8)},
        batch_a4_cash=sum(cash)/len(cash) if cash else None,
        batch_mld=sum(r["real_mld"] for r in done),
        batch_boosters=sum(r.get("boosters",0) for r in done)/max(1,sum(r.get("blinds",0) for r in done)))


def train(cfg):
    configure(cfg.strict_fp32)
    device=torch.device(cfg.device)
    temp=temperatures(cfg)
    out=Path(cfg.out)
    out.mkdir(parents=True,exist_ok=True)
    logs=[out/x for x in ("train.jsonl","wins.jsonl","censored.jsonl")]
    # Any (workers, envs) factorization with this total reproduces the same streams.
    identity=dict(total=max(cfg.workers,1)*cfg.envs_per_worker,horizon=cfg.horizon,seed=cfg.seed,
                  prefix=cfg.prefix,temperatures=list(temp))
    source=latest_resume(out) if cfg.resume=="auto" else cfg.resume
    state=torch.load(source,map_location="cpu",weights_only=False) if source else None
    torch.manual_seed(cfg.seed)
    critic=BalatroV231Critic()
    if state:
        if state["identity"]!=identity:
            raise ValueError(f"resume mismatch: saved {state['identity']}, requested {identity}")
        actor=load_actor(source,device)
        critic.load_state_dict(state["critic_state"])
        counters=dict(state["counters"])
        mult,ema,history=state["lr_mult"],state["kl_ema"],list(state["kl_history"])
        for path in logs:
            trim_log(path,counters["update"])
        print(f"resumed {source} at update {counters['update']}",flush=True)
    else:
        if latest_resume(out):
            raise FileExistsError(f"{out} already holds a run, pass --resume auto or a new --out")
        actor=load_actor(cfg.actor_init,device)
        critic.load_state_dict(torch.load(cfg.critic_init,map_location="cpu",weights_only=False)["critic_state"])
        counters=dict(update=0,shop_steps=0,total_decisions=0,episodes=0,tot_wins=0,censored=0,elapsed=0.)
        mult,ema,history=1.,None,[]
        for path in logs:
            path.unlink(missing_ok=True)
    critic=critic.to(device).eval()
    ref=None
    if cfg.ref_kl>0:
        ref=load_actor(cfg.actor_init,device).requires_grad_(False)
    fused=device.type=="cuda"
    trunk,heads=actor.trunk_and_head_params()
    actor_opt=torch.optim.AdamW([dict(params=trunk,lr=cfg.lr_trunk),dict(params=heads,lr=cfg.lr_head)],
                                weight_decay=1e-4,fused=fused)
    critic_opt=torch.optim.AdamW(critic.parameters(),lr=cfg.lr_critic,weight_decay=1e-4,fused=fused)
    if state:
        actor_opt.load_state_dict(state["actor_opt"])
        critic_opt.load_state_dict(state["critic_opt"])
    restore=state["envs"] if state else None
    del state

    def finished():
        return (counters["shop_steps"]>=cfg.steps
                or (cfg.max_updates is not None and counters["update"]>=cfg.max_updates))

    if finished():
        return counters
    with ABPool(cfg.workers,cfg.envs_per_worker,cfg.prefix,restore=restore) as pool:
        while not finished():
            version=counters["update"]
            for group,lr in zip(actor_opt.param_groups,(cfg.lr_trunk,cfg.lr_head)):
                group["lr"]=lr*mult
            t0=time.perf_counter()
            buf=collect(pool,actor,critic,cfg.horizon,version,cfg.seed,temp)
            t1=time.perf_counter()
            err=float(replay(actor,buf,cfg.max_cands_per_microbatch)[:,0].abs().max())
            if not err<LOGP_TOLERANCE:
                raise LogpMismatch(f"pre-update logp error {err:.3e} at update {version+1}")
            row=critic_audit(critic,buf)
            row.update(ppo_update(actor,critic,actor_opt,critic_opt,buf,cfg,version,ref))
            drift=replay(actor,buf,cfg.max_cands_per_microbatch)
            action,plan=drift[:,1],drift[:,2]
            phase=buf.data["phase"]
            kl=float((action+plan).mean())
            used=mult
            mult,ema=adapt_lr(mult,ema,kl)
            history=(history+[kl])[-32:]
            if ema>.015:
                print(f"WARNING post-update KL EMA {ema:.4f}, learning rate halved",flush=True)
            t2=time.perf_counter()

            n=len(buf.counts)
            done=[r for r in buf.records if not r.get("censored")]
            bad=[r for r in buf.records if r.get("censored")]
            before=counters["shop_steps"]
            counters["update"]+=1
            counters["shop_steps"]+=buf.shop_steps
            counters["total_decisions"]+=n
            counters["episodes"]+=len(done)
            counters["tot_wins"]+=sum(r["won"] for r in done)
            counters["censored"]+=len(bad)
            counters["elapsed"]+=t2-t0
            stamp=dict(update=counters["update"],shop_steps=counters["shop_steps"])
            pos,neg,won=buf.rates.tolist()
            row=rounded(dict(counters,**episode_stats(done),batch_censored=len(bad),pre_lp_err=err,**row,
                post_kl=kl,post_kl_ema=ema,post_kl_combat=masked_mean(action,phase==0),
                post_kl_shop=masked_mean(action,phase==1),post_kl_other=masked_mean(action,phase==2),
                post_kl_plan=masked_mean(plan,buf.data["pmask"].sum(1)>1),lr_mult=used,lr_mult_next=mult,
                adv_clip_pos=pos,adv_clip_neg=neg,adv_clip_won=won,roll_s=t1-t0,upd_s=t2-t1,
                dec_sps=n/(t2-t0)))
            append(logs[0],[row])
            append(logs[1],[dict(stamp,**r) for r in done if r["won"]])
            append(logs[2],[dict(stamp,**r) for r in bad])
            print(f"u={row['update']:04d} shop={row['shop_steps']} eps={row['batch_eps']} "
                  f"w={row['batch_wins']}/{row['tot_wins']} rbl={row['batch_rbl']:.2f} "
                  f"a6={row['batch_a6']:.3f} a8={row['batch_a8']:.3f} a4$={row['batch_a4_cash']} "
                  f"a8bce={row['pre_a8_bce']:.3f}/{row['pre_a8_base']:.3f} sev={row['pre_shop_ev']} "
                  f"kl={kl:.5f} ema={ema:.5f} lr={used:.3f}->{mult:.3f} lperr={err:.1e} "
                  f"sps={row['dec_sps']:.0f} ({t1-t0:.1f}s+{t2-t1:.1f}s)",flush=True)
            if len(bad)>max(5,.02*len(done)):
                raise RuntimeError(f"{len(bad)} censored episodes in one batch, see {logs[2]}")

            shop=counters["shop_steps"]
            crossed=shop//cfg.save_every>before//cfg.save_every
            if crossed or finished():
                step=shop//cfg.save_every*cfg.save_every if crossed else shop
                policy=dict(version=V231_VERSION,actor_state=actor.state_dict(),
                            critic_state=critic.state_dict(),temperatures=list(temp),**stamp)
                atomic_save(out/f"policy_{step:08d}.pt",policy)
                atomic_save(out/f"resume_{step:08d}.pt",dict(policy,identity=identity,
                    actor_opt=actor_opt.state_dict(),critic_opt=critic_opt.state_dict(),
                    counters=counters,lr_mult=mult,kl_ema=ema,kl_history=history,envs=pool.snapshots(),
                    config={k:str(v) for k,v in vars(cfg).items()}))
            del buf,drift,action,plan,phase
    return counters


def parse(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--actor-init",type=Path,required=True)
    ap.add_argument("--critic-init",type=Path,required=True)
    ap.add_argument("--resume",help="checkpoint path, or 'auto' for the newest one in --out")
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--envs-per-worker",type=int,default=10)
    ap.add_argument("--horizon",type=int,default=512)
    ap.add_argument("--steps",type=int,default=10_000_000,help="target shop decisions")
    ap.add_argument("--max-updates",type=int)
    ap.add_argument("--save-every",type=int,default=50_000)
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--prefix",default="S8V231")
    ap.add_argument("--lr-trunk",type=float,default=2e-5)
    ap.add_argument("--lr-head",type=float,default=6e-5)
    ap.add_argument("--lr-critic",type=float,default=1e-4)
    ap.add_argument("--clip",type=float,default=.15)
    ap.add_argument("--epochs",type=int,default=2)
    ap.add_argument("--minibatch",type=int,default=4096)
    ap.add_argument("--max-cands-per-microbatch",type=int,default=1_200_000)
    ap.add_argument("--ent-coef",type=float,default=.0005)
    ap.add_argument("--ref-kl",type=float,default=0.)
    ap.add_argument("--kl-stop",type=float,default=.015)
    ap.add_argument("--actor-grad-norm",type=float,default=.5)
    ap.add_argument("--critic-grad-norm",type=float,default=1.)
    temp_args(ap)
    return ap.parse_args(argv)


def main():
    cfg=parse()
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:
        train(cfg)
    except LogpMismatch as error:
        print(f"FATAL {error}",file=sys.stderr,flush=True)
        sys.exit(LOGP_EXIT_CODE)


if __name__=="__main__":
    main()
