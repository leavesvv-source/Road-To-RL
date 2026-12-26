"""V2.4 PPO: the V2.3.1 loop with side inputs, a sized critic, activity guards and exact resume."""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage8_v24.transport import ABPool
from stage8_v24.rollout import collect
from stage8_v24.model_v24 import critic_blob, fingerprint, load_critic, load_v24
from stage8_v231.rollout import action_logp, plan_logp, configure, temp_args, temperatures
from stage8_v231.calibrate import survival_loss
from stage8_v231.train import (LOGP_EXIT_CODE, LOGP_TOLERANCE, LogpMismatch, adapt_lr, append, atomic_save,
                               episode_stats, explained_variance, latest_resume, masked_mean, policy_terms,
                               rounded, trim_log)
import numpy as np
import torch
import torch.nn.functional as F

# Share of decisions in which each feature block is active. Tests measure above 99% for both.
FLOORS={"lifted":.80,"foreseen":.95}


def activity(done):
    """Feature blocks can die without an error. Rates over the finished games of one batch."""
    total=lambda k:sum(r.get(k,0) for r in done)
    return dict(lifted=total("lifted")/max(1,total("shops")),foreseen=total("foreseen")/max(1,total("fights")),
                previews=total("previews")/max(1,total("fights")),polished=total("polished")/max(1,total("fights")))


def check_activity(now,first):
    low=[k for k,v in FLOORS.items() if now[k]<v]
    if first and now["previews"]<.5*first:
        low.append("previews")
    if low:
        raise RuntimeError(f"feature blocks switched off: {low}, measured {now}, first previews {first}")
    if first and now["previews"]<.8*first:
        print(f"WARNING previews per fight fell from {first:.2f} to {now['previews']:.2f}",flush=True)


RARE=5000  # Float32 rounding may put one decision in this many over the logp limit. More is a real error.
PIECES=4  # Length-sorted parts of a minibatch. Gradients add up to the same sum with a third less padding.


class Twin:
    """The actor and the batch on a second device. Each minibatch is cut into the same pieces as without it, and
    both devices work through a share of them. The gradients are added up, so the update stays the same sum."""
    def __init__(self,actor,device):
        self.actor,self.device=copy.deepcopy(actor).to(device),device
        self.buf,self.thread=None,ThreadPoolExecutor(1)

    def load(self,buf):
        """Takes over a new batch. The critic's copy of the state is on this device already."""
        put=lambda x:x.to(self.device) if torch.is_tensor(x) else x
        self.buf=twin=copy.copy(buf)
        for k,x in vars(buf).items():
            if k not in ("state","critic_view"):
                setattr(twin,k,{i:put(v) for i,v in x.items()} if k in ("data","c") else put(x))
        view=buf.critic_view
        twin.device,twin.state=self.device,view.state if view.device==self.device else {k:put(x) for k,x in buf.state.items()}

    @torch.no_grad()
    def sync(self,actor):
        """The parameters after a step, sent in one piece."""
        flat=torch.cat([p.reshape(-1) for p in actor.parameters()]).to(self.device)
        own=list(self.actor.parameters())
        for p,x in zip(own,flat.split([p.numel() for p in own]),strict=True):
            p.copy_(x.view_as(p))

    @torch.no_grad()
    def add_grads(self,actor):
        """Adds this device's gradients to the actor's. A layer that no piece used has none."""
        used=[(p,q.grad) for p,q in zip(actor.parameters(),self.actor.parameters(),strict=True) if q.grad is not None]
        flat=torch.cat([g.reshape(-1) for _,g in used]).to(used[0][0].device)
        for (p,g),x in zip(used,flat.split([g.numel() for _,g in used]),strict=True):
            p.grad=x.view_as(p).clone() if p.grad is None else p.grad.add_(x.view_as(p))
        self.actor.zero_grad(set_to_none=True)

    def close(self):
        self.thread.shutdown()


def share(chunks,buf,twin):
    """The pieces of each device as (position, decisions), about equal in candidates and in padded state."""
    if twin is None:
        return [list(enumerate(chunks))]
    cost=[int(buf.counts[c].sum())+40*len(c)*int(buf.lengths[c].max()) for c in chunks]
    parts,load=[[],[]],[0,0]
    for i in sorted(range(len(chunks)),key=lambda i:-cost[i]):
        k=int(load[1]<load[0])
        parts[k].append((i,chunks[i]))
        load[k]+=cost[i]
    return [sorted(p,key=lambda x:x[0]) for p in parts]


def both(work,actor,buf,parts,twin):
    """work(actor, batch, pieces) on every device at the same time."""
    job=twin.thread.submit(work,twin.actor,twin.buf,parts[1]) if twin and parts[1] else None
    try:
        out=[work(actor,buf,parts[0])]
    finally:
        rest=[job.result()] if job else []
    return out+rest


def replay(actor,buf,limit,size=4096//PIECES,twin=None,*,check_only=False):
    """Per state: joint logp change, exact action KL, plan KL given the executed action."""
    order=buf.by_length(np.arange(len(buf.counts)))
    chunks=list(buf.chunks(order,limit,size))

    @torch.no_grad()
    def work(net,buf,parts):
        rows=[]
        for i,ids in parts:
            b=buf.gather(ids)
            # Reproduce the exact joint probability without the training entropy reductions.
            z,cls,emb=net(b)
            lp=action_logp(z,b)
            chosen=b["ptr"][:-1]+b["act"]
            pl=plan_logp(net,cls,emb[chosen],b).masked_fill(~b["pmask"],0.)
            joint=lp[chosen]+pl.gather(1,b["pi"][:,None]).flatten()
            if check_only:
                rows.append((i,(joint-b["old_lp"])[:,None]))
                continue
            old=b["old_a"]
            action=lp.new_zeros(len(ids)).index_add(0,b["c_state"],old.exp()*(old-lp))
            plan=(b["old_p"].exp()*(b["old_p"]-pl)*b["pmask"]).sum(1)
            rows.append((i,torch.stack((joint-b["old_lp"],action,plan),1)))
        return rows

    rows=sorted((r for part in both(work,actor,buf,share(chunks,buf,twin),twin) for r in part),key=lambda x:x[0])
    return torch.cat([x.to(buf.device) for _,x in rows])[torch.from_numpy(np.argsort(order)).to(buf.device)]


@torch.no_grad()
def critic_audit(critic,buf):
    """Pre-update values against survival targets, which bootstrap only unfinished tails."""
    d=buf.data
    prob,y=d["surv"][:,7],d["target"][:,7]
    remaining=critic.idx.to(buf.device)[None,:]>=buf.state["max_ante_cleared"][:,None]
    ret=(d["target"]*remaining*critic.weights.to(buf.device)).sum(1)
    shop,comb=d["phase"]==1,d["phase"]==0
    return dict(pre_a8_bce=float(F.binary_cross_entropy(prob,y)),
                pre_a8_base=float(F.binary_cross_entropy(y.mean().expand_as(y),y)),
                pre_bce=float(F.binary_cross_entropy(d["surv"],d["target"])),
                pre_shop_ev=explained_variance(d["value"][shop],ret[shop]),
                pre_comb_ev=explained_variance(d["value"][comb],ret[comb]))


def minibatches(n,cfg,version):
    """Stateless per-version shuffling makes a resumed update identical."""
    rng=np.random.default_rng((cfg.seed,version))
    for _ in range(cfg.epochs):
        order=rng.permutation(n)
        for start in range(0,n,cfg.minibatch):
            yield order[start:start+cfg.minibatch]


def critic_update(critic,opt,view,cfg,version):
    """Shares nothing with the actor's update, so it may run at the same time on another device."""
    total,steps=torch.zeros(2,device=view.device),0
    for ids in minibatches(len(view.lengths),cfg,version):
        opt.zero_grad(set_to_none=True)
        loss=torch.zeros((),device=view.device)
        size=-(-len(ids)//PIECES)
        ids=view.by_length(ids)
        for start in range(0,len(ids),size):
            part=ids[start:start+size]
            piece=survival_loss(critic(view.states(part))[2],
                                view.target[torch.as_tensor(part,device=view.device)])*(len(part)/len(ids))
            piece.backward()
            loss+=piece.detach()
        gn=torch.nn.utils.clip_grad_norm_(critic.parameters(),cfg.critic_grad_norm,error_if_nonfinite=True)
        opt.step()
        total+=torch.stack((loss,gn.detach()))
        steps+=1
    opt.zero_grad(set_to_none=True)
    return dict(zip(("critic_loss","gn_critic"),(total/max(1,steps)).tolist()))


def within_limit(change,buf,version):
    """The decisions whose recomputed logp is within the limit, or None for all of them. The actor trains on no other.

    Float32 rounding reaches the limit in single rare decisions, mostly fights with hundreds of candidates.
    An error that is large, not a number or common stops the run.
    """
    change=change.abs()
    err=float(change.max())  # A NaN anywhere makes this a NaN.
    if err<LOGP_TOLERANCE:
        return err,None
    over=(~(change<LOGP_TOLERANCE)).nonzero().flatten().tolist()
    where=f"pre-update logp error {err:.3e} at update {version+1}, {len(over)} of {len(change)} decisions over the limit"
    if not err<10*LOGP_TOLERANCE or len(over)>max(1,len(change)//RARE):
        raise LogpMismatch(where)
    each=", ".join(f"{float(change[i]):.2e} phase {int(buf.data['phase'][i])} candidates {int(buf.counts[i])}" for i in over)
    print(f"LEFT OUT: {where}: {each}",flush=True)
    keep=np.ones(len(change),bool)
    keep[over]=False
    return err,keep


def actor_update(actor,opt,buf,cfg,version,ref=None,twin=None,keep=None):
    """keep: a mask of the decisions to train on. Without it, all of them."""
    total,steps,stopped=torch.zeros(6,device=buf.device),0,False
    assert ref is None or twin is None
    for ids in minibatches(len(buf.counts),cfg,version):
        if keep is not None:
            ids=ids[keep[ids]]
        opt.zero_grad(set_to_none=True)
        chunks=list(buf.chunks(buf.by_length(ids),cfg.max_cands_per_microbatch,-(-len(ids)//PIECES)))

        def work(net,buf,parts):
            stat=torch.zeros(5,device=buf.device)
            for _,chunk in parts:
                b=buf.gather(chunk)
                w=len(chunk)/len(ids)
                lp,_,joint,outer,inner=policy_terms(net,b)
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
            return stat

        parts=share(chunks,buf,twin)
        stat=sum(x.to(buf.device) for x in both(work,actor,buf,parts,twin))
        if len(parts)>1 and parts[1]:
            twin.add_grads(actor)
        if steps and float(stat[3])>cfg.kl_stop:
            stopped=True
            break
        gn=torch.nn.utils.clip_grad_norm_(actor.parameters(),cfg.actor_grad_norm,error_if_nonfinite=True)
        opt.step()
        if twin:
            twin.sync(actor)
        total+=torch.cat((stat,gn.detach()[None]))
        steps+=1
    opt.zero_grad(set_to_none=True)
    names=("pi_loss","ent_between","ent_within","path_kl","clipfrac","gn_actor")
    return dict(zip(names,(total/max(1,steps)).tolist()),actor_steps=steps,early_stop=int(stopped))


class Shadow:
    """A second critic on the same fresh games. Nothing in the run reads it, so it cannot change the run.

    Every update first scores it on games it has never seen, next to the critic in use, then trains it.
    """
    def __init__(self,blob,device,cfg,log):
        self.critic=load_critic(blob).to(device).eval()
        self.opt=torch.optim.AdamW(self.critic.parameters(),lr=cfg.lr_critic,weight_decay=1e-4,
                                   fused=device.type=="cuda")
        if "opt" in blob:
            self.opt.load_state_dict(blob["opt"])
        self.cfg,self.log,self.job=cfg,log,None

    def submit(self,worker,view,phase,main,version,stamp):
        """Runs beside the next rollout, so it costs no time."""
        self.wait()
        if self.critic is not None:
            self.job=worker.submit(self.round,view,phase.to(view.device),main,version,stamp)

    def round(self,view,phase,main,version,stamp):
        order=view.by_length(np.arange(len(view.lengths)))
        with torch.no_grad():
            out=[self.critic(view.states(order[i:i+2048]))[:2] for i in range(0,len(order),2048)]
        back=torch.from_numpy(np.argsort(order)).to(view.device)
        value,surv=(torch.cat(x)[back] for x in zip(*out))
        mine=critic_audit(self.critic,SimpleNamespace(state=view.state,device=view.device,
            data=dict(value=value,surv=surv,target=view.target,phase=phase)))
        trained=critic_update(self.critic,self.opt,view,self.cfg,version)
        append(self.log,[rounded(dict(stamp,**{f"main_{k}":main[k] for k in mine},**mine,**trained))])

    def wait(self):
        """Finishes the current round. A failure ends the comparison, never the training."""
        job,self.job=self.job,None
        if job is not None:
            try:
                job.result()
            except Exception as error:
                print(f"WARNING shadow critic stopped: {error!r}",flush=True)
                self.critic=None

    def blob(self):
        self.wait()
        return self.critic and dict(critic_blob(self.critic),opt=self.opt.state_dict())


def train(cfg):
    configure(cfg.strict_fp32)
    device=torch.device(cfg.device)
    temp=temperatures(cfg)
    out=Path(cfg.out)
    out.mkdir(parents=True,exist_ok=True)
    logs=[out/x for x in ("train.jsonl","wins.jsonl","censored.jsonl","shadow.jsonl")]
    # Any (workers, envs) factorization with this total reproduces the same streams.
    identity=dict(total=max(cfg.workers,1)*cfg.envs_per_worker,horizon=cfg.horizon,seed=cfg.seed,
                  prefix=cfg.prefix,temperatures=list(temp),polish=cfg.polish)
    source=latest_resume(out) if cfg.resume=="auto" else cfg.resume
    state=torch.load(source,map_location="cpu",weights_only=False) if source else None
    torch.manual_seed(cfg.seed)
    if state:
        if state["identity"]!=identity:
            raise ValueError(f"resume mismatch: saved {state['identity']}, requested {identity}")
        actor,critic=load_v24(source,device),load_critic(state)
        counters=dict(state["counters"])
        mult,ema,history=state["lr_mult"],state["kl_ema"],list(state["kl_history"])
        for path in logs:
            trim_log(path,counters["update"])
        print(f"resumed {source} at update {counters['update']}",flush=True)
    else:
        if latest_resume(out):
            raise FileExistsError(f"{out} already holds a run, pass --resume auto or a new --out")
        actor=load_v24(cfg.actor_init,device)
        critic=load_critic(torch.load(cfg.critic_init,map_location="cpu",weights_only=False))
        counters=dict(update=0,shop_steps=0,total_decisions=0,episodes=0,tot_wins=0,censored=0,elapsed=0.,
                      first_previews=0.)
        mult,ema,history=1.,None,[]
        for path in logs:
            path.unlink(missing_ok=True)
    side_device=torch.device(cfg.critic_device or cfg.device)
    critic=critic.to(side_device).eval()
    ref=None
    if cfg.ref_kl>0:
        ref=load_v24(cfg.actor_init,device).requires_grad_(False)
    twin=Twin(actor,torch.device(cfg.split)) if cfg.split else None
    fused=device.type=="cuda"
    groups=actor.param_groups(cfg.lr_trunk,cfg.lr_head,cfg.side_scale)
    rates=[g["lr"] for g in groups]
    actor_opt=torch.optim.AdamW(groups,weight_decay=1e-4,fused=fused)
    critic_opt=torch.optim.AdamW(critic.parameters(),lr=cfg.lr_critic,weight_decay=1e-4,fused=fused)
    if state:
        actor_opt.load_state_dict(state["actor_opt"])
        critic_opt.load_state_dict(state["critic_opt"])
    shadow=None
    if cfg.shadow_init:
        blob=state.get("shadow") if state else None
        shadow=Shadow(blob or torch.load(cfg.shadow_init,map_location="cpu",weights_only=False),side_device,cfg,logs[3])
        print(f"shadow critic {shadow.critic.config} {'resumed' if blob else 'starts from '+str(cfg.shadow_init)}",flush=True)
    restore=state["envs"] if state else None
    files=fingerprint()  # Of the code that is running now, even if a file changes during the run.
    del state

    def finished():
        return (counters["shop_steps"]>=cfg.steps
                or (cfg.max_updates is not None and counters["update"]>=cfg.max_updates))

    if finished():
        return counters
    # Overlap only independent work. Once the actor is updated it is read-only until
    # the next full batch arrives. GPU 1 owns the frozen replica and critic. There
    # is no outstanding rollout at the final step or in shadow comparisons.
    pipeline=(cfg.pipeline and twin is not None and side_device==twin.device
              and side_device!=device and side_device.type==device.type=="cuda" and not shadow)
    pending=None
    with (ABPool(cfg.workers,cfg.envs_per_worker,cfg.prefix,restore=restore,polish=cfg.polish) as pool,
          ThreadPoolExecutor(1) as other, ThreadPoolExecutor(1) as prefetch):
        while not finished():
            version=counters["update"]
            mult=min(mult,cfg.lr_max)  # Also right after a resume with a lower limit.
            for group,lr in zip(actor_opt.param_groups,rates,strict=True):
                group["lr"]=lr*mult
            t0=time.perf_counter()
            # roll_s is time waiting for rollout. Log the overlapped part separately.
            overlap_s=0. if pending is None else t0-prefetch_at
            if pending is None:
                buf=collect(pool,actor,critic,cfg.horizon,version,cfg.seed,temp,offset=version*cfg.horizon)
            else:
                buf,pending=pending.result(),None
            t1=time.perf_counter()
            row=critic_audit(critic,buf)
            next_shop=counters["shop_steps"]+buf.shop_steps
            ahead=(pipeline
                   and next_shop<cfg.steps and (cfg.max_updates is None or version+1<cfg.max_updates))
            if not ahead:
                critic_job=other.submit(critic_update,critic,critic_opt,buf.critic_view,cfg,version)
            if twin:
                twin.load(buf)
            err,keep=within_limit(replay(actor,buf,cfg.max_cands_per_microbatch,twin=twin,check_only=True)[:,0],buf,version)
            if keep is not None:
                counters["left_out"]=counters.get("left_out",0)+int((~keep).sum())
            row.update(actor_update(actor,actor_opt,buf,cfg,version,ref,twin,keep))
            saved_envs=None
            if ahead:
                if next_shop//cfg.save_every!=counters["shop_steps"]//cfg.save_every:
                    # Copy the completed horizon before reusing the shared-memory slots.
                    saved_envs=pool.snapshots()
                # The worker's critic pass waits on this exact update. All actor
                # work starts after optimizer.step and uses version + 1.
                torch.cuda.synchronize(device)
                torch.cuda.synchronize(side_device)
                critic_job=other.submit(critic_update,critic,critic_opt,buf.critic_view,cfg,version)
                prefetch_at=time.perf_counter()
                pending=prefetch.submit(collect,pool,actor,critic,cfg.horizon,version+1,cfg.seed,temp,
                                        offset=(version+1)*cfg.horizon,critic_ready=critic_job)
                drift=replay(twin.actor,twin.buf,cfg.max_cands_per_microbatch).to(device)
            else:
                drift=replay(actor,buf,cfg.max_cands_per_microbatch,twin=twin)
            action,plan=drift[:,1],drift[:,2]
            phase=buf.data["phase"]
            kl=float((action+plan).mean())
            row.update(critic_job.result())
            used=mult
            mult,ema=adapt_lr(mult,ema,kl)
            mult=min(mult,cfg.lr_max)
            history=(history+[kl])[-32:]
            if ema>.015:
                print(f"WARNING post-update KL EMA {ema:.4f}, learning rate halved",flush=True)
            t2=time.perf_counter()

            n=len(buf.counts)
            done=[r for r in buf.records if not r.get("censored")]
            bad=[r for r in buf.records if r.get("censored")]
            alive=activity(done)
            if len(done)>=100:  # Too few finished games say nothing about a rate.
                check_activity(alive,counters["first_previews"])
                counters["first_previews"]=counters["first_previews"] or alive["previews"]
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
            row=rounded(dict(counters,**episode_stats(done),**alive,batch_censored=len(bad),pre_lp_err=err,**row,
                prefetched_next=int(ahead),overlap_s=overlap_s,post_kl=kl,post_kl_ema=ema,post_kl_combat=masked_mean(action,phase==0),
                post_kl_shop=masked_mean(action,phase==1),post_kl_other=masked_mean(action,phase==2),
                post_kl_plan=masked_mean(plan,buf.data["pmask"].sum(1)>1),lr_mult=used,lr_mult_next=mult,
                adv_clip_pos=pos,adv_clip_neg=neg,adv_clip_won=won,roll_s=t1-t0,upd_s=t2-t1,
                dec_sps=n/(t2-t0)))
            if shadow:
                shadow.submit(other,buf.critic_view,phase,row,version,stamp)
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
                policy=dict(critic_blob(critic),version="v24",files=files,arch=actor.arch,actor_state=actor.state_dict(),
                            temperatures=list(temp),**stamp)
                atomic_save(out/f"policy_{step:08d}.pt",policy)
                atomic_save(out/f"resume_{step:08d}.pt",dict(policy,identity=identity,
                    actor_opt=actor_opt.state_dict(),critic_opt=critic_opt.state_dict(),
                    shadow=shadow and shadow.blob(),counters=counters,lr_mult=mult,kl_ema=ema,kl_history=history,envs=saved_envs if saved_envs is not None else pool.snapshots(),
                    run_config={k:str(v) for k,v in vars(cfg).items()}))
            del buf,drift,action,plan,phase
            if twin:
                twin.buf=None
    if twin:
        twin.close()
    return counters


def parse(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--actor-init",type=Path,required=True)
    ap.add_argument("--critic-init",type=Path,required=True)
    ap.add_argument("--resume",help="checkpoint path, or 'auto' for the newest one in --out")
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--critic-device",help="update the critic here, in parallel with the actor")
    ap.add_argument("--pipeline",action="store_true",help="precollect with updated actor during GPU 1 audits")
    ap.add_argument("--split",help="a second device that takes half of the actor's update. The result is the same sum")
    ap.add_argument("--shadow-init",type=Path,help="a second critic to train and score beside the one in use")
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--envs-per-worker",type=int,default=10)
    ap.add_argument("--horizon",type=int,default=512)
    ap.add_argument("--steps",type=int,default=10_000_000,help="target shop decisions")
    ap.add_argument("--max-updates",type=int)
    ap.add_argument("--save-every",type=int,default=50_000)
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--prefix",default="S8V24")
    ap.add_argument("--lr-trunk",type=float,default=2e-5)
    ap.add_argument("--lr-head",type=float,default=6e-5)
    ap.add_argument("--lr-max",type=float,default=4.,help="upper limit of the adaptive multiplier. Its lower limit is 0.5")
    ap.add_argument("--polish",action="store_true",help="rearrange jokers and cards for the chosen play")
    ap.add_argument("--side-scale",type=float,default=3.,help="learning rate of the new layers, times --lr-head")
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
