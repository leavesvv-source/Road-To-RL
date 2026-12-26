"""Fixed-horizon A/B collector, resident ragged minibatches and dual traces."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from .transport import (ABPool, C_COLS, S_COLS, EID, EP, TICK, PHASE, ANTE, LIVE, END, AFTER,
                        CROSS, CENSOR, SHOP, MAX_PLANS, read_json)
from .model import (BalatroV231Actor, collate_ragged_v231, collate_state_v231, two_level_logp,
                    two_level_greedy, sample_ragged)


def configure(strict=False):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest" if strict else "high")


def load_actor(path,device):
    model=BalatroV231Actor()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["actor_state"])
    return model.to(device).eval()


def temp_args(ap):
    for k,t in zip(("combat","shop","other"),(.25,.40,.25)):
        ap.add_argument("--t-"+k,type=float,default=t)
    ap.add_argument("--strict-fp32",action="store_true")


def temperatures(cfg):
    return cfg.t_combat,cfg.t_shop,cfg.t_other


def uniforms(seed,ids,t):
    """Two SplitMix64 streams indexed by logical step, independent of worker timing."""
    with np.errstate(over="ignore"):
        x=(np.asarray(ids,dtype=np.uint64)*np.uint64(0xD1342543DE82EF95)
           +np.asarray(t,dtype=np.uint64)*np.uint64(0x9E3779B97F4A7C15)+np.uint64(seed))
        x=x[:,None]+np.array([0xA24BAED4963EE407,0x9FB21C651E98DF25],np.uint64)
        x=(x^(x>>30))*np.uint64(0xBF58476D1CE4E5B9)
        x=(x^(x>>27))*np.uint64(0x94D049BB133111EB)
        return ((x^(x>>31))>>11).astype(np.float64)*2.**-53


def transfer(arrays,device):
    """Coalesce the group into one pinned transfer. Never revisit host features during PPO."""
    if torch.device(device).type=="cpu":
        return arrays
    sizes=[(x.numel()*x.element_size()+63)//64*64 for x in arrays.values()]
    host=torch.empty(sum(sizes),dtype=torch.uint8,pin_memory=True)
    offset=0
    for x,n in zip(arrays.values(),sizes):
        if x.numel():
            v=x.contiguous().reshape(-1).view(torch.uint8)
            host[offset:offset+len(v)].copy_(v)
        offset+=n
    dev=host.to(device,non_blocking=True)
    return {k:(v[:x.numel()*x.element_size()].view(x.dtype).view(x.shape)
               if x.numel() else torch.empty(x.shape,dtype=x.dtype,device=dev.device))
            for (k,x),v in zip(arrays.items(),dev.split(sizes))}


def action_logp(z,b):
    return two_level_logp(z,b["c_grp"],b["g_state"],b["g_n"],b["temp"],len(b["temp"]))


def plan_logp(actor,cls,chosen,b):
    z=actor.score_plans(cls,chosen,b["plans"],b["pmask"])
    return (z/b["temp"][:,None]).log_softmax(-1)


STATE=("s_num","s_mask","s_slot","s_obj","s_type","hand_idx","hand_n","max_ante_cleared")
ROWS=("phase","temp","plans","pmask","act","pi","old_p","old_lp")
CAND=tuple(k for k in C_COLS if k!="c_plan")


@torch.no_grad()
def infer(actor,views,phase,temp,randoms,greedy=False):
    n=len(views)
    device=next(actor.parameters()).device
    b=collate_ragged_v231(views)
    b["phase"]=torch.from_numpy(phase.copy())
    b["temp"]=torch.from_numpy(np.array(temp,np.float32)[phase])
    b["u"]=torch.from_numpy(randoms)
    # Offsets local to each decision become group-global packed plan offsets.
    counts=np.array([len(v["c_kind"]) for v in views])
    groups=np.array([len(v["g_n"]) for v in views])
    pr=np.concatenate([v["p_ptr"] for v in views])
    pr[:,0]+=np.repeat(np.cumsum([0]+[len(v["p_feat"]) for v in views[:-1]]),counts).astype(np.int32)
    b["pr"]=torch.from_numpy(pr)
    b["pf"]=torch.from_numpy(np.concatenate([v["p_feat"] for v in views]))
    b=transfer(b,device)
    z,cls,emb=actor(b)
    lp=action_logp(z,b)
    a=(two_level_greedy(z,b["c_grp"],b["g_state"],b["g_n"],n) if greedy
       else sample_ragged(lp,b["ptr"],b["u"][:,0]))
    start,lens=b["pr"][a].long().unbind(1)
    j=torch.arange(MAX_PLANS,device=device)
    b["pmask"]=j[None,:]<lens[:,None]
    b["plans"]=b["pf"][start[:,None]+torch.where(b["pmask"],j,0)]
    pl=plan_logp(actor,cls,emb[a],b)
    if greedy:
        p=pl.argmax(1)
    else:
        cs=pl.double().exp().cumsum(1)
        p=(cs<=b["u"][:,1:]*cs[:,-1:]).sum(1).minimum(lens-1)
    b.update(act=a-b["ptr"][:-1],pi=p,old_p=pl.masked_fill(~b["pmask"],0),
             old_lp=lp[a]+pl.gather(1,p[:,None]).flatten(),old_a=lp)
    actions=torch.stack((b["act"],p),1).cpu().numpy()
    return actions,b,counts,groups


def read_group(slots):
    meta=np.concatenate([s.a["meta"] for s in slots])
    recs=[read_json(s.a["result"][i]) for s in slots for i in np.flatnonzero(s.a["meta"][:,[END,CENSOR]].any(1))]
    views=[s.view(i) for s in slots for i in np.flatnonzero(s.a["meta"][:,LIVE])]
    return meta,views,recs


def run_fixed(actor,seeds,workers,envs,temp,seed=17,greedy=False,verify=True,sample_rate=0.):
    """Partition the complete seed list by residue. No first-finish sampling."""
    assert len(set(seeds))==len(seeds)>0 and min(temp)>0
    rows,samples=[],[]
    nf=min(max(1,workers),max(1,(len(seeds)+1)//2))
    envs=min(envs,2*max(1,(len(seeds)+2*nf-1)//(2*nf)))
    with ABPool(nf if workers else 0,envs,seeds=seeds,verify=verify) as pool:
        active=[True,True]
        while any(active):
            for j in range(2):
                if not active[j]:
                    continue
                m,views,done=read_group(pool.wait(j))
                rows.extend(done)
                if not views:
                    active[j]=False
                    continue
                live=m[:,LIVE].astype(bool)
                x=m[live]
                ids=x[:,EID]+pool.total*x[:,EP]
                if sample_rate:
                    keep=uniforms(seed+7931,ids,x[:,TICK])[:,0]<sample_rate
                    for i in np.flatnonzero(keep):
                        f=views[i]
                        obs={k:f[k].copy() for k in (*S_COLS,"hand_tok_idx")}
                        obs["max_ante_cleared"]=f["max_ante_cleared"]
                        samples.append((int(ids[i]),int(x[i,PHASE]),int(x[i,ANTE]),obs))
                a=np.zeros((pool.width,2),np.int32)
                a[live]=infer(actor,views,x[:,PHASE],temp,uniforms(seed,ids,x[:,TICK]),greedy)[0]
                pool.send(j,a)
    by_seed={r["seed"]:r for r in rows}
    assert len(rows)==len(by_seed)==len(seeds)
    return [by_seed[s] for s in seeds],samples


def dual_gae(v,reward,terminal,cross,after,phase,tail_v,tail_s,*,truncated=None,boot_v=None,boot_s=None):
    """Time-major arrays. Censoring cuts both traces but retains the pre-reset value."""
    future=tail_s
    next_v=tail_v
    mac=com=torch.zeros_like(tail_v)
    wins=torch.zeros_like(tail_v,dtype=torch.bool)
    adv=torch.empty_like(v)
    target=v.new_empty((*v.shape,8))
    won=torch.empty_like(terminal)
    level=torch.arange(1,9,device=v.device)
    discount=torch.where(cross>0,.9**cross.float(),1.)
    combat=torch.where(cross>0,discount,.95)
    if truncated is not None:
        assert boot_s is not None and boot_v is not None and not (terminal&truncated).any()
    for t in reversed(range(len(v))):
        end=terminal[t]
        if truncated is not None:
            cut=truncated[t]
            future=torch.where(cut[:,None],boot_s[t],future)
            next_v=torch.where(cut,boot_v[t],next_v)
            mac,com,wins=(x.masked_fill(cut,0) for x in (mac,com,wins))
        delta=reward[t]+next_v.masked_fill(end,0)-v[t]
        mac=delta+discount[t]*mac.masked_fill(end,0)
        com=delta+combat[t]*com.masked_fill(end,0)
        adv[t]=torch.where(phase[t]==0,com,mac)
        future=torch.where(level<=after[t,:,None],1.,future.masked_fill(end[:,None],0))
        target[t]=future
        wins=torch.where(end,after[t]>=8,wins)
        won[t]=wins
        next_v=v[t]
    return adv,target,won


def normalize_adv(raw,phase,won):
    a=torch.empty_like(raw)
    for i in range(3):
        mask=phase==i
        x=raw[mask]
        if not len(x):
            continue
        ref=x if len(x)>=8 else raw
        a[mask]=(x-ref.mean())/ref.std(unbiased=False).clamp_min(1e-4)
    rates=torch.stack(((a>5).float().mean(),(a< -5).float().mean(),
                       ((a.abs()>5)&won).sum()/won.sum().clamp_min(1)))
    return a.clamp(-5,5),rates


def _concat_state(parts):
    width=max(x["s_num"].size(1) for x in parts)
    def pad(x):
        if x.ndim<2 or x.size(1)==width:
            return x
        return F.pad(x,(0,0,0,width-x.size(1)) if x.ndim==3 else (0,width-x.size(1)))
    return {k:torch.cat([pad(b[k]) if k.startswith("s_") else b[k] for b in parts]) for k in STATE}


class ResidentBatch:
    """Rows stay resident; minibatches gather contiguous ragged ranges on the device."""
    def __init__(self,parts,counts,groups,records,version):
        self.records=records
        self.policy_version_span=max(version)-min(version)
        assert self.policy_version_span==0
        self.counts=np.concatenate(counts)
        self.groups=np.concatenate(groups)
        self.device=parts[0]["s_num"].device
        self.state=_concat_state(parts)
        self.data={k:torch.cat([b[k] for b in parts]) for k in ROWS}
        self.c={k:torch.cat([b[k] for b in parts]) for k in (*CAND,"old_a")}
        self.g_n=torch.cat([b["g_n"] for b in parts])
        self.ptr=torch.from_numpy(np.r_[0,self.counts.cumsum()]).to(self.device)
        self.gptr=torch.from_numpy(np.r_[0,self.groups.cumsum()]).to(self.device)

    def chunks(self,ids,limit):
        lengths=self.counts[ids]
        if lengths.max()>limit:
            raise ValueError("microbatch budget smaller than one decision")
        total=lengths.cumsum()
        i=0
        while i<len(ids):
            j=total.searchsorted((total[i-1] if i else 0)+limit,side="right")
            yield ids[i:j]
            i=j

    def gather(self,indices):
        ids=torch.as_tensor(indices,device=self.device)
        b={k:x[ids] for k,x in self.state.items()}
        b.update({k:x[ids] for k,x in self.data.items()})
        def ranges(ptr,n):
            starts=ptr[ids]
            sizes=ptr[ids+1]-starts
            new=F.pad(sizes.cumsum(0),(1,0))
            st=torch.repeat_interleave(sizes,output_size=int(n))
            old=torch.arange(int(n),device=self.device)+(starts-new[:-1])[st]
            return new,st,old
        ptr,st,ci=ranges(self.ptr,self.counts[indices].sum())
        gp,gs,gi=ranges(self.gptr,self.groups[indices].sum())
        b.update({k:x[ci] for k,x in self.c.items()})
        b.update(ptr=ptr,g_ptr=gp,c_state=st,g_state=gs,g_n=self.g_n[gi])
        b["c_grp"]+=gp[:-1][st]
        first=b["g_n"].cumsum(0)-b["g_n"]
        b["m_first"]=first[b["c_proj"][first]>=2]
        for k in range(5):
            b[f"proj{k}"]=torch.where(b["c_proj"]==k)[0]
        return b


@torch.no_grad()
def collect(pool,actor,critic,horizon,version,seed,temp,*,offset=None):
    assert horizon>0 and min(temp)>0
    device=next(actor.parameters()).device
    actor.eval()
    critic.eval()
    parts,counts,groups,records,versions=[],[],[],[],[]
    t0=version*horizon if offset is None else offset
    transitions=np.empty((horizon,pool.total,5),np.float32)
    fingerprint=tuple(p._version for p in actor.parameters())
    for t in range(horizon+1):
        tail=[]
        for j in range(2):
            slots=pool.wait(j)
            meta,views,recs=read_group(slots)
            assert len(views)==pool.width
            if t:
                records.extend(recs)
                dest=transitions[t-1,j*pool.width:(j+1)*pool.width]
                dest[:,0]=np.concatenate([s.a["rew"] for s in slots])
                dest[:,1:]=meta[:,[END,CROSS,AFTER,CENSOR]]
            if t==horizon:
                tail.extend(views)
                continue
            randoms=uniforms(seed,meta[:,EID],t0+t)
            acts,b,nc,ng=infer(actor,views,meta[:,PHASE],temp,randoms)
            pool.send(j,acts,save=t==horizon-1)
            versions.append(version)
            b["c_grp"]-=b["g_ptr"][:-1][b["c_state"]]
            parts.append({k:b[k] for k in (*STATE,*ROWS,*CAND,"old_a","g_n")})
            counts.append(nc)
            groups.append(ng)
    assert fingerprint==tuple(p._version for p in actor.parameters())
    buf=ResidentBatch(parts,counts,groups,records,versions)
    parts.clear()
    # No critic inference in the policy sampling loop.
    values,probs=[],[]
    for i in range(0,len(buf.counts),2048):
        v,s,_=critic({k:x[i:i+2048] for k,x in buf.state.items()})
        values.append(v)
        probs.append(s)
    tv,ts,_=critic(collate_state_v231(tail,device))
    data=buf.data
    data.update(value=torch.cat(values),surv=torch.cat(probs))
    reward,term,cross,after,cut=torch.from_numpy(transitions).to(device).unbind(-1)
    phase=data["phase"].view_as(reward)
    # A censored step bootstraps from its own state, so it carries no win or loss signal.
    v=data["value"].view_as(reward)
    a,y,w=dual_gae(v,reward,term.bool(),cross,after,phase,tv,ts,truncated=cut.bool(),
                   boot_v=v,boot_s=data["surv"].view(horizon,pool.total,8))
    adv,buf.rates=normalize_adv(a,phase,w)
    data.update(target=y.flatten(0,1),adv=adv.flatten(),won=w.flatten(),raw_adv=a.flatten())
    buf.shop_steps=int((phase==1).sum())
    return buf
