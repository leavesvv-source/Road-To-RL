"""V2.3.1 collector with the V2.4 side inputs. Pure helpers are shared, not copied."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from .transport import (ABPool, C_COLS, S_COLS, EID, EP, TICK, PHASE, ANTE, LIVE, END, AFTER,
                        CROSS, CENSOR, SHOP, MAX_PLANS, read_json)
from stage8_v231.model import collate_ragged_v231, collate_state_v231, two_level_greedy, sample_ragged
from stage8_v231.rollout import (action_logp, configure, dual_gae, normalize_adv, plan_logp, temp_args,
                                 temperatures, transfer, uniforms)
from stage8_v24.score_lift import DIM


STATE=("s_num","s_mask","s_slot","s_obj","s_type","hand_idx","hand_n","max_ante_cleared","power")
ROWS=("phase","temp","plans","pmask","act","pi","old_p","old_lp")
CAND=tuple(k for k in C_COLS if k!="c_plan")


def power_of(views):
    """The build state of each decision. Every candidate row of a decision carries the same copy."""
    return torch.from_numpy(np.stack([v["c_extra"][0,-DIM:] for v in views]))


@torch.no_grad()
def infer(actor,views,phase,temp,randoms,greedy=False):
    n=len(views)
    device=next(actor.parameters()).device
    b=collate_ragged_v231(views)
    b["c_extra"]=torch.from_numpy(np.concatenate([v["c_extra"] for v in views]))
    if not greedy:
        b["power"]=power_of(views)
    b["phase"]=torch.from_numpy(phase.copy())
    b["temp"]=torch.from_numpy(np.array(temp,np.float32)[phase])
    if not greedy:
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
    if not greedy:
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
        return torch.stack((a-b["ptr"][:-1],p),1).cpu().numpy(),b,counts,groups
    else:
        cs=pl.double().exp().cumsum(1)
        p=(cs<=b["u"][:,1:]*cs[:,-1:]).sum(1).minimum(lens-1)
    b.update(act=a-b["ptr"][:-1],pi=p,old_p=pl.masked_fill(~b["pmask"],0),
             old_lp=lp[a]+pl.gather(1,p[:,None]).flatten(),old_a=lp)
    actions=torch.stack((b["act"],p),1).cpu().numpy()
    return actions,b,counts,groups


def finished(slot):
    return [read_json(slot.a["result"][i]) for i in np.flatnonzero(slot.a["meta"][:,[END,CENSOR]].any(1))]


def read_slots(slots):
    return (np.concatenate([s.a["meta"] for s in slots]),
            [s.view(i) for s in slots for i in np.flatnonzero(s.a["meta"][:,LIVE])])


def run_fixed(actor,seeds,workers,envs,temp,seed=17,greedy=False,verify=True,sample_rate=0.,polish=False):
    """Partition the complete seed list by residue. No first-finish sampling."""
    assert len(set(seeds))==len(seeds)>0 and min(temp)>0
    rows,samples=[],[]
    nf=min(max(1,workers),max(1,(len(seeds)+1)//2))
    envs=min(envs,2*max(1,(len(seeds)+2*nf-1)//(2*nf)))
    with ABPool(nf if workers else 0,envs,seeds=seeds,verify=verify,polish=polish) as pool:
        over=np.zeros_like(pool.ready)
        while not over.all():
            batch=[]
            for j,i in pool.fresh(over,pool.least):
                rows.extend(finished(pool.slots[j][i]))
                over[j,i]=not pool.slots[j][i].a["meta"][:,LIVE].any()
                if not over[j,i]:
                    batch.append((j,i))
            if not batch:
                continue
            m,views=read_slots([pool.slots[j][i] for j,i in batch])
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
            a=np.zeros((len(m),2),np.int32)
            a[live]=infer(actor,views,x[:,PHASE],temp,None if greedy else uniforms(seed,ids,x[:,TICK]),greedy)[0]
            for k,(j,i) in enumerate(batch):
                pool.send(j,i,a[k*pool.n:(k+1)*pool.n])
    by_seed={r["seed"]:r for r in rows}
    assert len(rows)==len(by_seed)==len(seeds)
    return [by_seed[s] for s in seeds],samples


def _concat_state(parts):
    width=max(x["s_num"].size(1) for x in parts)
    def pad(x):
        if x.ndim<2 or x.size(1)==width:
            return x
        return F.pad(x,(0,0,0,width-x.size(1)) if x.ndim==3 else (0,width-x.size(1)))
    return {k:torch.cat([pad(b[k]) if k.startswith("s_") else b[k] for b in parts]) for k in STATE}


class States:
    """State inputs and critic targets, on the critic's own device."""
    def __init__(self,state,lengths):
        self.state,self.lengths,self.target=state,lengths,None
        self.device=state["s_num"].device

    def by_length(self,ids):
        """The same decisions, short states first, so that each chunk needs little padding."""
        return ids[np.argsort(self.lengths[ids],kind="stable")]

    def states(self,indices):
        """The inputs of these decisions, padded to the longest of them."""
        ids,width=torch.as_tensor(indices,device=self.device),int(self.lengths[indices].max())
        return {k:x[ids,:width] if k.startswith("s_") else x[ids] for k,x in self.state.items()}

    def to(self,device):
        return self if device==self.device else States({k:x.to(device) for k,x in self.state.items()},self.lengths)


class ResidentBatch(States):
    """Rows stay resident; minibatches gather contiguous ragged ranges on the device.

    Decisions arrive in any order. rows[k] is the (step, env) row of the k-th arrival. Per-decision data
    is sorted by row, and candidates stay where they arrived.
    """
    def __init__(self,parts,counts,groups,rows,records):
        self.records=records
        self.device=parts[0]["s_num"].device
        self.target=None
        order=np.argsort(np.concatenate(rows))
        put=lambda x:torch.from_numpy(x).to(self.device)
        def layout(sizes):
            sizes=np.concatenate(sizes)
            return sizes[order],put((sizes.cumsum()-sizes)[order]),put(sizes[order])
        self.counts,self.c_start,self.c_size=layout(counts)
        self.groups,self.g_start,self.g_size=layout(groups)
        order=put(order)
        self.state={k:x[order] for k,x in _concat_state(parts).items()}
        self.data={k:torch.cat([b[k] for b in parts])[order] for k in ROWS}
        self.c={k:torch.cat([b[k] for b in parts]) for k in (*CAND,"old_a")}
        self.g_n=torch.cat([b["g_n"] for b in parts])
        self.lengths=self.state["s_mask"].sum(1).cpu().numpy()

    def chunks(self,ids,limit,rows=None):
        """Consecutive pieces of ids with at most `limit` candidates and `rows` decisions."""
        sizes=self.counts[ids]
        if sizes.max()>limit:
            raise ValueError("microbatch budget smaller than one decision")
        total=sizes.cumsum()
        i=0
        while i<len(ids):
            j=int(total.searchsorted((total[i-1] if i else 0)+limit,side="right"))
            if rows:
                j=min(j,i+rows)
            yield ids[i:j]
            i=j

    def gather(self,indices):
        ids=torch.as_tensor(indices,device=self.device)
        b=self.states(indices)
        b.update({k:x[ids] for k,x in self.data.items()})
        def ranges(start,size,n):
            starts,sizes=start[ids],size[ids]
            new=F.pad(sizes.cumsum(0),(1,0))
            st=torch.repeat_interleave(sizes,output_size=int(n))
            old=torch.arange(int(n),device=self.device)+(starts-new[:-1])[st]
            return new,st,old
        ptr,st,ci=ranges(self.c_start,self.c_size,self.counts[indices].sum())
        gp,gs,gi=ranges(self.g_start,self.g_size,self.groups[indices].sum())
        b.update({k:x[ci] for k,x in self.c.items()})
        b.update(ptr=ptr,g_ptr=gp,c_state=st,g_state=gs,g_n=self.g_n[gi])
        b["c_grp"]+=gp[:-1][st]
        first=b["g_n"].cumsum(0)-b["g_n"]
        b["m_first"]=first[b["c_proj"][first]>=2]
        for k in range(5):
            b[f"proj{k}"]=torch.where(b["c_proj"]==k)[0]
        return b


@torch.no_grad()
def collect(pool,actor,critic,horizon,version,seed,temp,*,offset=None,critic_ready=None):
    assert horizon>0 and min(temp)>0
    device=next(actor.parameters()).device
    actor.eval()
    if critic_ready is None:
        critic.eval()
    parts,counts,groups,places,records=[],[],[],[],[]
    t0=version*horizon if offset is None else offset
    n=pool.n
    transitions=np.empty((horizon,pool.total,5),np.float32)
    clock=np.zeros(pool.ready.shape,np.int64)
    over=np.zeros(pool.ready.shape,bool)
    fingerprint=tuple(p._version for p in actor.parameters())
    # Every env takes exactly `horizon` steps. Its random numbers depend only on env and step, so groups
    # are served as they arrive and no worker waits for the slowest one.
    while not over.all():
        batch=[]
        for j,i in pool.fresh(over,pool.least):
            slot,t=pool.slots[j][i],clock[j,i]
            if t:
                first=j*pool.width+i*n
                step=transitions[t-1,first:first+n]
                step[:,0]=slot.a["rew"]
                step[:,1:]=slot.a["meta"][:,[END,CROSS,AFTER,CENSOR]]
                records.extend(((t,first+k),r) for k,r in enumerate(finished(slot)))
            if t==horizon:
                over[j,i]=True
            else:
                batch.append((j,i))
        if not batch:
            continue
        meta,views=read_slots([pool.slots[j][i] for j,i in batch])
        assert len(views)==len(meta)
        t=np.repeat([clock[x] for x in batch],n)
        acts,b,nc,ng=infer(actor,views,meta[:,PHASE],temp,uniforms(seed,meta[:,EID],t0+t))
        for k,(j,i) in enumerate(batch):
            pool.send(j,i,acts[k*n:(k+1)*n],save=clock[j,i]==horizon-1)
            clock[j,i]+=1
        b["c_grp"]-=b["g_ptr"][:-1][b["c_state"]]
        parts.append({k:b[k] for k in (*STATE,*ROWS,*CAND,"old_a","g_n")})
        counts.append(nc)
        groups.append(ng)
        places.append(t*pool.total+meta[:,EID])
    assert fingerprint==tuple(p._version for p in actor.parameters())
    records=[r for _,r in sorted(records,key=lambda x:x[0])]
    buf=ResidentBatch(parts,counts,groups,places,records)
    parts.clear()
    # No critic inference in the policy sampling loop.
    if critic_ready is not None:
        critic_ready.result()
        critic.eval()
    buf.critic_view=view=buf.to(next(critic.parameters()).device)
    rows=buf.by_length(np.arange(len(buf.counts)))
    out=[[x.to(device) for x in critic(view.states(rows[i:i+2048]))[:2]] for i in range(0,len(rows),2048)]
    back=torch.from_numpy(np.argsort(rows)).to(device)
    values,probs=(torch.cat(x)[back] for x in zip(*out))
    _,tail=read_slots([s for group in pool.slots for s in group])
    last=collate_state_v231(tail,view.device)
    last["power"]=power_of(tail).to(view.device)
    tv,ts=(x.to(device) for x in critic(last)[:2])
    data=buf.data
    data.update(value=values,surv=probs)
    reward,term,cross,after,cut=torch.from_numpy(transitions).to(device).unbind(-1)
    phase=data["phase"].view_as(reward)
    # A censored step bootstraps from its own state, so it carries no win or loss signal.
    v=data["value"].view_as(reward)
    a,y,w=dual_gae(v,reward,term.bool(),cross,after,phase,tv,ts,truncated=cut.bool(),
                   boot_v=v,boot_s=data["surv"].view(horizon,pool.total,8))
    adv,buf.rates=normalize_adv(a,phase,w)
    view.target=y.flatten(0,1).to(view.device)
    data.update(target=y.flatten(0,1),adv=adv.flatten(),won=w.flatten(),raw_adv=a.flatten())
    buf.shop_steps=int((phase==1).sum())
    return buf
