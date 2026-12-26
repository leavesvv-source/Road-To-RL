"""CPU checks of the V2.4 loop: worker layout, dead-feature guard, learning rates, exact resume, graft play."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import torch
from stage8_v231 import eval as old_eval, make_v23_seeds
from stage8_v231.model import BalatroV231Actor
from stage8_v231.rollout import configure
from stage8_v24 import eval as new_eval, train as T, transport
from stage8_v24.critic2x2 import CriticV24
from stage8_v24.model_v24 import load_v24
from stage8_v24.rollout import collect
from stage8_v24.transport import ABPool

TEMP=(.35,.50,.30)
SPEC=(32,1,True,False)


def files(folder):
    """A random V2.3.1 actor, and a small critic in the format that critic2x2 saves."""
    configure(True)
    torch.manual_seed(7)
    actor,critic=folder/"actor.pt",folder/"critic.pt"
    torch.save(dict(actor_state=BalatroV231Actor().state_dict()),actor)
    torch.save(dict(critic_state=CriticV24(*SPEC).state_dict(),config=SPEC),critic)
    return actor,critic


def run(folder,name,updates,workers,envs,*extra):
    """Trains with polish on, so that a resume is checked with it too."""
    actor,critic=folder/"actor.pt",folder/"critic.pt"
    T.train(T.parse(["--out",str(folder/name),"--actor-init",str(actor),"--critic-init",str(critic),
        "--device","cpu","--strict-fp32","--workers",str(workers),"--envs-per-worker",str(envs),
        "--horizon","8","--minibatch","16","--max-updates",str(updates),"--polish",*extra]))


def tensors(state):
    return {f"{i}.{k}":v for i,s in state["state"].items() for k,v in s.items() if torch.is_tensor(v)}


def gap(a,b):
    assert a.keys()==b.keys()
    return max(float((a[k].double()-b[k].double()).abs().max()) for k in a)


def off(folder,a,b):
    """Distance between two trained actors as a share of how far they moved. Adam turns a gradient that is zero in
    theory into full steps of rounding noise, and GPU sums are not reproducible, so single entries may differ."""
    flat=lambda s:torch.cat([s[k].reshape(-1).double() for k in sorted(s)])
    start=flat(load_v24(folder/"actor.pt","cpu").state_dict())
    x,y=flat(a["actor_state"]),flat(b["actor_state"])
    return float((x-y).norm()/(x-start).norm())


def test_worker_layout(folder):
    """The same four games through two processes and then in-process."""
    actor,critic=files(folder)
    actor,critic=load_v24(actor,"cpu"),CriticV24(*SPEC).eval()
    bufs=[]
    for workers,envs in ((2,2),(0,4)):
        with ABPool(workers,envs,"V24ROLL") as pool:
            bufs.append(collect(pool,actor,critic,8,0,17,TEMP))
    a,b=bufs
    assert np.array_equal(a.counts,b.counts)
    for k in ("phase","act","pi"):
        assert torch.equal(a.data[k],b.data[k]),k
    for k in ("old_lp","value","raw_adv","target","adv"):  # Batches differ, so sums round differently.
        assert float((a.data[k]-b.data[k]).abs().max())<1e-5,k
    every=np.arange(len(a.counts))
    x,y=a.gather(every),b.gather(every)
    for k in ("c_extra","power","c_num","c_grp","g_n","c_sel","s_num","ptr","g_state"):
        assert torch.equal(x[k],y[k]),k
    assert max(float(T.replay(actor,buf,10**6)[:,0].abs().max()) for buf in bufs)<1e-5
    batch=a.gather(np.array([5,2,9]))
    assert torch.equal(batch["power"],batch["c_extra"][batch["ptr"][:-1],-8:]),"critic and actor inputs disagree"
    assert bool(batch["c_extra"].any())


def test_update_gradients(folder):
    """Table lookups and length-sorted pieces must leave the V2.3.1 update unchanged."""
    path,critic=files(folder)
    actor,critic=load_v24(path,"cpu"),CriticV24(*SPEC).eval()
    with ABPool(0,6,"V24GRAD") as pool:
        buf=collect(pool,actor,critic,12,0,17,TEMP)
    def grads(forward,pieces):
        actor.zero_grad()
        critic.zero_grad()
        for ids in pieces:
            b,w=buf.gather(ids),len(ids)/len(buf.counts)
            _,_,joint,outer,_=T.policy_terms(forward,b)
            (((joint*b["adv"]).mean()-.01*outer.mean())*w).backward()
            (T.survival_loss(critic(b)[2],b["target"])*w).backward()
        return {k:p.grad.clone() for m in (actor,critic) for k,p in m.named_parameters() if p.grad is not None}
    class Old:
        score_plans=staticmethod(actor.score_plans)
        def __call__(self,b):
            return BalatroV231Actor.forward_actions_ragged(actor,b)
    every=np.arange(len(buf.counts))
    old=grads(Old(),[every])
    new=grads(actor,buf.chunks(buf.by_length(every),10**6,len(every)//4))
    assert old.keys()==new.keys()
    # Some gradients are zero in theory (a bias shared by all actions), so the scale includes the whole norm.
    total=float(torch.stack([g.norm() for g in old.values()]).norm())
    worst=max((float((old[k]-new[k]).norm()/(old[k].norm()+1e-3*total)),k) for k in old)
    assert worst[0]<1e-4,worst
    z=[f(buf.gather(every))[0] for f in (Old(),actor)]
    assert torch.equal(*z)


def test_stuck_game(folder):
    """A board without any legal action, or with none but moving jokers, ends the game as a loss, in evaluation too."""
    real,path=transport.raw_legal_actions,files(folder)[0]
    for name,left in (("none",[]),("jokers",[["SwapJokersRight",0]])):
        seen=[0]
        def none_left(g):
            seen[0]+=1
            return left if seen[0]==40 else real(g)
        transport.raw_legal_actions=none_left
        try:
            new_eval.evaluate(load_v24(path,"cpu"),make_v23_seeds("V24STUCK",4),folder/name,0,2,TEMP,True)
        finally:
            transport.raw_legal_actions=real
        rows=json.loads((folder/name/"games.json").read_text())
        stuck=[r for r in rows if r.get("stuck")]
        assert len(rows)==4 and len(stuck)==1 and not stuck[0]["won"] and all(r["verified"] for r in rows),name


def test_guard(folder):
    good=[dict(shops=10,lifted=10,fights=10,foreseen=10,previews=60)]
    T.check_activity(T.activity(good),6.)
    for bad in (dict(lifted=5),dict(foreseen=8),dict(previews=20)):
        try:
            T.check_activity(T.activity([dict(good[0],**bad)]),6.)
        except RuntimeError:
            continue
        raise AssertionError(f"not caught: {bad}")


def test_resume(folder):
    files(folder)
    run(folder,"full",2,0,4)
    run(folder,"split",1,0,4)
    shutil.copytree(folder/"split",folder/"moved")
    run(folder,"split",2,0,4,"--resume","auto")
    run(folder,"moved",2,2,2,"--resume","auto")
    a,b,c=(torch.load(T.latest_resume(folder/x),weights_only=False) for x in ("full","split","moved"))
    # The same layout resumes exactly. Other batch sizes round differently, and Adam enlarges that noise
    # where the true gradient is zero, as for a bias shared by all actions.
    for other,limit in ((b,0),(c,3e-5)):
        for k in ("actor_state","critic_state"):
            assert gap(a[k],other[k])<=limit,(k,gap(a[k],other[k]))
        for k in ("actor_opt","critic_opt"):
            assert gap(tensors(a[k]),tensors(other[k]))<=limit,k
        assert [(e["hash"],e["stats"]) for e in a["envs"]]==[(e["hash"],e["stats"]) for e in other["envs"]]
        assert a["files"]==other["files"]
    rows=[json.loads(x) for x in (folder/"split"/"train.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows]==[1,2] and all(r["pre_lp_err"]<1e-4 for r in rows)
    lr=[g["lr"] for g in a["actor_opt"]["param_groups"]]
    assert np.allclose(lr,np.array((2e-5,6e-5,1.8e-4))*rows[1]["lr_mult"]),f"side layers lost their rate: {lr}"
    first=torch.load(folder/"actor.pt",weights_only=False)["actor_state"]
    assert float(a["actor_state"]["side.2.weight"].abs().max())>0,"the side input never trained"
    assert any(not torch.equal(v,a["actor_state"][k]) for k,v in first.items())


def test_left_out(folder):
    """The actor never trains on a decision over the logp limit, and trains on all others. A large, NaN or common error stops the run."""
    path,_=files(folder)
    actor=load_v24(path,"cpu")
    with ABPool(0,6,"V24LEFT") as pool:
        buf=collect(pool,actor,CriticV24(*SPEC).eval(),12,0,17,TEMP)
    cfg=T.parse(["--out","x","--actor-init","x","--critic-init","x","--minibatch","24"])
    n=len(buf.counts)
    change=torch.zeros(n,device=buf.device)
    assert T.within_limit(change,buf,0)==(0.,None)
    change[7]=-2e-4
    err,keep=T.within_limit(change,buf,0)
    assert abs(err-2e-4)<1e-9 and np.flatnonzero(~keep).tolist()==[7]
    for bad in ({7:2e-3},{7:float("nan")},{7:1.5e-4,8:-1.5e-4}):
        wrong=torch.zeros(n,device=buf.device)
        for i,x in bad.items():
            wrong[i]=x
        try:
            T.within_limit(wrong,buf,0)
        except T.LogpMismatch:
            continue
        raise AssertionError(f"not stopped: {bad}")

    class Keep:
        """Records gradients and moves nothing."""
        def __init__(self,net):
            self.net,self.seen=net,[]
        def zero_grad(self,set_to_none=True):
            self.net.zero_grad(set_to_none=True)
        def step(self):
            self.seen.append(torch.cat([p.grad.reshape(-1).double() for p in self.net.parameters() if p.grad is not None]))
    def grads(mask,poison=None):
        old=buf.data["adv"].clone()
        if poison is not None:
            buf.data["adv"][7]=poison
        opt=Keep(actor)
        T.actor_update(actor,opt,buf,cfg,0,keep=mask)
        buf.data["adv"].copy_(old)
        return opt.seen
    far=lambda a,b:max(float((x-y).norm()/x.norm()) for x,y in zip(a,b,strict=True))
    every=grads(None)
    assert far(every,grads(np.ones(n,bool)))<1e-6,"a full mask changed the update"
    assert far(every,grads(None,50.))>1e-2,"the poisoned decision has no effect without the mask"
    assert far(grads(keep),grads(keep,50.))<1e-6,"a decision over the limit reached the gradient"

    real,calls=T.replay,[]
    def replay(net,batch,limit,*k,**kw):
        out=real(net,batch,limit,*k,**kw)
        if not calls:
            out[len(out)//2,0]=2e-4
        calls.append({k:v.clone() for k,v in net.state_dict().items()})
        return out
    try:
        T.replay=replay
        run(folder,"hit",1,0,4)
    finally:
        T.replay=real
    assert len(calls)==2 and gap(*calls)>0,"one check, one update on the same batch, one KL measurement"
    run(folder,"hit",2,0,4,"--resume","auto")
    state=torch.load(T.latest_resume(folder/"hit"),weights_only=False)
    assert (state["counters"]["update"],state["counters"]["left_out"])==(2,1)


def test_shadow_critic(folder):
    """A second critic must leave the run bit-identical, resume exactly, and never stop the training."""
    files(folder)
    spec=(64,2,True,False)
    torch.save(dict(critic_state=CriticV24(*spec).state_dict(),config=spec),folder/"shadow.pt")
    extra=("--shadow-init",str(folder/"shadow.pt"))
    run(folder,"plain",3,0,4)
    run(folder,"whole",3,0,4,*extra)
    run(folder,"parts",1,0,4)  # The shadow may join a run that began without one.
    run(folder,"parts",2,0,4,"--resume","auto",*extra)
    run(folder,"parts",3,0,4,"--resume","auto",*extra)
    load=lambda x:torch.load(T.latest_resume(folder/x),weights_only=False)
    plain,whole,parts=map(load,("plain","whole","parts"))
    for other in (whole,parts):
        for k in ("actor_state","critic_state"):
            assert gap(plain[k],other[k])==0,k
        assert [e["hash"] for e in plain["envs"]]==[e["hash"] for e in other["envs"]]
    assert plain["shadow"] is None and tuple(whole["shadow"]["config"])==spec
    rows=lambda x:[json.loads(y) for y in (folder/x/"shadow.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows("whole")]==[1,2,3] and [r["update"] for r in rows("parts")]==[2,3]
    main_rows=[json.loads(y) for y in (folder/"whole"/"train.jsonl").read_text().splitlines()]
    assert all(a["main_pre_bce"]==b["pre_bce"] and a["pre_bce"]!=b["pre_bce"] for a,b in zip(rows("whole"),main_rows))
    run(folder,"joined",2,0,4,*extra)
    run(folder,"joined",3,0,4,"--resume","auto",*extra)
    again=load("joined")["shadow"]
    assert gap(whole["shadow"]["critic_state"],again["critic_state"])==0
    assert gap(tensors(whole["shadow"]["opt"]),tensors(again["opt"]))==0
    real=T.Shadow.round
    T.Shadow.round=lambda *a:1/0
    try:
        run(folder,"broken",3,0,4,*extra)
    finally:
        T.Shadow.round=real
    broken=load("broken")
    assert broken["shadow"] is None and gap(plain["actor_state"],broken["actor_state"])==0


def test_two_devices(folder):
    """The critic may live on another device than the actor. The run must not change, also after a resume."""
    if not torch.cuda.is_available():
        print("no GPU, test_two_devices skipped")
        return
    files(folder)
    run(folder,"one",2,0,4,"--device","cuda:0")
    run(folder,"two",1,0,4,"--device","cuda:0","--critic-device","cpu")
    run(folder,"two",2,0,4,"--device","cuda:0","--critic-device","cpu","--resume","auto")
    a,b=(torch.load(T.latest_resume(folder/x),weights_only=False,map_location="cpu") for x in ("one","two"))
    assert [e["hash"] for e in a["envs"]]==[e["hash"] for e in b["envs"]]
    assert gap(a["critic_state"],b["critic_state"])<1e-4
    assert off(folder,a,b)<.02,off(folder,a,b)
    rows=[json.loads(x) for x in (folder/"two"/"train.jsonl").read_text().splitlines()]
    assert len(rows)==2 and all(r["pre_lp_err"]<1e-4 and r["critic_loss"]>0 and r["actor_steps"]>0 for r in rows)


def test_split_update(folder):
    """Half of the actor's update on another device: the same games, gradients and steps, also after a resume."""
    if not torch.cuda.is_available():
        print("no GPU, test_split_update skipped")
        return
    path,_=files(folder)
    other="cuda:1" if torch.cuda.device_count()>1 else "cpu"
    class Keep:
        """Records gradients and moves nothing."""
        def __init__(self,net):
            self.net,self.seen=net,[]
        def zero_grad(self,set_to_none=True):
            self.net.zero_grad(set_to_none=True)
        def step(self):
            self.seen.append(torch.cat([p.grad.reshape(-1).double() for p in self.net.parameters() if p.grad is not None]))
    actor,critic=load_v24(path,"cuda:0"),CriticV24(*SPEC).to(other).eval()
    with ABPool(0,6,"V24SPLIT") as pool:
        buf=collect(pool,actor,critic,12,0,17,TEMP)
    cfg=T.parse(["--out","x","--actor-init","x","--critic-init","x","--minibatch","24"])
    twin=T.Twin(actor,torch.device(other))
    twin.load(buf)
    one,two=Keep(actor),Keep(actor)
    T.actor_update(actor,one,buf,cfg,0)
    T.actor_update(actor,two,buf,cfg,0,None,twin)
    mask=np.arange(len(buf.counts))%9!=4  # The same with decisions left out.
    T.actor_update(actor,one,buf,cfg,0,keep=mask)
    T.actor_update(actor,two,buf,cfg,0,None,twin,mask)
    worst=max(float((x-y).norm()/x.norm()) for x,y in zip(one.seen,two.seen,strict=True))
    drift=float((T.replay(actor,buf,10**6)-T.replay(actor,buf,10**6,twin=twin)).abs().max())
    twin.close()
    assert len(one.seen)>=12 and worst<2e-5 and drift<5e-5,(worst,drift)

    run(folder,"one",2,0,4,"--device","cuda:0","--critic-device",other)
    run(folder,"two",1,0,4,"--device","cuda:0","--critic-device",other,"--split",other)
    run(folder,"two",2,0,4,"--device","cuda:0","--critic-device",other,"--split",other,"--resume","auto")
    a,b=(torch.load(T.latest_resume(folder/x),weights_only=False,map_location="cpu") for x in ("one","two"))
    assert [e["hash"] for e in a["envs"]]==[e["hash"] for e in b["envs"]]
    assert gap(a["critic_state"],b["critic_state"])<1e-4
    moved=off(folder,a,b)
    assert moved<.02,moved
    p,q=([json.loads(l) for l in (folder/k/"train.jsonl").read_text().splitlines()] for k in ("one","two"))
    assert len(p)==len(q)==2
    for m,n in zip(p,q):
        assert m["actor_steps"]==n["actor_steps"]>0 and m["shop_steps"]==n["shop_steps"] and n["pre_lp_err"]<1e-4
        assert abs(m["post_kl"]-n["post_kl"])<=1e-4+.01*m["post_kl"]
    print(f"split on {other}: gradients {worst:.1e}, replay {drift:.1e}, parameters {moved:.1e} of the movement")


def test_graft_plays_alike(folder):
    """Whole games of the grafted actor must match V2.3.1 move for move."""
    actor,_=files(folder)
    seeds=make_v23_seeds("V24GRAFT",12)
    from stage8_v231.rollout import load_actor
    for greedy in (True,False):
        old_eval.evaluate(load_actor(actor,"cpu"),seeds,folder/"old",0,6,TEMP,greedy)
        new_eval.evaluate(load_v24(actor,"cpu"),seeds,folder/"new",0,6,TEMP,greedy)
        a,b=(json.loads((folder/x/"games.json").read_text()) for x in ("old","new"))
        for x,y in zip(a,b,strict=True):
            assert (x["seed"],x["final_hash"],x["decisions"])==(y["seed"],y["final_hash"],y["decisions"]),x["seed"]


def main():
    for name,test in list(globals().items()):
        if name.startswith("test_"):
            start=time.perf_counter()
            with tempfile.TemporaryDirectory() as folder:
                test(Path(folder))
            print(f"PASS {name} {time.perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
