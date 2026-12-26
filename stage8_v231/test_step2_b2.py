"""CPU integration tests: rollout, censoring, calibration, exact resume, evaluation."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import time
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage8_v231 import make_v23_seeds, transport
from stage8_v231.transport import ABPool
from stage8_v231.rollout import collect, configure, uniforms
from stage8_v231.model import BalatroV231Actor, BalatroV231Critic
from stage8_v231.calibrate import calibrate
from stage8_v231.eval import evaluate
from stage8_v231.train import adapt_lr, latest_resume, parse, train
import numpy as np
import torch

TEMP=(.25,.40,.25)


def models():
    configure(True)
    torch.manual_seed(7)
    return BalatroV231Actor().eval(),BalatroV231Critic().eval()


def rollout(workers,envs,horizon=8,prefix="B2ROLL"):
    actor,critic=models()
    with ABPool(workers,envs,prefix) as pool:
        names=list(pool.names)
        buf=collect(pool,actor,critic,horizon,0,17,TEMP)
    if Path("/dev/shm").is_dir():
        left=[x for x in names if (Path("/dev/shm")/x.lstrip("/")).exists()]
        assert not left,left
    return buf


def test_rollout():
    # The same four logical environments, through two processes and then in-process.
    a,b=rollout(2,2),rollout(0,4)
    assert a.policy_version_span==b.policy_version_span==0
    assert len(a.counts)==32
    assert np.array_equal(a.counts,b.counts)
    for k in ("phase","act","pi","old_lp","value","raw_adv","target","adv"):
        assert torch.equal(a.data[k],b.data[k]),k


def test_error_is_not_a_loss():
    actor,critic=models()
    with ABPool(0,4,"B2ERR") as pool:
        def fail(*_):
            raise RuntimeError("injected")
        pool.local[0].games[0].step=fail
        buf=collect(pool,actor,critic,4,0,17,TEMP)
    bad=[r for r in buf.records if r.get("censored")]
    assert len(bad)==1 and "injected" in bad[0]["reason"]
    d=buf.data
    assert float(d["raw_adv"][0])==0 and not bool(d["won"][0])
    assert torch.equal(d["target"][0],d["surv"][0])


def test_truncation_is_not_a_loss():
    limit=transport.MAX_TAPE
    transport.MAX_TAPE=1
    try:
        buf=rollout(0,4,2,"B2TRUNC")
    finally:
        transport.MAX_TAPE=limit
    assert len(buf.records)==8
    assert all(r["reason"]=="truncated" for r in buf.records)
    assert torch.equal(buf.data["target"],buf.data["surv"])
    assert not buf.data["raw_adv"].any()


def test_calibrate(tmp_path):
    rate=(uniforms(17+7931,np.arange(100000),np.zeros(100000))[:,0]<.12).mean()
    assert abs(rate-.12)<.005,rate
    actor,_=models()
    out=tmp_path/"critic.pt"
    # Random-policy games are very short, so the tiny cohort needs a higher rate than 12%.
    report=calibrate(actor,out,games=6,workers=0,envs=4,temp=TEMP,rate=.5,batch=16,epochs=1,
                     validate_every=2)
    rows=json.loads(out.with_suffix(".games.json").read_text())
    assert [r["seed"] for r in rows]==make_v23_seeds("S8V231CAL",6)
    assert report["cohort"]["n"]==6 and report["best"] is not None
    BalatroV231Critic().load_state_dict(torch.load(out,weights_only=False)["critic_state"])


def test_lr_controller():
    assert adapt_lr(1.,None,.001)==(1.15,.001)
    assert adapt_lr(1.,None,.007)==(1.,.007)
    assert adapt_lr(1.,None,.012)==(.8,.012)
    assert adapt_lr(1.,None,.020)==(.5,.020)
    assert adapt_lr(4.,None,.001)[0]==4. and adapt_lr(.5,None,.1)[0]==.5
    assert abs(adapt_lr(1.,.004,.012)[1]-.008)<1e-12


def largest_difference(a,b):
    assert a.keys()==b.keys()
    return max(float((a[k].double()-b[k].double()).abs().max()) for k in a)


def optimizer_tensors(state):
    return {f"{i}.{k}":v for i,s in state["state"].items() for k,v in s.items() if torch.is_tensor(v)}


def test_resume(tmp_path):
    actor,critic=models()
    init=tmp_path/"actor.pt"
    value=tmp_path/"critic_init.pt"
    torch.save(dict(actor_state=actor.state_dict()),init)
    torch.save(dict(critic_state=critic.state_dict()),value)

    def run(name,updates,workers,envs,*extra):
        train(parse(["--out",str(tmp_path/name),"--actor-init",str(init),"--critic-init",str(value),
            "--device","cpu","--strict-fp32","--workers",str(workers),"--envs-per-worker",str(envs),
            "--horizon","8","--minibatch","16","--max-updates",str(updates),*extra]))

    run("full",2,0,4)
    run("split",1,0,4)
    # Restore through worker processes too. Only the total environment count must match.
    run("split",2,2,2,"--resume","auto")
    a,b=(torch.load(latest_resume(tmp_path/x),weights_only=False) for x in ("full","split"))
    assert a["counters"]["update"]==b["counters"]["update"]==2
    for k in ("actor_state","critic_state"):
        assert largest_difference(a[k],b[k])<1e-6,k
    for k in ("actor_opt","critic_opt"):
        assert largest_difference(optimizer_tensors(a[k]),optimizer_tensors(b[k]))<1e-6,k
    assert [e["hash"] for e in a["envs"]]==[e["hash"] for e in b["envs"]]
    assert abs(a["lr_mult"]-b["lr_mult"])<1e-9 and abs(a["kl_ema"]-b["kl_ema"])<1e-9
    assert largest_difference(a["actor_state"],actor.state_dict())>0
    for name in ("full","split"):
        rows=[json.loads(x) for x in (tmp_path/name/"train.jsonl").read_text().splitlines()]
        assert [r["update"] for r in rows]==[1,2]
        assert all(r["pre_lp_err"]<1e-4 for r in rows)
        expected=adapt_lr(1.,None,rows[0]["post_kl"])[0]
        assert abs(rows[0]["lr_mult_next"]-expected)<1e-6
        assert rows[1]["lr_mult"]==rows[0]["lr_mult_next"]


def test_eval(tmp_path):
    actor,_=models()
    r=evaluate(actor,make_v23_seeds("B2EVAL",4),tmp_path/"eval",0,4,TEMP,greedy=True,verify=True)
    assert r["n"]==4 and r["errors"]==r["unverified"]==0


def main():
    tests=[v for k,v in globals().items() if k.startswith("test_")]
    for test in tests:
        start=time.perf_counter()
        if "tmp_path" in test.__code__.co_varnames[:test.__code__.co_argcount]:
            with tempfile.TemporaryDirectory() as directory:
                test(Path(directory))
        else:
            test()
        print(f"PASS {test.__name__} {time.perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
