"""Lockstep equivalence on real games, plus the cost of each suspected primitive."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import tempfile
import time
import numpy as np
import stage8_v231.features as F
from stage8.hand_order import _shadow, public_obs
from stage8_v231 import make_v23_seeds
from stage8_v231.eval import evaluate
from stage8_v231.rollout import configure, load_actor, temp_args, temperatures
from stage8_v24 import fast_plan as FP


def compare(ref,fast):
    for k in ("cert","best","selected","swaps"):
        np.testing.assert_array_equal(getattr(ref.batch,k),getattr(fast.batch,k),err_msg=k)
    np.testing.assert_array_equal(ref.rows,fast.rows)
    assert ref.checked==fast.checked and ref.proofs==fast.proofs
    assert ref.meter.used==fast.meter.used and ref.meter.cache==fast.meter.cache
    if ref.meter.base is not None:
        # The reference only touches clones. Equal hashes prove the fast board is unmodified.
        assert ref.meter.base.state_hash()==fast.meter.base.state_hash()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--games",type=int,default=30)
    ap.add_argument("--device",default="cuda:0")
    temp_args(ap)
    c=ap.parse_args()
    configure(True)
    actor=load_actor(c.ckpt,c.device)
    real,spent,parts=F.Battle,defaultdict(float),defaultdict(list)
    count=0

    def lockstep(*args):
        nonlocal count
        count+=1
        out={}
        names=("ref","fast") if count%2 else ("fast","ref")
        for name in names:
            FP.use(FP.REFERENCE if name=="ref" else FP.FAST)
            start=time.perf_counter()
            out[name]=real(*args)
            spent[name]+=time.perf_counter()-start
        ref,fast=out["ref"],out["fast"]
        compare(ref,fast)
        base=ref.meter.base
        if base is not None and count%20==0:
            probes=dict(shadow=lambda:_shadow(ref.meter.obs),clone=base.clone,
                        state_hash=base.state_hash,public_obs=lambda:public_obs(ref.meter.obs))
            if ref.checked and ref.order:
                plan=next(iter(ref.checked.values()))
                probes["order_options"]=lambda:ref.order.options(plan.subset,plan)
            for name,fn in probes.items():
                start=time.perf_counter()
                for _ in range(3):
                    fn()
                parts[name].append((time.perf_counter()-start)/3)
        return fast

    F.Battle=lockstep
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for greedy in (True,False):
                seeds=make_v23_seeds(f"S8V24EQ{int(greedy)}",c.games)
                r=evaluate(actor,seeds,Path(tmp)/str(greedy),0,8,temperatures(c),
                           greedy=greedy,verify=True)
                assert r["errors"]==r["unverified"]==0
                print(f"PASS greedy={greedy} n={r['n']} wins={r['wins']}",flush=True)
    finally:
        F.Battle=real
        FP.use(FP.REFERENCE)
    print(f"{count} battles identical, ref {1e3*spent['ref']/count:.3f} ms, "
          f"fast {1e3*spent['fast']/count:.3f} ms per battle")
    for name,x in sorted(parts.items(),key=lambda kv:-np.mean(kv[1])):
        print(f"  {name:14s} {1e6*np.mean(x):8.1f} us/call")


if __name__=="__main__":
    main()
