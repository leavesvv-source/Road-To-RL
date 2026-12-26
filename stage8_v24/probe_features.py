"""Which public fields can the V2.3.1 state encoder not see? Changes one field at a time."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import random
import tempfile
import numpy as np
from stage8_v231 import features as F
from stage8_v231 import make_v23_seeds
from stage8_v231.eval import evaluate as play
from stage8_v231.rollout import configure, load_actor, temp_args, temperatures


def leaves(x,path=()):
    if isinstance(x,dict):
        for k,v in x.items():
            yield from leaves(v,path+(k,))
    elif isinstance(x,(list,tuple)):
        if x and not isinstance(x[0],(dict,list)):
            yield path,x
        else:
            for i,v in enumerate(x):
                yield from leaves(v,path+(i,))
    else:
        yield path,x


def name(path):
    parts=["*" if isinstance(k,int) else str(k) for k in path]
    if len(parts)>1 and parts[0] in ("hands","blinds"):
        parts[1]="*"
    return ".".join(parts)


def replace(x,path,value):
    if not path:
        return value
    if isinstance(x,dict):
        return {**x,path[0]:replace(x[path[0]],path[1:],value)}
    return [replace(v,path[1:],value) if i==path[0] else v for i,v in enumerate(x)]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--games",type=int,default=16)
    ap.add_argument("--states",type=int,default=150)
    ap.add_argument("--device",default="cuda:0")
    temp_args(ap)
    args=ap.parse_args()
    configure(True)
    encode,calls=F.encode_state_tokens_v231,[]
    def spy(*a,**k):
        calls.append((a,k))
        return encode(*a,**k)
    F.encode_state_tokens_v231=spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            play(load_actor(args.ckpt,args.device),make_v23_seeds("S8V24PROBE",args.games),Path(tmp)/"x",0,16,
                 temperatures(args),greedy=True,verify=False)
    finally:
        F.encode_state_tokens_v231=encode
    assert calls,"the encoder was never called through stage8_v231.features"
    rng=random.Random(24)
    calls=rng.sample(calls,min(args.states,len(calls)))
    slot=next(i for i,x in enumerate(calls[0][0]) if isinstance(x,dict) and "jokers" in x)
    known=defaultdict(dict)
    for a,_ in calls:
        for path,v in leaves(a[slot]):
            known[name(path)][repr(v)]=v
    tried,visible,errors=defaultdict(int),defaultdict(int),defaultdict(int)
    for a,k in calls:
        base=encode(*a,**k)
        fields=list(leaves(a[slot]))
        rng.shuffle(fields)
        done=set()
        for path,v in fields:
            key=name(path)
            if key in done or tried[key]>=12:
                continue
            others=[x for r,x in known[key].items() if r!=repr(v)]
            if others:
                new=rng.choice(others)
            elif isinstance(v,(int,float)) and not isinstance(v,bool):
                new=v+1
            else:
                continue
            done.add(key)
            tried[key]+=1
            try:
                out=encode(*(replace(x,path,new) if i==slot else x for i,x in enumerate(a)),**k)
            except Exception:  # An impossible value is not evidence either way.
                errors[key]+=1
                continue
            if isinstance(base,dict):
                visible[key]+=any(not np.array_equal(base[m],out[m]) for m in base if isinstance(base[m],np.ndarray))
            else:
                visible[key]+=any(not np.array_equal(p,q) for p,q in zip(base,out))
    blind=sorted(k for k in tried if not visible[k] and tried[k]-errors[k]>=3)
    print(f"{len(tried)} fields tried, {len(blind)} never change the state tokens:")
    for k in blind:
        print(f"  BLIND {k} ({tried[k]-errors[k]} trials)")
    print("unclear, fewer than 3 valid trials:",sorted(k for k in tried if not visible[k] and k not in blind))


if __name__=="__main__":
    main()
