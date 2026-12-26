"""Collect critic data in independent processes. Only sampled public states are stored."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import time
import traceback
from zlib import crc32
import numpy as np
import torch
import torch.multiprocessing as mp
import stage8_v231.features as F
import stage8_v231.transport as T
from stage8_v231 import make_v23_seeds
from stage8_v231.rollout import configure, load_actor, run_fixed, temp_args, temperatures
from stage8_v24 import fast_plan
from stage8_v24.model_v24 import fingerprint
from stage8_v24.score_lift import ante_of, evaluate

PHASES={"combat":0,"shop":1,"pack_opening":1}


@contextmanager
def tap(on_step):
    """Observe in-process episodes (workers=0). Decisions are never changed."""
    encode,step=F.encode_state_tokens_v231,T.Episode.step
    def encode_tap(obs,raw=(),**kw):
        pack=encode(obs,raw,**kw)
        pack["_obs"]=obs
        return pack
    def step_tap(self,*act):
        before,self.mark=self.pack,len(self.tape)
        out=step(self,*act)
        on_step(self,before)
        return out
    F.encode_state_tokens_v231,T.Episode.step=encode_tap,step_tap
    try:
        yield
    finally:
        F.encode_state_tokens_v231,T.Episode.step=encode,step


class Recorder:
    def __init__(self,rates):
        self.rates=rates
        self.rows=[]
        self.count,self.cross,self.follow=Counter(),Counter(),set()
        self.marks,self.tapes=[],{}

    def __call__(self,ep,p):
        sid=ep.seed
        t,x=self.count[sid],self.cross[sid]
        self.count[sid]+=1
        self.cross[sid]=ep.stats["blinds"]
        self.tapes[sid]=ep.tape
        phase=PHASES.get(p["phase"],2)
        # A sampled shop state also keeps its successor, for the local value test.
        paired=sid in self.follow and phase==1
        self.follow.discard(sid)
        picked=crc32(f"{sid}:{t}".encode())/2**32<self.rates[phase]
        if not (picked or paired):
            return
        if picked and phase==1:
            self.follow.add(sid)
        obs=p["_obs"]
        num=p["s_num"].astype(np.float16)
        assert np.isfinite(num).all()
        self.marks.append(ep.mark)
        self.rows.append((sid,t,x,phase,ante_of(obs),p["max_ante_cleared"],
                          p["s_type"],p["s_slot"],p["s_obj"],num,evaluate(obs)[0]))


def save(path,rec,results,index):
    final={r["seed"]:r for r in results}
    sid,t,x,phase,ante,mac,types,slots,objs,nums,power=zip(*rec.rows)
    tmp=path.with_suffix(".tmp.npz")
    with gzip.open(path.with_suffix(".tapes.json.gz"),"wt",encoding="utf-8") as f:
        json.dump(rec.tapes,f,separators=(",",":"),default=lambda v:v.item())
    np.savez(tmp,pos=np.array(rec.marks,np.int32),game=np.array([index[s] for s in sid],np.int32),t=np.array(t,np.int32),
        cross=np.array(x,np.int16),phase=np.array(phase,np.uint8),ante=np.array(ante,np.int8),
        mac=np.array(mac,np.int8),n=np.array([len(a) for a in types],np.int16),
        type=np.concatenate(types),slot=np.concatenate(slots),obj=np.concatenate(objs),
        num=np.concatenate(nums),power=np.stack(power),
        cleared=np.array([final[s]["cleared"] for s in sid],np.int8),
        won=np.array([final[s]["won"] for s in sid],bool),
        total=np.array([rec.cross[s] for s in sid],np.int16))
    tmp.replace(path)


def work(rank,args,chunks):
    torch.set_num_threads(1)
    configure(args.strict_fp32)
    if not args.reference_plan:
        fast_plan.install()
    actor=load_actor(args.ckpt,args.device)
    seeds=make_v23_seeds(args.prefix,args.games)
    index={s:i for i,s in enumerate(seeds)}
    for c in chunks:
        path=args.out/f"part_{c:04d}.npz"
        if path.exists():
            continue
        start=time.perf_counter()
        rec=Recorder((args.rate_combat,args.rate_shop,args.rate_other))
        try:
            with tap(rec):
                result=run_fixed(actor,seeds[c*args.chunk:(c+1)*args.chunk],0,args.envs,
                                 temperatures(args),args.seed+1000*c,verify=False)
            rows=result[0] if isinstance(result,tuple) else result
            save(path,rec,rows,index)
        except Exception:
            with (args.out/"failed.log").open("a",encoding="utf-8") as f:
                f.write(f"chunk {c}\n{traceback.format_exc()}\n")
            print(f"[{rank}] chunk {c} FAILED, see failed.log",flush=True)
            continue
        sec=time.perf_counter()-start
        blinds=np.mean([r.get("blinds",0) for r in rows])
        print(f"[{rank}] chunk {c} wins={sum(r['won'] for r in rows)}/{len(rows)} samples={len(rec.rows)} "
              f"dec/s={sum(rec.count.values())/sec:.0f} crossed={np.mean(list(rec.cross.values())):.2f} "
              f"blinds={blinds:.2f}",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--games",type=int,default=20000)
    ap.add_argument("--chunk",type=int,default=250)
    ap.add_argument("--procs",type=int,default=4)
    ap.add_argument("--envs",type=int,default=32)
    ap.add_argument("--rate-shop",type=float,default=.20)
    ap.add_argument("--rate-combat",type=float,default=.05)
    ap.add_argument("--rate-other",type=float,default=.10)
    ap.add_argument("--prefix",default="S8V24CRIT")
    ap.add_argument("--seed",type=int,default=24)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--reference-plan",action="store_true")
    temp_args(ap)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    # One data set, one policy, one version of the features. Parts may only be added under the same terms.
    source=dict(ckpt=str(args.ckpt),temperatures=list(temperatures(args)),seed=args.seed,prefix=args.prefix,
                chunk=args.chunk,envs=args.envs,strict_fp32=args.strict_fp32,files=fingerprint(),
                rates=[args.rate_combat,args.rate_shop,args.rate_other])
    note=args.out/"source.json"
    if note.exists() and json.loads(note.read_text())!=source:
        raise SystemExit(f"{args.out} holds data from another policy or feature version, use a new --out")
    note.write_text(json.dumps(source,indent=1))
    chunks=list(range((args.games+args.chunk-1)//args.chunk))
    ctx=mp.get_context("spawn")
    procs=[ctx.Process(target=work,args=(i,args,chunks[i::args.procs])) for i in range(args.procs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    missing=[c for c in chunks if not (args.out/f"part_{c:04d}.npz").exists()]
    print(f"done, missing chunks: {missing}")
    if len(missing)>.02*len(chunks) or any(p.exitcode for p in procs):
        raise SystemExit(1)


if __name__=="__main__":
    main()
