"""Public states from greedy games, collected in parallel and cached for the V2.4 tests."""
from __future__ import annotations
from collections import defaultdict
from functools import partial
import hashlib
from pathlib import Path
import pickle
import torch.multiprocessing as mp

CACHE=Path("results/stage8_v24/dev")
VIEW=("s_type","s_slot","s_obj","s_num","hand_tok_idx","max_ante_cleared","g_n","c_num","c_kind","c_sel",
      "c_obj","c_aux","c_proj","c_entity_tok","c_grp","phase")


def add_args(ap,games=96):
    from stage8_v231.rollout import temp_args
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--games",type=int,default=games)
    ap.add_argument("--procs",type=int,default=4)
    ap.add_argument("--device",default="cuda:0")
    temp_args(ap)


def _play(rank,args,prefix,path):
    import tempfile
    from stage8_v231 import make_v23_seeds
    from stage8_v231.eval import evaluate
    from stage8_v231.rollout import configure, load_actor, temperatures
    from stage8_v24.collect import tap
    configure(True)
    rows,beaten=[],{}
    def keep(ep,p):
        view={k:p[k] for k in VIEW} if len(rows)%5==0 else None
        rows.append((ep.seed,beaten.get(ep.seed,0),p["_obs"],p["actions"],view))
        beaten[ep.seed]=ep.stats["blinds"]
    seeds=make_v23_seeds(prefix,args.games)[rank::args.procs]
    with tempfile.TemporaryDirectory() as tmp, tap(keep):
        evaluate(load_actor(args.ckpt,args.device),seeds,Path(tmp)/"x",0,min(16,2*((len(seeds)+1)//2)),
                 temperatures(args),greedy=True,verify=False)
    path.write_bytes(pickle.dumps((rows,beaten),protocol=5))


def harvest(args,prefix="S8V24TEST"):
    """Rows of (seed, blinds beaten before, observation, actions, packed view or None), and final blinds.

    The parent never touches CUDA, so callers may fork afterwards.
    """
    CACHE.mkdir(parents=True,exist_ok=True)
    tag=hashlib.sha256(args.ckpt.read_bytes()).hexdigest()[:12]
    base=CACHE/f"{prefix}_{tag}_{args.games}x{args.procs}"
    files=[Path(f"{base}.{r}.pkl") for r in range(args.procs)]
    if not all(f.exists() for f in files):
        ctx=mp.get_context("spawn")
        jobs=[ctx.Process(target=_play,args=(r,args,prefix,f.with_suffix(".tmp"))) for r,f in enumerate(files)]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
        if any(j.exitcode for j in jobs):
            raise RuntimeError("harvest failed")
        for f in files:
            f.with_suffix(".tmp").replace(f)
    rows,beaten=[],{}
    for f in files:
        r,b=pickle.loads(f.read_bytes())
        rows.extend(r)
        beaten.update(b)
    print(f"{len(rows)} decisions from {len(beaten)} games",flush=True)
    return rows,beaten


def jokers_of(rows,limit=3):
    """Up to `limit` real cards per joker key, and one public value per edition."""
    jokers,editions=defaultdict(list),{}
    for _,_,o,_,_ in rows:
        for c in [*o["jokers"],*((o.get("shop") or {}).get("jokers") or ()),*((o.get("pack") or {}).get("cards") or ())]:
            key=c.get("key") or ""
            if key.startswith("j_") and not c.get("debuff"):
                name=str(c.get("edition") or "").lower()
                if name in ("foil","holo","polychrome"):
                    editions[name]=c["edition"]
                if len(jokers[key])<limit:
                    jokers[key].append(c)
    return jokers,editions


def _strict(function,task):
    try:
        return function(task)
    except StopIteration as error:  # Pool.map would silently drop the rest of the chunk.
        raise RuntimeError(f"{function.__name__}: a search found nothing") from error


def parallel(function,tasks,procs,chunk=8):
    """Fork workers that share the harvested states. Order is kept and nothing is dropped."""
    tasks=list(tasks)
    with mp.get_context("fork").Pool(procs) as pool:
        out=pool.map(partial(_strict,function),tasks,chunksize=chunk)
    assert len(out)==len(tasks)
    return out
