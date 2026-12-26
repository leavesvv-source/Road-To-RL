"""Fixed-seed evaluation of V2.4 checkpoints. V2.3.1 ones load as an exact graft."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from stage8_v231 import make_v23_seeds
from stage8_v231.eval import save_json, summary
from stage8_v231.rollout import configure, temp_args, temperatures
from stage8_v24.model_v24 import load_v24
from stage8_v24.rollout import run_fixed

# Never add test_seeds.json here. It is opened once, after all choices are final.
SETS={"gate":("S8GATE",2000),"gate2":("S8GATE2",5000)}


def evaluate(actor,seeds,out,workers,envs,temp,greedy=False,verify=True,seed=17,polish=False):
    start=time.perf_counter()
    rows,_=run_fixed(actor,seeds,workers,envs,temp,seed,greedy,verify,polish=polish)
    result=summary(rows,time.perf_counter()-start)
    result.update(polish=polish,stuck=sum(r.get("stuck",0) for r in rows),polished=sum(r.get("polished",0) for r in rows),greedy=greedy,temperatures=temp,verify_tape=verify,seed=seed)
    save_json(Path(out)/"games.json",rows)
    save_json(Path(out)/"summary.json",result)
    print(json.dumps(result),flush=True)
    if verify and result["unverified"]:
        raise RuntimeError("tape replay mismatch")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--out-dir",type=Path,required=True)
    ap.add_argument("--seed-set",choices=sorted(SETS),default="gate")
    ap.add_argument("--n-games",type=int)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--envs-per-worker",type=int,default=10)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--verify-tape",action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument("--greedy",action="store_true")
    ap.add_argument("--polish",action="store_true",help="rearrange jokers and cards for the chosen play")
    temp_args(ap)
    cfg=ap.parse_args()
    configure(cfg.strict_fp32)
    prefix,count=SETS[cfg.seed_set]
    evaluate(load_v24(cfg.ckpt,cfg.device),make_v23_seeds(prefix,cfg.n_games or count),cfg.out_dir,cfg.workers,
             cfg.envs_per_worker,temperatures(cfg),cfg.greedy,cfg.verify_tape,cfg.seed,cfg.polish)


if __name__=="__main__":
    main()
