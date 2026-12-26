"""Batched, finite-seed evaluation. Greedy and stochastic runs share the PPO executor."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage8_v231.rollout import configure, load_actor, run_fixed, temp_args, temperatures
from stage8_v231 import make_v23_seeds
from stage2.evaluate import load_seeds
from stage3.monitor import DEFAULT_DEV_SEEDS,DEFAULT_PILOT_SEEDS
from stage8_v23.eval import _wilson95


def seeds_for(split,count):
    seeds=(make_v23_seeds("S8GATE",2000) if split=="gate" else
           load_seeds(DEFAULT_DEV_SEEDS if split=="dev" else DEFAULT_PILOT_SEEDS))
    assert count is None or 0<count<=len(seeds)
    return seeds[:count]


def summary(rows,seconds):
    n=len(rows)
    wins=sum(r["won"] for r in rows)
    cash=[r["a4_cash"] for r in rows if r["a4_cash"] is not None]
    def total(k):
        return sum(r.get(k,0) for r in rows)
    boss=total("boss8")
    return dict(n=n,wins=wins,win_rate=wins/max(1,n),wilson95=_wilson95(wins,n) if n else None,
        mean_blinds=total("blinds")/max(1,n),mean_reached_blind=total("reached_blind_idx")/max(1,n),
        a4_cash_mean=sum(cash)/len(cash) if cash else None,a4_n=len(cash),
        boosters_per_blind=total("boosters")/max(1,total("blinds")),p_win_given_b8=wins/boss if boss else None,
        errors=0,unverified=sum(r["verified"] is not True for r in rows),sec_per_game=seconds/max(1,n),
        **{f"a{i}":sum(r["ante"]>=i for r in rows) for i in range(5,9)},
        **{k:total(k) for k in ("boss8","combat_cons","skips","p_non_id","real_mld",
                                 "false_certified_lethal","decisions")})


def save_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def evaluate(actor,seeds,out,workers,envs,temp,greedy=False,verify=True,seed=17):
    start=time.perf_counter()
    rows,_=run_fixed(actor,seeds,workers,envs,temp,seed,greedy,verify)
    result=summary(rows,time.perf_counter()-start)
    result.update(greedy=greedy,temperatures=temp,verify_tape=verify,seed=seed)
    out=Path(out)
    save_json(out/"games.json",rows)
    save_json(out/"summary.json",result)
    print(json.dumps(result),flush=True)
    if verify and result["unverified"]:
        raise RuntimeError("tape replay mismatch")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--out-dir",type=Path,required=True)
    ap.add_argument("--seed-set",choices=["dev","pilot","gate"],default="gate")
    ap.add_argument("--n-games",type=int)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--envs-per-worker",type=int,default=10)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--verify-tape",action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument("--greedy",action="store_true")
    ap.add_argument("--sweep-temps",action="store_true")
    temp_args(ap)
    cfg=ap.parse_args()
    configure(cfg.strict_fp32)
    actor=load_actor(cfg.ckpt,cfg.device)
    seeds=seeds_for(cfg.seed_set,cfg.n_games)
    def run(out,temp,greedy):
        return evaluate(actor,seeds,out,cfg.workers,cfg.envs_per_worker,temp,greedy,cfg.verify_tape,cfg.seed)
    if not cfg.sweep_temps:
        run(cfg.out_dir,temperatures(cfg),cfg.greedy)
        return
    runs=[run(cfg.out_dir/"greedy",temperatures(cfg),True)]
    for i,t in enumerate(dict.fromkeys([(.15,.30,.20),temperatures(cfg),(.35,.5,.3),(1.,1.,1.)])):
        r=run(cfg.out_dir/f"T{i}",t,False)
        for k in ("wins","a6","a8"):
            r[k+"_retention"]=r[k]/runs[0][k] if runs[0][k] else None
        runs.append(r)
    save_json(cfg.out_dir/"summary.json",dict(runs=runs,temperature_order=["combat","shop","other"]))


if __name__=="__main__":
    main()
