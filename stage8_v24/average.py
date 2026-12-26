"""Average the actor weights of consecutive policy checkpoints."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch


TAGS=("version","files","arch","temperatures")  # What load_v24 checks. Checkpoints of V2.3.1 have none of these.


def tags(path):
    blob=torch.load(path,map_location="cpu",weights_only=False)
    return {k:blob[k] for k in TAGS if k in blob}


def average(paths):
    total=None
    for path in paths:
        state=torch.load(path,map_location="cpu",weights_only=False)["actor_state"]
        if total is None:
            total={k:v.double() if v.is_floating_point() else v for k,v in state.items()}
            kinds={k:v.dtype for k,v in state.items()}
            continue
        assert state.keys()==total.keys(),path
        for k,v in state.items():
            if v.is_floating_point():
                total[k]+=v.double()
            else:
                assert torch.equal(v,total[k]),f"{k} is not a weight and differs in {path}"
    return {k:(v/len(paths)).to(kinds[k]) if kinds[k].is_floating_point else v for k,v in total.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True,help="directory with policy_*.pt")
    ap.add_argument("--first",type=int,required=True)
    ap.add_argument("--last",type=int,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    paths=[p for p in sorted(args.run.glob("policy_*.pt")) if args.first<=int(p.stem.split("_")[1])<=args.last]
    if len(paths)<2:
        raise SystemExit("fewer than two checkpoints in this range")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    kept=[tags(p) for p in paths]
    assert all(t==kept[0] for t in kept),"the checkpoints come from different feature code or temperatures"
    torch.save(dict(kept[0],actor_state=average(paths),sources=[p.name for p in paths]),args.out)
    print(f"averaged {len(paths)} checkpoints, {paths[0].name} to {paths[-1].name}, into {args.out}")


if __name__=="__main__":
    main()
