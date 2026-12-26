"""Hard invariants of V2.4: features without leaks or state, unchanged step 0, equivariant network."""
from __future__ import annotations
import argparse
import multiprocessing as mp
from pathlib import Path
import random
import tempfile
import numpy as np
import torch
from stage8_v231.model import collate_ragged_v231, two_level_logp
from stage8_v231.rollout import configure, load_actor, temperatures
from stage8_v24 import model_v24 as M
from stage8_v24.clear_after import EXTRA_DIM, extras
from stage8_v24.harvest import add_args, harvest, parallel

ITEM=("c_num","c_kind","c_sel","c_obj","c_aux","c_proj","c_entity_tok","c_extra")


def feature(state):
    return extras(*state)


def packed_equal(row):
    """The Choices of a packed decision and the plain action list must give the same rows."""
    o,a=row
    return bool(np.array_equal(extras(o,a),extras(o,[a[i] for i in range(len(a))])))


def features(states):
    return list(map(feature,states))


def same(a,b,what):
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        assert np.array_equal(x,y),f"{what}: state {i} differs by {np.abs(x-y).max()}"


def shuffled_rows(task):
    (o,a),x,seed=task
    order=random.Random(seed).sample(range(len(a)),len(a))
    return bool(np.array_equal(extras(o,[a[i] for i in order]),x[order]))


def scrambled(states,rng):
    """The same public state with every hidden field changed."""
    hidden=0
    def scramble(c,joker):
        nonlocal hidden
        if not c.get("face_down"):
            return c
        hidden+=1
        if joker:
            return dict(c,key="j_cavendish",ability={"mult":99,"x_mult":9},edition=None)
        return dict(c,rank="Ace",suit="Hearts",key="m_glass",seal="Red",ability={"perma_bonus":500})
    out=[]
    for o,a in states:
        deck=list(o["deck"])
        rng.shuffle(deck)
        out.append((dict(o,deck=deck,seed="LEAK",vk="LEAK",draw_order=list(range(52)),
            game=dict(o["game"],seed="LEAK",rng_state=[1,2,3]),
            hand=[scramble(c,False) for c in o.get("hand") or ()],
            jokers=[scramble(j,True) for j in o["jokers"]]),a))
    return out,hidden


def collate(views,device,temp):
    b=collate_ragged_v231(views)
    b["c_extra"]=torch.from_numpy(np.concatenate([v["c_extra"] for v in views]))
    phase=[dict(combat=0,shop=1,pack_opening=1).get(v["phase"],2) for v in views]
    b["temp"]=torch.tensor(np.array(temp,np.float32)[phase])
    return {k:x.to(device) for k,x in b.items()}


def run(actor,b):
    z,cls,emb=actor(b)
    return z,cls,emb,two_level_logp(z,b["c_grp"],b["g_state"],b["g_n"],b["temp"],len(b["temp"]))


def permute(view,rng):
    """Reorder the groups, and the candidates inside each group. Returns the view and the row order."""
    starts=np.r_[0,view["g_n"].cumsum()[:-1]]
    groups=rng.permutation(len(starts))
    order=np.concatenate([starts[g]+rng.permutation(view["g_n"][g]) for g in groups])
    n=view["g_n"][groups]
    return dict(view,**{k:view[k][order] for k in ITEM},g_n=n,
                c_grp=np.repeat(np.arange(len(n),dtype=np.int32),n)),order


@torch.no_grad()
def check_network(args,views):
    configure(True)
    old=load_actor(args.ckpt,args.device)
    new=M.load_v24(args.ckpt,args.device)
    temp=temperatures(args)
    batches=[views[i:i+128] for i in range(0,len(views),128)]
    phases={v["phase"] for v in views}
    assert phases>={"combat","shop","pack_opening","blind_select"},f"phases missing: {phases}"
    noisy=lambda vs,k:[dict(v,c_extra=np.random.default_rng((k,i)).normal(size=v["c_extra"].shape).astype(np.float32))
                       for i,v in enumerate(vs)]
    for k,vs in enumerate(batches):
        for part in (vs,noisy(vs,k)):  # Real side inputs, then arbitrary ones.
            b=collate(part,args.device,temp)
            # logp follows from the logits. CUDA sums it in varying order, so only the logits are exact.
            for name,x,y in zip(("logits","state","action"),run(old,b),run(new,b)):
                assert torch.equal(x,y),f"step 0 changes {name} by {float((x-y).abs().max())}"
    print(f"graft: PASS, logits and embeddings bit-identical on {len(views)} states, phases {sorted(phases)}")

    torch.manual_seed(0)
    new.side[2].weight.normal_(0,.05)
    rng=np.random.default_rng(0)
    worst=0.
    moved=[]
    for vs in batches:
        base=run(new,collate(vs,args.device,temp))
        moved.append(float((base[0]-run(old,collate(vs,args.device,temp))[0]).abs().mean()))
        swapped,orders=zip(*(permute(v,rng) for v in vs))
        starts=np.r_[0,np.cumsum([len(v["c_kind"]) for v in vs])[:-1]]
        index=torch.from_numpy(np.concatenate([s+o for s,o in zip(starts,orders)])).to(args.device)
        worst=max(worst,float((run(new,collate(list(swapped),args.device,temp))[3]-base[3][index]).abs().max()))
        # Batch neighbours and padding must not matter either.
        alone=run(new,collate(vs[:1],args.device,temp))[3]
        worst=max(worst,float((alone-base[3][:len(alone)]).abs().max()))
    assert min(moved)>1e-3,"the side input has no effect after training starts"
    assert worst<1e-4,f"candidate order or batch mates change logp by {worst:.1e}"
    print(f"equivariance: PASS, worst logp change {worst:.1e}, side input moves logits by {np.mean(moved):.3f}")

    with torch.enable_grad():
        fresh=M.load_v24(args.ckpt,args.device)
        groups=fresh.param_groups(2e-5,6e-5)
        assert np.allclose([g["lr"] for g in groups],(2e-5,6e-5,1.8e-4))
        run(fresh,collate(batches[0],args.device,temp))[3].square().mean().backward()
        assert float(fresh.side[2].weight.grad.abs().sum())>0,"the zero layer gets no gradient"
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"v24.pt"
        M.save_v24(path,new)
        for (k,a),(_,b) in zip(new.state_dict().items(),M.load_v24(path,args.device).state_dict().items(),strict=True):
            assert torch.equal(a,b),f"checkpoint changes {k}"
        blob=torch.load(path,weights_only=False)
        blob["files"]["stage8_v24/score_lift.cpp"]="0"
        torch.save(blob,path)
        try:
            M.load_v24(path,args.device)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a feature mismatch was accepted")
    print("checkpoint: PASS, exact round trip, changed feature code refused")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    ap.add_argument("--states",type=int,default=1000)
    args=ap.parse_args()
    rows,_=harvest(args)
    rng=random.Random(24)
    every=[(o,[a[i] for i in range(len(a))]) for _,_,o,a,_ in rows]
    concealed=[s for s in every if any(c.get("face_down") for c in [*(s[0].get("hand") or ()),*s[0]["jokers"]])]
    states=rng.sample(concealed,min(200,len(concealed)))+rng.sample(every,args.states)
    want=parallel(feature,states,args.procs)
    for columns,name,kinds,floor in ((3,"score_lift",("shop","pack_opening"),.8),(7,"clear_after",("selecting_hand",),.99)):
        live=[x[:,columns].any() for (o,_),x in zip(states,want) if o["phase"] in kinds]
        print(f"{name} active in {np.mean(live):.1%} of {len(live)} states")
        assert np.mean(live)>=floor,f"{name} is mostly switched off"
    assert all(parallel(shuffled_rows,[(s,x,i) for i,(s,x) in enumerate(zip(states,want))],args.procs)),\
        "rows do not follow their actions"
    print("candidate rows: PASS")
    some=[(o,a) for _,_,o,a,_ in rng.sample(rows,args.states)]
    assert all(parallel(packed_equal,some,args.procs)),"packed masks disagree with the action list"
    print("packed masks: PASS")
    changed,hidden=scrambled(states,rng)
    same(want,parallel(feature,changed,args.procs),"hidden information")
    print(f"seed, deck order and {hidden} face-down identities: PASS")
    order=rng.sample(range(len(states)),len(states))
    with mp.get_context("spawn").Pool(1) as pool:  # One cold process sees every state in a new order.
        cold=pool.apply(features,([states[i] for i in order],))
    same([want[i] for i in order],cold,"evaluation order or process state")
    print(f"{len(states)} states, shuffled and cold: PASS")

    packed=[(o,a,v) for _,_,o,a,v in rows if v is not None]
    packed=rng.sample(packed,min(args.states,len(packed)))
    side=parallel(feature,[(o,[a[i] for i in range(len(a))]) for o,a,_ in packed],args.procs)
    check_network(args,[dict(v,c_extra=x) for (_,_,v),x in zip(packed,side)])
    print("PASS")


if __name__=="__main__":
    main()
