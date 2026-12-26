"""Day 2 frozen-policy diagnostics. All instrumentation is scoped to this process."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
from time import perf_counter as clock
from unittest.mock import patch
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("BALATRO_FAST","1")
from stage8_v231 import V231_VERSION, make_v23_seeds
from stage7.combat import capture_public_joker_keys
from stage8_v231 import features as ft, transport as tr, rollout as ro, model as net, native
from stage8_v231.eval import evaluate, save_json, summary
from stage8_v231.plan import public_obs, PreviewBudget, HandOrder
from jackdaw.engine import data
from jackdaw.core.game import Game
import numpy as np
import torch

BOSSES=("bl_plant","bl_wall","bl_needle","bl_water","bl_psychic","bl_flint","bl_goad","bl_head")
MULT={k:b["mult"] for k,b in data.load("blinds").items()}
DEFAULT_T=(.25,.40,.25)


def load(path):
    return torch.load(path,map_location="cpu",weights_only=False)


def average(paths,out):
    if out.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Choose an output distinct from the policy checkpoints")
    first=load(paths[0])
    result={k:first[k] for k in ("update","shop_steps","temperatures") if k in first}
    result.update(version=V231_VERSION,sources=list(map(str,paths)))
    for name in ("actor_state","critic_state"):
        result[name]={k:v.double() if v.is_floating_point() else v for k,v in first[name].items()}
    for path in paths[1:]:
        item=load(path)
        for name in ("actor_state","critic_state"):
            assert item[name].keys()==result[name].keys()
            for k,v in item[name].items():
                assert v.shape==first[name][k].shape and v.dtype==first[name][k].dtype
                if v.is_floating_point():
                    result[name][k].add_(v)
    for name in ("actor_state","critic_state"):
        for k,v in result[name].items():
            if v.is_floating_point():
                result[name][k]=v.div_(len(paths)).to(first[name][k].dtype)
    out.parent.mkdir(exist_ok=True,parents=True)
    tmp=out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        torch.save(result,tmp)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return result


class BossEpisode(tr.Episode):
    """Keep a per-game reservoir of one real shop decision, never a generated board."""
    def __init__(self,*args):
        self.events=[]
        self.current=self.last_cash=self.sample=None
        self.rng=random.Random(str(args[0])+"/sample")
        self.eligible=0
        super().__init__(*args)

    def apply(self,a,p):
        o=self.obs
        ante=int(self.g.ante)
        phase=o["phase"]
        bod=o["game"]["blind_on_deck"]
        if phase=="shop" and self.pack and 2<=ante<=7 and o["blinds"]["Boss"]["state"]!="Defeated":
            self.eligible+=1
            if self.rng.randrange(self.eligible)==0:
                self.sample=(o,tr.raw_legal_actions(self.g),self.memory,self.cleared)
        if a[0]=="NextRound" and phase=="shop":
            self.last_cash=o["game"]["dollars"]
        if a[0] in ("DirectedDeath","UseConsumable","BuyAndUse"):
            self.stats["cons_used"]+=1
        if a[0]=="RedeemVoucher":
            key=o["shop"]["vouchers"][a[1]]["key"]
            if key in ("v_hieroglyph","v_petroglyph"):
                self.stats[key]+=1
        if a[0]=="SelectBlind":
            target=o["blinds"][bod]
            self.current=dict(blind_key=target["key"],blind_type=bod,ante=ante,
                              target_chips=target["chips"],last_shop_cash=self.last_cash)
        if phase=="selecting_hand":
            self.current.update(blind_key=o["blind"]["key"],target_chips=o["blind"]["chips"])
        super().apply(a,p)
        after=self.g.phase.value
        if after=="shop" and phase not in ("shop","pack_opening"):
            self.stats["shops"]+=1
        if self.current and after in ("round_eval","game_over"):
            final=float(self.g.chips)
            self.current.update(final_chips=final,score_ratio=final/max(1,self.current["target_chips"]),
                                died=after=="game_over")
            self.events.append(self.current)
            self.current=None

    def result(self,verify):
        r=super().result(verify)
        assert len(self.events)==r.get("blinds",0)+int(not self.won)
        shops=r.get("shops",0)
        return dict(r,encounters=self.events,cons_per_shop=r.get("combat_cons",0)/shops if shops else None,
                    last_shop_cash=self.last_cash,swap_sample=self.sample)


def stats(events):
    dead=[e for e in events if e["died"]]
    ratios=[e["score_ratio"] for e in dead]
    n=len(dead)
    def share(lo,hi):
        return sum(lo<=x<hi for x in ratios)/n if n else None
    return dict(encounters=len(events),deaths=n,death_rate=n/len(events),
                mean_score_ratio=float(np.mean([e["score_ratio"] for e in events])),
                mean_death_ratio=float(np.mean(ratios)) if n else None,
                death_lt_05=share(0,.5),death_05_08=share(.5,.8),death_08_10=share(.8,1))


def attribution(rows):
    by=defaultdict(list)
    types=defaultdict(list)
    gap=Counter()
    for r in rows:
        for e in r["encounters"]:
            by[e["blind_key"]].append(e)
            types[e["blind_type"]].append(e)
        gap[r.get("blinds",0)+r.get("skips",0)-r.get("reached_blind_idx",0)]+=1
    ladder={}
    for a in range(1,9):
        n=sum(r["ante"]>=a for r in rows)
        cleared=sum(r["cleared"]>=a for r in rows)
        ladder[f"A{a}"]=dict(reached=n,cleared=cleared,rate=cleared/n if n else None)
    def usage(group):
        shops=sum(r.get("shops",0) for r in group)
        return dict(shops=shops,cons_per_shop=sum(r.get("combat_cons",0) for r in group)/shops if shops else None,
                    all_use_actions_per_shop=sum(r.get("cons_used",0) for r in group)/shops if shops else None)
    return dict(by_blind={k:stats(by[k]) for k in sorted(by)},by_type={k:stats(v) for k,v in types.items()},
                survival=ladder,consumption={k:usage([r for r in rows if r["won"]==win])
                                             for k,win in (("won",True),("lost",False))},
                progress=dict(blinds=sum(r.get("blinds",0) for r in rows),
                    reached_blind_idx=sum(r.get("reached_blind_idx",0) for r in rows),
                    skips=sum(r.get("skips",0) for r in rows),clears_plus_skips_minus_idx=dict(gap),
                    hieroglyph=sum(r.get("v_hieroglyph",0) for r in rows),
                    petroglyph=sum(r.get("v_petroglyph",0) for r in rows)))


def swap_test(samples,actor,critic,temp,device):
    # Change both tokens (GLOBAL and BLIND) and the public chip target.
    batches=[]
    for o,raw,memory,cleared in samples:
        entry=o["blinds"]["Boss"]
        def build(key):
            boss=dict(entry,key=key,chips=round(entry["chips"]*MULT[key]/MULT[entry["key"]]))
            view=dict(o,blinds=dict(o["blinds"],Boss=boss))
            return ft.build_shop_decision_v231(view,raw,pre_boss_jokers=memory,max_ante_cleared=cleared)[1]
        base=build(entry["key"])
        actions=list(base["actions"])
        for key in BOSSES:
            if key==entry["key"]:
                continue
            new=build(key)
            assert list(new["actions"])==actions and np.array_equal(new["g_n"],base["g_n"])
            batches.append((key,base,new))
    groups=defaultdict(list)
    for i in range(0,len(batches),128):
        chunk=batches[i:i+128]
        feats=[x for _,a,b in chunk for x in (a,b)]
        b=net.collate_ragged_v231(feats,device)
        z=actor(b)[0]
        value=critic(b)[0]
        greedy=net.two_level_greedy(z,b["c_grp"],b["g_state"],b["g_n"],len(feats))-b["ptr"][:-1]
        ix=torch.where(b["c_state"]%2==0)[0]
        st=b["c_state"][ix]//2
        other=ix+(b["ptr"][1::2]-b["ptr"][:-1:2])[st]
        def kl(t):
            lp=net.two_level_logp(z,b["c_grp"],b["g_state"],b["g_n"],t,len(feats)).double()
            return lp.new_zeros(len(chunk)).index_add_(0,st,lp[ix].exp()*(lp[ix]-lp[other])).clamp_min(0)
        metrics=torch.stack([kl(1.),kl(temp[1]),greedy[::2]!=greedy[1::2],(value[::2]-value[1::2]).abs()],1)
        for (k,_,_),row in zip(chunk,metrics.cpu().tolist()):
            groups[k].append(row)
            groups["all"].append(row)
    def pack(x):
        a,b,change,dv=np.asarray(x).T
        def quant(v):
            return dict(mean=v.mean(),median=np.median(v),p90=np.quantile(v,.9))
        return dict(n=len(x),kl_T1=quant(a),kl_T0=quant(b),greedy_change_rate=change.mean(),mean_abs_dV=dv.mean())
    return dict(states=len(samples),shop_temperature=temp[1],results={k:pack(v) for k,v in groups.items()})


# The combat-only stage8._shadow deliberately drops the whole shop. Preserve the
# public shelf here, reassign positional ids and supply an unrelated fixed RNG.
def _shadow(o):
    assert o["phase"]=="shop"
    view={k:o[k] for k in ("format","phase","game","blind","blinds","current_round","hands","deck",
                           "deck_size","discard_size","vouchers","tags","consumable_usage")}
    view["run"]={k:o["run"][k] for k in ("back","challenge","stake","win_ante","won")}
    labels=itertools.count(1)
    def clean(cards):
        if any(c.get("face_down") for c in cards):
            raise ValueError("unknown public item")
        return [dict(c,id=next(labels)) for c in cards]
    for k in ("jokers","hand","consumables","play"):
        view[k]=clean(o.get(k) or [])
    view.update(shop={k:clean(o["shop"][k]) for k in ("jokers","boosters","vouchers")},
                pack=None,last_play=None,last_score=None)
    return Game.from_player_view(view,seed="D2PUBLIC")


VOUCHERS=set("""v_blank v_antimatter v_clearance_sale v_liquidation v_crystal_ball v_omen_globe
v_directors_cut v_retcon v_grabber v_nacho_tong v_wasteful v_recyclomancy v_hone v_glow_up
v_money_tree v_seed_money v_observatory v_telescope v_paint_brush v_palette v_planet_merchant
v_planet_tycoon v_tarot_merchant v_tarot_tycoon v_reroll_glut v_reroll_surplus v_magic_trick v_illusion""".split())


def deterministic(o,a):
    k=a[0]
    if k=="BuyCard":
        card=o["shop"]["jokers"][a[1]]
        # Buying a dynamic-target joker can initialize a random condition.
        return card["key"] not in {"j_idol","j_ancient","j_mail","j_castle","j_todo_list"}
    if k=="SellCard":
        return o[a[1]][a[2]]["key"] not in {"j_invisible","j_diet_cola"}
    if k=="RedeemVoucher":
        return o["shop"]["vouchers"][a[1]]["key"] in VOUCHERS
    if k=="NextRound":
        return not any(j.get("key")=="j_perkeo" for j in o["jokers"])
    return False


def successors(o,actions,cleared,memory):
    """Input is a public dict. No Episode, live Game, real seed or RNG reference."""
    states={}
    fails=0
    try:
        o=public_obs(o)
        base=_shadow(o)
        # Only this synthetic game's stream counters are checked. A changed
        # stream means the transition was not deterministic: reject its value.
        streams=base.to_dict()["rng"]["streams"]
    except Exception:
        return {},1
    for i,a in enumerate(actions):
        try:
            if not deterministic(o,a):
                continue
            trial=base.clone()
            if trial.check(a) is not None:
                fails+=1
                continue
            trial.step(a)
            if (trial.phase.value not in ("shop","blind_select") or
                    trial.to_dict()["rng"]["streams"]!=streams):
                fails+=1
                continue
            obs=public_obs(trial.player_view(1))
            boss=obs["phase"]=="blind_select" and obs["game"]["blind_on_deck"]=="Boss"
            states[i]=ft.encode_state_tokens_v231(obs,tr.raw_legal_actions(trial),
                pre_boss_jokers=capture_public_joker_keys(obs) if boss else memory,max_ante_cleared=cleared)
        except Exception:
            fails+=1
    return states,fails


# Reuse the existing fixed-seed A/B workers and their idle snapshot rows. No
# changes to the training transport, and no model or CUDA context in workers.
_PUT=tr.Slot.put
_WORKER=tr.worker
_INFER=ro.infer


def shop_put(slot,i,ep):
    _PUT(slot,i,ep)
    dest=slot.a["save"][i]
    dest[:4]=0
    if not ep or ep.obs["phase"]!="shop":
        return
    value=successors(ep.obs,ep.pack["actions"],ep.cleared,ep.memory)
    buf=pickle.dumps(value,protocol=5)
    if len(buf)+4>dest.size:
        buf=zlib.compress(buf,1)
        if len(buf)+4>dest.size:
            buf=pickle.dumps(({},1))
    dest[:4]=np.frombuffer(len(buf).to_bytes(4,"little"),np.uint8)
    dest[4:4+len(buf)]=np.frombuffer(buf,np.uint8)


@contextmanager
def instruments(mode):
    with ExitStack() as ctx:
        if mode=="boss":
            ctx.enter_context(patch.object(tr,"Episode",BossEpisode))
        if mode=="s0":
            ctx.enter_context(patch.object(tr.Slot,"put",shop_put))
        yield


def worker(mode,*args):
    with instruments(mode):
        _WORKER(*args)


@contextmanager
def diagnostics(mode):
    with instruments(mode),patch.object(tr,"worker",partial(worker,mode)):
        yield


class Lookahead:
    def __init__(self,critic,beta,restricted):
        self.critic=critic
        self.beta=beta
        self.restricted=restricted
        self.counts=Counter()

    def infer(self,actor,views,phase,temp,randoms,greedy):
        states=[]
        base=[]
        pairs=[]
        offset=0
        for v in views:
            if "successors" in v:
                self.counts["shops"]+=1
                moves,fails=v["successors"]
                self.counts["fallbacks"]+=fails
                self.counts["actions_probed"]+=len(moves)
                if moves:
                    root=len(states)
                    states.append(v)
                    for i,s in moves.items():
                        pairs.append((offset+i,root,len(states)))
                        states.append(s)
            offset+=len(v["c_kind"])
        if not pairs:
            return _INFER(actor,views,phase,temp,randoms,greedy)
        device=next(actor.parameters()).device
        val=self.critic(net.collate_state_v231(states,device))[0]
        ix,root,nxt=torch.tensor(pairs,device=device).T
        delta=val.new_zeros(offset)
        delta[ix]=val[nxt]-val[root]
        mask=torch.zeros(offset,dtype=torch.bool,device=device)
        mask[ix]=True

        def choose(z,grp,st,n,b):
            # At T=1 each eligible action is a singleton group. Shifting its
            # logit adds exactly beta*dV to its log group probability pre-normalization.
            orig=net.two_level_greedy(z,grp,st,n,b)
            base.append(orig)
            scores=z+self.beta*delta
            if self.restricted:
                # Freeze stochastic winners. Rerank only known deterministic alternatives.
                locked=~mask[orig]
                scores=scores.masked_fill(~mask & ~locked[st[grp]],torch.finfo(z.dtype).min)
                scores=torch.where(locked[st[grp]],z,scores)
            return net.two_level_greedy(scores,grp,st,n,b)

        with patch.object(ro,"two_level_greedy",choose):
            out=_INFER(actor,views,phase,temp,randoms,greedy)
        a,b,_,_=out
        old=(base[0]-b["ptr"][:-1]).cpu().numpy()
        self.counts["overrides"]+=int(np.count_nonzero(a[:,0]!=old))
        return out


@contextmanager
def lookahead(policy):
    orig=tr.Slot.view
    def view(slot,i):
        f=orig(slot,i)
        x=slot.a["save"][i]
        n=int.from_bytes(x[:4],"little")
        if n:
            raw=x[4:4+n].tobytes()
            f["successors"]=pickle.loads(zlib.decompress(raw) if raw.startswith(b"x") else raw)
        return f
    with diagnostics("s0"),patch.object(tr.Slot,"view",view),patch.object(ro,"infer",policy.infer):
        yield


def fixed(actor,seeds,cfg,temp):
    rows,_=ro.run_fixed(actor,seeds,cfg.workers,10,temp,greedy=True,verify=True)
    assert all(r["verified"] for r in rows)
    return rows


def run_boss(cfg,actor,critic,seeds,temp):
    start=clock()
    with diagnostics("boss"):
        rows=fixed(actor,seeds,cfg,temp)
    r=summary(rows,clock()-start)
    samples=[s for row in rows if (s:=row.pop("swap_sample"))]
    r.update(attribution(rows))
    save_json(cfg.out_dir/"games.json",rows)
    save_json(cfg.out_dir/"attribution.json",r)
    print(json.dumps(r,indent=2),flush=True)
    random.Random(17).shuffle(samples)
    r["swap"]=swap_test(samples[:cfg.swap_states],actor,critic,temp,cfg.device)
    print(json.dumps(r["swap"],indent=2),flush=True)
    save_json(cfg.out_dir/"summary.json",r)


def run_s0(cfg,actor,critic,seeds,temp):
    betas=list(dict.fromkeys([0.,*map(float,cfg.betas.split(","))]))
    assert all(math.isfinite(b) and b>=0 for b in betas)
    table=[]
    print("mode beta wins rate delta_vs_b0 A5 A6 A8 B8 A4cash override/shop sec/game",flush=True)
    for restricted in (False,True):
        for beta in betas:
            if restricted and not beta:
                continue
            start=clock()
            policy=Lookahead(critic,beta,restricted)
            if beta==0:
                rows=fixed(actor,seeds,cfg,temp)
                baseline=[r["won"] for r in rows]
            else:
                with lookahead(policy):
                    rows=fixed(actor,seeds,cfg,temp)
            r=summary(rows,clock()-start)
            mode="det" if restricted else "all"
            c=policy.counts
            r.update(mode=mode,beta=beta,delta_vs_b0=(r["wins"]-sum(baseline))/len(rows),
                     loss_to_win=sum(not w and a["won"] for a,w in zip(rows,baseline)),
                     win_to_loss=sum(w and not a["won"] for a,w in zip(rows,baseline)),
                     shop_overrides_rate=c["overrides"]/max(1,c["shops"]),**c)
            table.append(r)
            print(mode,beta,*[r[k] for k in ("wins","win_rate","delta_vs_b0","a5","a6","a8","boss8",
                "a4_cash_mean","shop_overrides_rate","sec_per_game")],flush=True)
            save_json(cfg.out_dir/f"{mode}_b{beta:g}.json",rows)
            save_json(cfg.out_dir/"summary.json",dict(runs=table,policy_temperature=1.))


def profile(cfg,actor,seeds,temp):
    timers=defaultdict(float)
    inclusive=defaultdict(float)
    probes=Counter()
    calls=Counter()
    ante_counts=Counter()
    stack=[]
    dev=next(actor.parameters()).device
    def sync():
        if dev.type=="cuda":
            torch.cuda.synchronize(dev)
    def timefn(ctx,obj,method,name,gpu=False):
        orig=getattr(obj,method)
        def timed(*args,**kwargs):
            if gpu:
                sync()
            stack.append([clock(),0.])
            try:
                return orig(*args,**kwargs)
            finally:
                if gpu:
                    sync()
                t,child=stack.pop()
                elapsed=clock()-t
                timers[name]+=elapsed-child
                inclusive[name]+=elapsed
                calls[name]+=1
                if stack:
                    stack[-1][1]+=elapsed
        ctx.enter_context(patch.object(obj,method,timed))

    battle_init=ft.Battle.__init__
    def observe(b,*args,**kwargs):
        battle_init(b,*args,**kwargs)
        probes["combat"]+=1
        probes["pure"]+=int(b.pure)
        probes["eligible"]+=int(b.meter.base is not None)
        probes["pure_eligible_no_order"]+=int(b.pure and b.meter.base is not None and b.order is None)
        probes["with_preview"]+=int(b.meter.used>0)
    lib=native.library()
    rows=[]
    elapsed=0.
    max_hand=max_jokers=0
    for seed in seeds:
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(ft.Battle,"__init__",observe))
            for obj,names,label in (
                (Game,["player_view"],"player_view"),(Game,["step"],"g.step"),
                (tr,["build_decision_v231"],"decision_other"),
                (tr,["raw_legal_actions"],"raw_legal_actions"),
                (ft,["encode_state_tokens_v231"],"encode_state_tokens_v231"),
                (native.CombatBatch,["__init__","emit"],"CombatBatch_overhead"),
                (lib,["fcv_score","fcv_emit"],"fcv_score+fcv_emit"),
                (ft,["scoring_orders","build_joker_plans"],"joker_plans"),
                (PreviewBudget,["__init__","check"],"PreviewBudget+HandOrder"),
                (HandOrder,["optimize","__init__"],"PreviewBudget+HandOrder"),
                (Game,["preview_play"],"preview_play"),(ft,["_targets","_item_rows"],"items")):
                for method in names:
                    timefn(ctx,obj,method,label)
            for method in ("forward","score_plans"):
                timefn(ctx,actor,method,"actor_forward",gpu=True)
            sync()
            t=clock()
            e=tr.Episode(seed)
            while e.pack is not None:
                f=e.pack
                ante_counts[int(e.g.ante)]+=1
                max_hand=max(max_hand,len(e.obs["hand"]))
                max_jokers=max(max_jokers,len(e.obs["jokers"]))
                f["p_ptr"],f["p_feat"]=tr.plan_table(f)
                phase=np.array([tr.PHASE_TO_GROUP[f["phase"]]])
                a=ro.infer(actor,[f],phase,temp,np.zeros((1,2)),True)[0][0]
                e.step(*a)
            sync()
            elapsed+=clock()-t
        rows.append(e.result(True))
        assert rows[-1]["verified"]
    n=sum(ante_counts.values())
    timers["other"]=elapsed-sum(timers.values())
    report=summary(rows,elapsed)
    report.update(ms_per_dec=elapsed*1000/n,dec_sps=n/elapsed,ante_decisions=dict(ante_counts),
                  max_hand=max_hand,max_jokers=max_jokers,
                  preview_coverage=dict(probes),preview_calls=calls["preview_play"],
                  preview_us=inclusive["preview_play"]*1e6/calls["preview_play"] if calls["preview_play"] else None,
                  timing="serial batch=1, exclusive wall time, CUDA synchronized, replay excluded",
                  breakdown={k:dict(calls=calls[k],ms_per_dec=v*1000/n,percent=v*100/elapsed) for k,v in timers.items()})
    print("Function                       calls    ms/decision    time %")
    for k,v in sorted(report["breakdown"].items(),key=lambda kv:-kv[1]["percent"]):
        print(f"{k:28s} {v['calls']:7d} {v['ms_per_dec']:12.4f} {v['percent']:9.2f}")
    print(json.dumps({k:v for k,v in report.items() if k!="breakdown"},indent=2))
    save_json(cfg.out,report)


@torch.no_grad()
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="cmd",required=True)
    for cmd in ("avg","boss","s0","profile"):
        ap=subs.add_parser(cmd)
        if cmd=="avg":
            ap.add_argument("--ckpts",type=Path,nargs="+",required=True)
            ap.add_argument("--out-ckpt",type=Path,required=True)
        else:
            ap.add_argument("--ckpt",type=Path,required=True)
        if cmd=="profile":
            ap.add_argument("--out",type=Path,required=True)
        else:
            ap.add_argument("--out-dir",type=Path,required=True)
            ap.add_argument("--workers",type=int,default=4)
        ap.add_argument("--seed-set",choices=("gate","gate2"),default="gate")
        ap.add_argument("--n-games",type=int,default={"profile":30,"s0":500}.get(cmd,2000))
        ap.add_argument("--device",default="cuda:0")
        ap.add_argument("--strict-fp32",action="store_true")
        if cmd=="s0":
            ap.add_argument("--betas",default="0,2,5,10,20")
        if cmd=="boss":
            ap.add_argument("--swap-states",type=int,default=500)
    cfg=parser.parse_args(argv)
    ro.configure(cfg.strict_fp32)
    gate2=cfg.seed_set=="gate2"
    assert 0<cfg.n_games<=(5000 if gate2 else 2000)
    seeds=make_v23_seeds("S8GATE2" if gate2 else "S8GATE",5000 if gate2 else 2000)[:cfg.n_games]
    ck=average(cfg.ckpts,cfg.out_ckpt) if cfg.cmd=="avg" else load(cfg.ckpt)
    temp=tuple(ck.get("temperatures",DEFAULT_T))
    actor=net.BalatroV231Actor()
    actor.load_state_dict(ck["actor_state"])
    actor.to(cfg.device).eval()
    if cfg.cmd=="avg":
        evaluate(actor,seeds,cfg.out_dir,cfg.workers,10,temp,greedy=True,verify=True)
    elif cfg.cmd=="profile":
        profile(cfg,actor,seeds,temp)
    else:
        critic=net.BalatroV231Critic()
        critic.load_state_dict(ck["critic_state"])
        critic.to(cfg.device).eval()
        (run_boss if cfg.cmd=="boss" else run_s0)(cfg,actor,critic,seeds,temp)


if __name__=="__main__":
    main()
