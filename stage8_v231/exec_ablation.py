"""Greedy paired V23 execution audits. E5 and E6 are sibling BC-only probes of E4."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

if __name__ == "__main__" or not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("BALATRO_FAST", "1")
import numpy as np
import torch

import bc_pilot
from jackdaw.core.game import Game
from stage2.control import BACK, STAKE, is_win_state, raw_legal_actions, verify_tape
from stage2.evaluate import load_seeds
from stage3.monitor import DEFAULT_DEV_SEEDS
from stage7.combat import capture_public_joker_keys
from stage8.rollout import make_fast_scorer
from stage8_v23 import features as v
from stage8_v23.eval import _wilson95
from stage8_v23.model import BalatroV23Actor, collate_v23
from stage8_v23.rollout import _blind_slot_offset
from stage8_v231 import VALID_MODES, V231_VERSION, make_v23_seeds
from stage8_v231.combat import build_combat, signature
from stage8_v231.plan import (
    MAX_FREE, TARGETED, PlanResult, PreviewBudget, all_targets, execute, public_obs,
)

FIELDS = ("c_kind", "c_obj", "c_num", "c_card_mask")
COUNTS = ("combat_cons", "skips", "p_non_id", "real_mld", "false_certified_lethal",
          "joker_reorder_score_gain_n", "lethal_missed_due_to_p0_n", "big_hand_games",
          "big_hand_saved", "ox_wipes", "blue_seal_triggers", "glass_plays",
          "preview_calls", "unknown_selected", "certified_plays", "target_expansions")


def score(actor, pack, chunk=512):
    """Only one state in memory. Never pad unrelated games to the largest hand."""
    outputs = []
    for start in range(0, len(pack["c_kind"]), chunk):
        rows = dict(pack, **{k: pack[k][start:start+chunk] for k in FIELDS})
        z, cls, emb = actor.forward_actions(collate_v23([rows], torch.device("cpu")))
        outputs.append((z[0], emb[0]))
    return torch.cat([r[0] for r in outputs]), cls, torch.cat([r[1] for r in outputs])


def item(a):
    if a[0] == "DirectedDeath":
        return (a[4], a[1])
    if a[0] in TARGETED and len(a)>2 and a[2]:
        return (a[0], a[1])
    return None


def grouped_choice(actions, z, mode):
    """Original T=1 group mass, then conditional greedy. No size correction on old logits."""
    if mode not in ("E5","E6"):
        return int(z.argmax())
    groups = {}
    for i,a in enumerate(actions):
        key = item(a) if mode=="E5" else a[0] if a[0] in ("PlayHand","Discard") else None
        groups.setdefault(key if key is not None else i, []).append(i)
    if all(len(g)==1 for g in groups.values()):
        return int(z.argmax())
    best = max(groups.values(), key=lambda g: float(torch.logsumexp(z[g],0)))
    return best[int(z[best].argmax())]


def target_pack(pack, index, obs, raw):
    """Rescore only the winning item's conditional distribution. Its old mass is immutable."""
    kind, slot = item(pack["actions"][index])
    template = next(a for a in raw if a[:2] == [kind,slot] and len(a)>2 and a[2])
    card,_ = bc_pilot.resolve_card(obs, template)
    key = bc_pilot.card_key(card)
    hand = obs["hand"]
    budget = v._hand_budget(raw, len(hand), MAX_FREE)
    actions = all_targets(obs, template, key, budget)
    assert actions, (kind, key)
    rows = {k: np.repeat(pack[k][index:index+1], len(actions), axis=0) for k in FIELDS}
    keys = v.active(obs)
    for j,a in enumerate(actions):
        f = rows["c_num"][j]
        ids = a[2:4] if a[0]=="DirectedDeath" else a[2]
        rows["c_card_mask"][j] = v._card_mask_row(ids,len(hand))
        f[32:] = 0
        if pack["phase"] == "combat":
            if key == "c_death":
                v._death_features(f,obs,a,9)
        else:
            vals = [v._card_value_score(hand[t],obs) for t in ids]
            gain = sum(vals)/len(vals)
            if key=="c_death":
                gain = vals[1]-vals[0]
                src = hand[ids[1]]
                f[28:32] = ((v.RANK_TO_IDX.get(src.get("rank"),-1)+1)/13,
                            src.get("key")=="m_glass",src.get("key")=="m_steel",src.get("seal")=="Red")
            elif key=="c_hanged_man":
                gain = 1-gain
            f[22] = np.clip(gain/2, -2, 2)
        v.describe(f,obs,a,keys)
    return dict(pack, actions=actions, **rows)


def legacy_row(pack, a, p, mode):
    """Isolate E0's historical fallback. Every E1a pair has its own explicit plan."""
    jp = pack["p_plans"][a][p]
    hp = pack["move_plans_by_p"].get((a,p))
    if mode == "E0" and hp is None:
        hp = pack["move_plans"].get(a)
    if hp and len(hp.left)+len(jp.swaps)>MAX_FREE:
        assert mode=="E0"
        hp = None
    return PlanResult.from_joker(jp,hp,subset=tuple(pack["actions"][a][1]))


def legacy_choice(pack, a, i, mode, meter, scorer):
    """E1a binds the advertised best score to a matching whole plan. No low mask yet."""
    plans = [legacy_row(pack,a,k,mode) for k in range(len(pack["p_plans"][a]))]
    if mode=="E0" or len(plans)==1 or meter.base is None:
        return plans[i]
    # Recover which of the two legacy rows actually supplied the advertised
    # log-score. E1a never searches new orders or promotes a heuristic to a proof.
    lethal = bool(pack["c_num"][a,6])
    advertised = float(pack["c_num"][a,2])
    best = max(range(len(plans)), key=lambda k: pack["p_plans"][a][k].score_ratio)
    if not best or pack["p_plans"][a][best].score_ratio <= 1.001:
        return plans[0 if lethal else i]
    if not lethal and i not in (0,best):
        return plans[i]  # deliberate copy target chosen by the conditional head
    for k in (0,best):
        p = plans[k]
        view = v._apply_joker_perm_obs(meter.obs,p.joker_perm)
        if v.HandOrder.create(view,MAX_FREE) is not None:
            plans[k] = meter.check(p)
        else:
            e,c,b = v._score_subsets_fast(view,[p.subset],scorer)[0]
            plans[k] = replace(p, estimated_score=0 if b else e, heuristic_conservative=0 if b else c)
    def rank(k):
        p = plans[k]
        bound = p.heuristic_conservative if p.engine_lower_bound is None else p.engine_lower_bound
        matches = abs(min(1.5,math.log1p(p.estimated_score)/15)-advertised)<1e-6
        return (lethal and bound>=meter.needed, matches, k==i, -p.total_swap_cost)
    if lethal and i in (0,best) and rank(i)[0]:
        return plans[i]
    return plans[max((0,best),key=rank)]


def audit_legacy_options(pack, mode, meter):
    """Search for witnesses independently of V23's potentially wrong lethal bit."""
    if meter.base is None:
        return
    seen = set()
    f = pack["c_num"]
    rows = np.flatnonzero(f[:,0])
    for a in sorted(rows, key=lambda i:(f[i,6],f[i,2]), reverse=True):
        if meter.used>=meter.limit-3 or any(p.certified_lethal for p in meter.cache.values()):
            break
        sig = signature(meter, tuple(pack["actions"][a][1]))
        if sig in seen:
            continue
        seen.add(sig)
        for j in range(len(pack["p_plans"][a])):
            if meter.check(legacy_row(pack,a,j,mode),ceiling=meter.limit-3).certified_lethal:
                break


def choose(actor, scorer, mode, obs, raw, meter, kw, stats, legacy_cap=False):
    phase = obs["phase"]
    combat = phase == "selecting_hand"
    legacy = mode in ("E0","E1a")
    if combat:
        if legacy:
            forced, pack = v.build_combat_decision_v23(obs, raw, scorer, **kw)
        else:
            forced, pack = build_combat(obs,raw,scorer,mode,meter,legacy_cap=legacy_cap,**kw)
    elif phase in ("blind_select","round_eval"):
        forced,pack = v.build_blind_select_decision_v23(obs,raw,**kw)
    else:
        forced,pack = v.build_shop_decision_v23(obs,raw,**kw)
        if forced and mode == "E5" and item(forced[0]):
            forced,pack = v.build_shop_decision_v23(obs,raw,force_include_action=forced[0],**kw)
    if forced:
        act, jp, *hp = forced
        if isinstance(jp,PlanResult):
            return act, jp, jp.certified_lethal
        sub = tuple(act[1]) if act[0]=="PlayHand" else ()
        return act, PlanResult.from_joker(jp,hp[0] if hp else None,subset=sub), bool(sub)
    z, cls, emb = score(actor,pack,chunk=512 if mode in ("E4","E5","E6") else len(pack["actions"]))
    a = grouped_choice(pack["actions"], z, mode)
    act = pack["actions"][a]
    jps = pack["p_plans"][a]
    if mode=="E5" and item(act):
        full = target_pack(pack,a,obs,raw)
        # Targeted commits never have a non-identity joker branch in frozen V23.
        assert len(jps)==1 and not jps[0].swaps
        act = full["actions"][int(score(actor,full)[0].argmax())]
        stats["target_expansions"] += 1
    i = 0
    if len(jps)>1:
        feat = torch.from_numpy(v._pack_p_feats(jps))[None]
        mask = torch.ones((1,len(jps)),dtype=torch.bool)
        i = int(actor.score_plans(cls,emb[a:a+1],feat,mask)[0].argmax())
    if legacy and combat:
        # Audit a witnessed earlier lethal even when the selected action is a discard.
        if act[0]=="PlayHand":
            plan = legacy_choice(pack,a,i,mode,meter,scorer)
        else:
            plan = PlanResult.from_joker(jps[i])
        audit_legacy_options(pack,mode,meter)
        return act,plan,bool(act[0]=="PlayHand" and pack["c_num"][a,6])
    if act[0]=="PlayHand":
        s = tuple(act[1])
        plan = pack["table"].commit(s,pack["choices"][s][i])
        return act, plan, plan.certified_lethal
    return act,PlanResult.from_joker(jps[i]),False


def audit_play(plan, claim, meter, obs, raw, stats):
    current = meter.check(plan)
    if current.engine_lower_bound is None:
        stats["unknown_selected"] += 1
        return current
    if claim and not current.certified_lethal:
        stats["false_certified_lethal"] += 1
    if current.certified_lethal:
        stats["certified_plays"] += 1
    if current.joker_swaps:
        keep = PlanResult(tuple(range(len(obs["jokers"]))),hand_swap_plan=current.hand_swap_plan,
                          subset=current.subset)
        old = meter.check(keep)
        if old.engine_lower_bound is not None and old.engine_lower_bound < current.engine_lower_bound:
            stats["joker_reorder_score_gain_n"] += 1
    elif not current.certified_lethal:
        if any(p.subset == current.subset and p.joker_swaps and p.certified_lethal
               for p in meter.cache.values()):
            stats["lethal_missed_due_to_p0_n"] += 1
            return current
        for jp in v.build_joker_plans(obs,raw,["PlayHand",list(current.subset)],MAX_FREE)[1:]:
            if len(jp.swaps)+len(current.hand_swap_plan)>MAX_FREE:
                continue
            alt = replace(PlanResult.from_joker(jp,subset=current.subset),
                          hand_swap_plan=current.hand_swap_plan)
            if meter.check(alt).certified_lethal:
                stats["lethal_missed_due_to_p0_n"] += 1
                break
    return current


def planets(obs):
    return sum(c.get("key") in v.PLANET_TO_HAND for c in obs.get("consumables") or ())


@torch.inference_mode()
def run_game(seed, actor, scorer, mode, *, collect_tape=False, legacy_cap=False):
    assert mode in VALID_MODES
    vk = int.from_bytes(hashlib.blake2b(f"v23eval:{seed}".encode(),digest_size=16).digest()[8:],"little")
    g = Game.new(BACK,STAKE,seed)
    actor.eval()
    stats = Counter()
    tape = []
    kw = dict(pre_boss_jokers=[],max_ante_cleared=0)
    a4_cash = None
    had_lethal = False
    big_at = []
    while g.phase.value != "game_over" and not is_win_state(g.phase.value,int(g.ante),bool(g.won)):
        phase, ante = g.phase.value, int(g.ante)
        obs, raw = public_obs(g.player_view(vk)), raw_legal_actions(g)
        bod = obs["game"]["blind_on_deck"]
        if phase == "blind_select" and bod=="Boss":
            kw["pre_boss_jokers"] = capture_public_joker_keys(obs)
        if phase=="shop" and ante==4 and a4_cash is None:
            a4_cash = obs["game"]["dollars"]
        combat = phase=="selecting_hand"
        meter = None
        idx = (min(8,ante)-1)*3+_blind_slot_offset(bod)
        if combat:
            if ante>=8 and bod=="Boss":
                stats["boss8"] = 1
            if len(obs["hand"])>10:
                stats["big_hand_games"] = 1
                big_at.append(idx)
            before = g.state_hash()
            meter = PreviewBudget(obs,v.can_discard_from_obs(obs,raw))
        act, plan, claim = choose(actor,scorer,mode,obs,raw,meter,kw,stats,legacy_cap)
        play = act[0]=="PlayHand"
        if play:
            plan = audit_play(plan,claim,meter,obs,raw,stats)
        if combat:
            assert g.state_hash()==before and meter.used<=meter.limit
            stats["preview_calls"] += meter.used
            had_lethal |= any(p.certified_lethal for p in meter.cache.values())
            stats["combat_cons"] += act[0] in ("UseConsumable","DirectedDeath")
        stats["p_non_id"] += bool(plan.joker_swaps)
        execute(g,tape,obs,act,plan)
        cleared = combat and g.phase.value=="round_eval"
        if play:
            if plan.certified_lethal and not cleared:
                stats["false_certified_lethal"] += 1
            if meter.base:
                scoring = meter.base.scoring_cards(plan.subset)[1]
            else:
                scoring = v.classify(obs["hand"],plan.subset,v.active(obs))[1]
            stats["glass_plays"] += int(not g.last_score.debuffed and any(
                obs["hand"][i].get("key")=="m_glass" and not obs["hand"][i].get("debuff")
                for i in scoring))
            if cleared or obs["blind"]["key"]=="bl_ox":
                if obs["blind"]["key"]=="bl_ox" and not obs["blind"]["disabled"]:
                    stats["ox_wipes"] += int(obs["game"]["dollars"]>0 and
                        g.last_score.hand_type==obs["game"]["most_played_hand"])
                if cleared:
                    after = public_obs(g.player_view(vk))
                    held = sum(c.get("seal")=="Blue" and not c.get("debuff")
                               for i,c in enumerate(obs["hand"]) if i not in plan.subset)
                    stats["blue_seal_triggers"] += min(held,max(0,planets(after)-planets(obs)))
        if cleared:
            stats["blinds"] += 1
            had_lethal = False
            if bod=="Boss":
                kw["max_ante_cleared"] = max(kw["max_ante_cleared"],ante)
        if cleared or act[0]=="SkipBlind":
            stats["skips"] += act[0]=="SkipBlind"
            stats["reached_blind_idx"] = max(stats["reached_blind_idx"],idx)
    won = is_win_state(g.phase.value,int(g.ante),bool(g.won))
    final = g.state_hash()
    verified = verify_tape(seed,tape,final,back=BACK,stake=STAKE)
    stats["real_mld"] = int(not won and had_lethal)
    # Paired counterfactual holds E5/E6 policy fixed and toggles only the hand cap.
    if big_at and not legacy_cap and mode in ("E4","E5","E6"):
        ref = run_game(seed,actor,scorer,mode,legacy_cap=True)
        assert ref["verified"]
        stats["big_hand_saved"] = int(not ref["won"] and
            any(ref["reached_blind_idx"] < k <= stats["reached_blind_idx"] for k in big_at))
    rec = {k:stats[k] for k in COUNTS}
    rec.update(seed=seed,won=won,verified=bool(verified),ante=int(g.ante),final_state_hash=final,
               a4_cash=a4_cash,blinds=stats["blinds"],boss8=stats["boss8"],
               reached_blind_idx=24 if won else stats["reached_blind_idx"])
    if collect_tape:
        rec["tape"] = tape
    return rec


def summarize(recs, seconds):
    good = [r for r in recs if "error" not in r]
    n = len(good)
    wins = sum(r["won"] for r in good)
    boss = sum(r["boss8"] for r in good)
    cash = [r["a4_cash"] for r in good if r["a4_cash"] is not None]
    return dict(n=n, requested=len(recs), wins=wins, win_rate=wins/max(n,1),
                wilson95=_wilson95(wins,n), boss8=boss, p_win_given_b8=wins/boss if boss else None,
                mean_blinds=sum(r["blinds"] for r in good)/max(n,1),
                mean_reached_blind=sum(r["reached_blind_idx"] for r in good)/max(n,1),
                a4_cash_mean=sum(cash)/len(cash) if cash else None, a4_n=len(cash),
                sec_per_game=seconds/max(len(recs),1), errors=len(recs)-n,
                unverified=sum(not r["verified"] for r in good),
                **{f"a{i}":sum(r["ante"]>=i for r in good) for i in range(5,9)},
                **{k:sum(r[k] for r in good) for k in COUNTS})


def load_actor(path, mode):
    torch.set_num_threads(1)
    blob = torch.load(path,map_location="cpu",weights_only=False)
    if mode in ("E5","E6") and blob.get("version")!="v23_actor_bc":
        raise ValueError("E5/E6 require an original v23_actor_bc checkpoint")
    actor = BalatroV23Actor()
    actor.load_state_dict(blob["actor_state"],strict=True)
    return actor.eval()


def _init(path,mode):
    global _actor, _scorer, _mode
    _actor, _scorer, _mode = load_actor(path,mode), make_fast_scorer(), mode


def _one(seed):
    try:
        return run_game(seed,_actor,_scorer,_mode)
    except Exception:
        return dict(seed=seed,error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path,required=True)
    ap.add_argument("--mode", choices=VALID_MODES,required=True)
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--seed-set",choices=("gate","dev"),default="gate")
    ap.add_argument("--n-games",type=int)
    ap.add_argument("--out-dir",type=Path,required=True,help="Separate directory for each checkpoint/mode")
    args = ap.parse_args()
    seeds = make_v23_seeds("S8GATE",2000) if args.seed_set=="gate" else load_seeds(DEFAULT_DEV_SEEDS)
    if args.workers<1 or (args.n_games is not None and not 1<=args.n_games<=len(seeds)):
        ap.error("invalid worker or game count")
    seeds = seeds[:args.n_games]
    args.out_dir.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    if args.workers==1:
        _init(args.ckpt,args.mode)
        recs = list(map(_one,seeds))
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
                initializer=_init,initargs=(args.ckpt,args.mode)) as pool:
            recs = list(pool.map(_one,seeds))
    summary = summarize(recs,time.monotonic()-start)
    summary.update(version=V231_VERSION,mode=args.mode,seed_set=args.seed_set,
                   metric_notes={
                       "real_mld": "lost blind with at least one public low-roll lethal witness",
                       "false_certified_lethal": "selected lethal claim failed low preview or live clear",
                       "joker_reorder_score_gain_n": "verified gain against same hand swaps, identity jokers",
                       "lethal_missed_due_to_p0_n": "identity failed low check, verified alternative on same subset",
                       "big_hand_saved": "cleared oversized blind not reached or cleared with original cap only",
                       "blue_seal_triggers": "net planet gain at clear capped by visible held blue seals",
                       "glass_plays": "hands with visible scoring glass",
                       "preview_calls": "metered checks including diagnostics, excluding native V23 legacy planner",
                   },
                   ckpt=str(args.ckpt),workers=args.workers,verify_tape=True,greedy=True)
    with (args.out_dir/"games.jsonl").open("w") as f:
        for row in recs:
            f.write(json.dumps(row)+"\n")
    result = json.dumps(summary,indent=2)
    (args.out_dir/"summary.json").write_text(result+"\n")
    print(result)
    return int(bool(summary["errors"] or summary["unverified"]))


if __name__ == "__main__":
    raise SystemExit(main())
