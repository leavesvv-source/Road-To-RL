"""Local CPU-only regression tests. No training or external checkpoint required."""
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path
import math
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from jackdaw.core.builder import GameBuilder

from stage8_v231.exec_ablation import (
    BACK, STAKE, VALID_MODES, BalatroV23Actor, audit_play, build_combat, grouped_choice,
    item, legacy_choice, legacy_row, load_actor, make_fast_scorer, make_v23_seeds, raw_legal_actions,
    run_game, score, summarize, target_pack, v,
)
from stage8_v231.combat import PlayTable, subsets_for, pure_scoring
from stage8_v231.plan import (
    HandOrder, Positions, PlanResult, PreviewBudget, all_targets, best_pair, execute,
)
from stage8_v23.rollout import run_eval_game_v23

torch.set_num_threads(1)
SCORER = make_fast_scorer()
KW = dict(pre_boss_jokers=[],max_ante_cleared=0)
CARDS = ("H_A","H_K","H_Q","H_J","S_9","C_7","D_4","S_2")


def hand(cards=CARDS, js=(), cons=()):
    b = GameBuilder(back=BACK,stake=STAKE,seed="S8TEST").select_blind()
    for j in js:
        b.joker(j)
    for c in cons:
        b.consumable(c)
    for k in cards:
        b.card(k)
    g = b.build()
    # Test fixture construction only. No private labels reach the planner.
    g.debug_set_hand([c["sort_id"] for c in g.view("hand")[-len(cards):]])
    return g


def test_arm():
    g = (GameBuilder(back=BACK,stake=STAKE,seed="S8TEST").boss("bl_arm")
         .consumable("c_pluto").select_blind().build())
    g.step(next(m for m in raw_legal_actions(g) if m[0]=="UseConsumable"))
    g.debug_set(chips=578)
    before = g.state_hash()
    obs,raw = g.player_view(41),raw_legal_actions(g)
    meter = PreviewBudget(obs,True)
    e,c,_ = v._score_subsets_fast(obs,[(0,)],SCORER)[0]
    assert c>=meter.needed==22
    p = PlanResult((),subset=(0,),estimated_score=e,heuristic_conservative=c)
    true = meter.check(p)
    assert true.engine_lower_bound==15 and true.lethal_status=="not_lethal"
    stats = Counter()
    audit_play(p,True,meter,obs,raw,stats)
    assert stats["false_certified_lethal"]==1
    forced,pack = build_combat(obs,raw,SCORER,"E1b",meter,**KW)
    if forced:
        act,result = forced
        stats = Counter()
        audit_play(result,result.certified_lethal,meter,obs,raw,stats)
        assert stats["false_certified_lethal"]==0 and result.certified_lethal
        trial = g.clone()
        execute(trial,[],obs,act,result)
        assert trial.phase.value=="round_eval"
    else:
        assert ["PlayHand",[0]] not in pack["actions"] or not pack["c_num"][pack["actions"].index(["PlayHand",[0]]),6]
    assert meter.used<=12 and g.state_hash()==before
    g.step(["PlayHand",[0]])
    assert g.last_score.total==15 and g.phase.value!="round_eval"


def test_empty_plan():
    g = hand(js=("j_duo","j_joker"))
    o,r = g.player_view(2),raw_legal_actions(g)
    jps = v.build_joker_plans(o,r,["PlayHand",[0,1]],10)
    assert len(jps)>1
    hp = v.SwapPlan((1,), (1,0,2,3,4,5,6,7))
    pack = dict(actions=[["PlayHand",[0,1]]],p_plans=[jps],
                move_plans_by_p={(0,1):hp},move_plans={0:hp})
    assert legacy_row(pack,0,0,"E0").hand_swap_plan==(1,)
    p = legacy_row(pack,0,0,"E1a")
    assert p.hand_swap_plan==() and p.total_swap_cost==0
    tape = []
    execute(g,tape,o,pack["actions"][0],p)
    assert tape==pack["actions"]


def test_legacy_score_binding():
    g = hand(("S_A","H_A","D_K","C_K"), js=("j_cavendish","j_joker","j_green_joker"))
    o,r = g.player_view(99),raw_legal_actions(g)
    o["blind"]["chips"] = 900
    _,pack = v.build_combat_decision_v23(o,r,SCORER,**KW)
    a = pack["actions"].index(["PlayHand",[0,1,2,3]])
    assert pack["c_num"][a,6]
    for mode,expected in (("E0",682),("E1a",1302)):
        meter,stats = PreviewBudget(o,True),Counter()
        plan = legacy_choice(pack,a,0,mode,meter,SCORER)
        checked = audit_play(plan,True,meter,o,r,stats)
        assert checked.engine_lower_bound==expected
        assert stats["lethal_missed_due_to_p0_n"]==int(mode=="E0")
        trial = g.clone()
        execute(trial,[],o,pack["actions"][a],checked)
        assert trial.last_score.total==expected


def test_positions():
    g = hand(js=("j_joker","j_duo","j_green_joker"),cons=("c_death",))
    obs = g.player_view(1)
    js = (("SwapJokersLeft",2),("SwapJokersLeft",1))
    pos = Positions.fold(8,3,[*js,("SwapHandLeft",1)])
    assert pos.joker_new_to_old==(2,0,1)
    assert pos.normalize(obs,["UseConsumable",0,[0,1]])==["DirectedDeath",0,1,0,"UseConsumable"]
    for a in (["SellCard","jokers",0],["PlayHand",[0,5]],["Discard",[1]],
              ["PickPackCard",0,[1,2]],["DirectedDeath",0,1,0,"UseConsumable"]):
        assert pos.inverse().map(pos.map(a))==a
    tape = []
    execute(g,tape,obs,["SellCard","jokers",0],PlanResult((2,0,1),js))
    assert tape[-1]==["SellCard","jokers",1]
    assert [c["key"] for c in g.player_view(12)["jokers"]]==["j_green_joker","j_duo"]


def test_large():
    for n in (11,12,13,16):
        subs = subsets_for(n,(),"E4")
        assert len(set(subs))==len(subs)==sum(math.comb(n,k) for k in range(1,6))
        assert {s for s in subs if len(s)==5}==set(combinations(range(n),5))
        assert not any(len(s)==5 for s in subsets_for(n,(),"E3"))
    assert all(2 in s for s in subsets_for(12,(2,),"E4"))
    g = hand(CARDS+("S_3","D_6","D_8","C_9","H_2"),js=("j_green_joker",))
    o = g.player_view(8)
    assert len(o["hand"])==13
    _,pack = build_combat(o,raw_legal_actions(g),SCORER,"E4",PreviewBudget(o,True),**KW)
    assert sum(a[0] in ("PlayHand","Discard") for a in pack["actions"])==4758
    assert pack["c_card_mask"].shape==(len(pack["actions"]),13)
    with torch.inference_mode():
        actor = BalatroV23Actor().eval()
        assert torch.allclose(score(actor,pack)[0],score(actor,pack,8192)[0],atol=1e-5)


def test_tarots():
    for key,k in (("c_lovers",1),("c_sun",3),("c_death",2),("c_hanged_man",2)):
        g = hand(cons=(key,))
        obs,raw = g.player_view(2),raw_legal_actions(g)
        _,pack = build_combat(obs,raw,SCORER,"E5",PreviewBudget(obs,True),**KW)
        i = next(i for i,a in enumerate(pack["actions"]) if item(a))
        expanded = target_pack(pack,i,obs,raw)
        expected = (set(permutations(range(8),2)) if key=="c_death" else
                    {s for size in range(1,k+1) for s in combinations(range(8),size)})
        seen = set()
        for row,a in enumerate(expanded["actions"]):
            ids = tuple(a[2:4] if key=="c_death" else a[2])
            assert ids not in seen
            seen.add(ids)
            assert set(np.flatnonzero(expanded["c_card_mask"][row]))==set(ids)
            trial = g.clone()
            execute(trial,[],obs,a,PlanResult(()))
            if key=="c_death" and ids==(7,0):
                assert sum(c.get("front")=="H_A" for c in trial.player_view(2)["hand"])==2
        assert seen==expected
        for i,a in enumerate(pack["actions"]):
            if item(a):
                j = expanded["actions"].index(a)
                assert np.allclose(expanded["c_num"][j],pack["c_num"][i])
    bell = hand(cons=("c_sun",)).player_view(3)
    bell["hand"][3]["forced"] = True
    assert len(all_targets(bell,["UseConsumable",0,[0]],"c_sun"))==29


def test_pack_targets():
    for inventory in (False,True):
        b = GameBuilder(back=BACK,stake=STAKE,seed="PACK3")
        if inventory:
            b.consumable("c_death")
        g = (b.select_blind().chips(300).money(50).step(["PlayHand",[0]],["CashOut"])
             .shop_item("p_arcana_normal_1").step(["OpenBooster",2]).build())
        obs,raw = g.player_view(7),raw_legal_actions(g)
        _,pack = v.build_shop_decision_v23(obs,raw,**KW)
        kind = "UseConsumable" if inventory else "PickPackCard"
        i = next(i for i,a in enumerate(pack["actions"]) if a[0]=="DirectedDeath" and a[4]==kind)
        full = target_pack(pack,i,obs,raw)
        assert len(full["actions"])==56
        for j,a in enumerate(full["actions"]):
            p = PlanResult(()).bind(a)
            assert p.total_swap_cost==max(0,a[2]-a[3])
            trial = g.clone()
            moves = execute(trial,[],obs,a,p)
            assert moves[-1][0]==kind
            if a in pack["actions"]:
                assert np.allclose(full["c_num"][j],pack["c_num"][pack["actions"].index(a)])


def test_mask_and_budget():
    g = hand(("S_A","H_A","D_K","C_K"),js=("j_cavendish","j_joker"))
    o,r = g.player_view(2),raw_legal_actions(g)
    f,p = build_combat(o,r,SCORER,"E2",PreviewBudget(o,True),**KW)
    assert f and f[1].certified_lethal and p is None
    f,p = build_combat(o,r,SCORER,"E3",PreviewBudget(o,True),**KW)
    assert not f and len(p["actions"])>1 and np.all(p["c_num"][:,6])
    assert all(a[0]=="PlayHand" for a in p["actions"])
    farm = hand(("S_A","H_A","D_K","C_K"),js=("j_cavendish","j_green_joker"))
    o,r = farm.player_view(9),raw_legal_actions(farm)
    _,p = build_combat(o,r,SCORER,"E3",PreviewBudget(o,True),**KW)
    assert p["has_certified_lethal"] and any(a[0]=="Discard" for a in p["actions"])
    o["current_round"].update(hands_left=1,discards_left=0)
    f,p = build_combat(o,r,SCORER,"E3",PreviewBudget(o,False),**KW)
    assert (f and f[1].certified_lethal) or np.all(p["c_num"][:,6])
    assert pure_scoring([{"key":"j_blueprint"},{"key":"j_photograph"}])
    assert not pure_scoring([{"key":"j_blueprint"},{"key":"j_dna"}])
    assert not pure_scoring([{"face_down":True}])
    before = g.state_hash()
    try:
        execute(g,[],g.player_view(2),["PlayHand",[0]],
                PlanResult((1,0),(("SwapJokersLeft",1),),(1,)*10,subset=(0,)))
    except AssertionError:
        pass
    else:
        raise AssertionError("eleven free moves accepted")
    assert g.state_hash()==before


def test_preview_constraints():
    g = hand(js=("j_cavendish","j_joker"))
    obs,raw = g.player_view(5),raw_legal_actions(g)
    meter = PreviewBudget(obs,True)
    assert meter.limit==12
    for i,s in enumerate(subsets_for(8,(),"E4")[:13]):
        p = PlanResult((0,1),subset=s,heuristic_conservative=1e9)
        result = meter.check(p)
        assert (result.lethal_status=="unknown")== (i>=12)
    assert meter.used==12
    obs["current_round"]["hands_left"]=1
    assert PreviewBudget(obs,False).limit==32
    obs["jokers"][0]["face_down"]=True
    hidden = PreviewBudget(obs,False)
    assert hidden.base is None and "key" not in hidden.obs["jokers"][0]
    assert hidden.check(p).lethal_status=="unknown"
    sub = (0,1,2,3)
    g = hand(("S_A","H_A","D_K","C_K"),js=("j_cavendish","j_joker"))
    o,raw = g.player_view(8),raw_legal_actions(g)
    for target,perm in ((300,(0,1)),(900,(1,0))):
        o["blind"]["chips"] = target
        m = PreviewBudget(o,True)
        t = PlayTable(o,raw,SCORER,"E2",m)
        p = t.commit(sub,t.indices(sub)[0])
        assert p.certified_lethal and p.joker_perm==perm
        assert all(r.total_swap_cost<=10 for r in m.cache.values())
    g = hand(("S_A","H_A","D_K","C_K"),js=("j_photograph","j_hanging_chad"))
    o = g.player_view(7)
    m = PreviewBudget(o,True)
    h = HandOrder(m.base,o["hand"],v.active(o),10)
    est,low = h.optimize(PlanResult((0,1),subset=sub),m,12)
    assert low.engine_lower_bound==1312 and low.hand_swap_plan==(2,1)
    assert best_pair([est,PlanResult((0,1),estimated_score=9999,engine_lower_bound=0)])==(PlanResult((0,1),estimated_score=9999,engine_lower_bound=0),est)


def test_grouping():
    z = torch.tensor([0.,0.,.5])
    assert grouped_choice([["PlayHand",[1]],["PlayHand",[2]],["Discard",[0]]],z,"E6")==0
    assert grouped_choice([["UseConsumable",0,[0]],["UseConsumable",0,[1]],["Discard",[0]]],z,"E5")==0
    assert grouped_choice([["PlayHand",[1]],["PlayHand",[2]],["Discard",[0]]],z,"E4")==2


def test_replay():
    torch.manual_seed(2)
    model = BalatroV23Actor().eval()
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        ck = Path(d)/"fixture.pt"
        torch.save(dict(version="v23_actor_bc",actor_state=model.state_dict()),ck)
        actor = load_actor(ck,"E5")
        torch.save(dict(version="v23_policy",actor_state=model.state_dict()),ck)
        load_actor(ck,"E4")
        for mode in ("E5","E6"):
            try:
                load_actor(ck,mode)
            except ValueError:
                continue
            raise AssertionError("BC-only mode accepted an RL checkpoint")
    for seed in make_v23_seeds("S8GATE",2):
        original = run_eval_game_v23(seed,actor,SCORER,verify=True)
        rows = []
        for mode in VALID_MODES:
            r = run_game(seed,actor,SCORER,mode,collect_tape=True)
            assert r["verified"] and r["tape"] and r["ante"]>=1
            if mode=="E0":
                assert original["verified"] and original["tape"]==r["tape"]
                assert r["final_state_hash"]==original["final_state_hash"]
            if mode not in ("E0","E1a"):
                assert r["false_certified_lethal"]==0
            rows.append(r)
        summary = summarize(rows,1.)
        assert summary["errors"]==summary["unverified"]==0


if __name__=="__main__":
    start = time.monotonic()
    tests = [fn for name,fn in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS",test.__name__)
    print(f"{len(tests)} passed in {time.monotonic()-start:.2f}s")
