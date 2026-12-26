"""Integration against the locally installed Jackdaw 1.3.0, never private policy inputs."""
from collections import Counter
from itertools import combinations
from typing import get_args

import numpy as np
from jackdaw.core.builder import GameBuilder
from jackdaw.engine import data as jd
from jackdaw.engine.actions import Action

from stage2.control import BACK, STAKE, raw_legal_actions
from stage5.actions import perm_to_swaps
from stage8.features import build_combat_decision, build_shop_decision, build_blind_select_decision
from stage8.hand_order import expand_move, public_obs
from stage8.mechanics import SELECTORS, follow_selection
from stage8.pretrain import _teacher_path
from stage8.rollout import _EnvSlot, make_fast_scorer
from stage8.vocab import ACTION_KIND_TO_ID, TOKEN_TYPE_TO_ID, obj_id

SCORER = make_fast_scorer()


def build():
    return GameBuilder(back=BACK,stake=STAKE,seed="S8TEST")


def shop():
    return build().money(150).select_blind().chips(500).step(["PlayHand",[0]],["CashOut"])


def decision(g,free=0,bought=None):
    o = public_obs(g.player_view(3))
    raw = raw_legal_actions(g)
    kw = dict(pre_boss_jokers=[],free_in_row=free)
    if o["phase"] == "selecting_hand":
        _,p = build_combat_decision(o,raw,raw,SCORER,reordered_this_hand=False,cons_used_this_hand=0,**kw)
    elif o["phase"] in ("blind_select","round_eval"):
        _,p = build_blind_select_decision(o,raw,**kw)
    else:
        p = build_shop_decision(o,raw,bought_keys=bought or set(),sold_keys=set(),shop_visit_steps=0,
                                reordered_this_shop=False,**kw)
    return o,p


def token(p,kind,key):
    mask = (p["s_type"]==TOKEN_TYPE_TO_ID[kind]) & (p["s_obj"]==obj_id(key))
    assert mask.any(), (kind,key)
    return p["s_num"][mask][0]


def row(p,a):
    return p["c_num"][p["actions"].index(a)]


def execute(g,p,i,free=0):
    a = p["actions"][i]
    assert a[0] not in SELECTORS
    if a[0]=="ReorderJokers":
        moves = perm_to_swaps(tuple(a[1]))
        assert 0 < len(moves) <= 10-free
    else:
        moves = expand_move(a,p.get("move_plans",{}).get(i),len(g.player_view(1)["hand"]),10-free)
    for m in moves:
        g.step(m)
    return moves


def check_page(g,o,p,*,deep=False,free=0):
    n = len(p["actions"])
    assert n and len(p["c_kind"]) == len(p["c_obj"]) == len(p["c_num"]) == n
    assert (p["c_kind"]>0).all() and np.isfinite(p["c_num"]).all() and np.isfinite(p["s_num"]).all()
    for i,a in enumerate(p["actions"]):
        if a[0] in SELECTORS:
            if deep:
                yield from check_page(g,o,follow_selection(p,o,a,free),deep=True,free=free)
        else:
            execute(g.clone(),p,i,free)
            yield a


def test_catalog():
    assert {k.__name__ for k in get_args(Action)} <= ACTION_KIND_TO_ID.keys()
    centers = jd.load("centers")
    counts = Counter()
    for k in jd.load("blinds"):
        if k in ("bl_small","bl_big"):
            continue
        g = build().joker("j_joker").boss(k).select_blind().build()
        o,p = decision(g)
        assert o["blind"]["key"] == k and p["s_obj"][0] == obj_id(k)
        assert list(check_page(g,o,p))
        counts["Boss"]+=1
    for key,entry in centers.items():
        family = entry.get("set")
        if family not in ("Joker","Tarot","Spectral","Planet","Booster","Voucher"):
            continue
        assert obj_id(key)>2
        if family == "Joker":
            g = build().joker(key).select_blind().build()
            o,p = decision(g)
            token(p,"JOKER",key)
            assert list(check_page(g,o,p))
        elif family in ("Tarot","Spectral","Planet"):
            b = build().joker("j_joker")
            if key == "c_fool":
                b.consumable("c_pluto").step(["UseConsumable",0,None])
            g = b.consumable(key).select_blind().build()
            o,p = decision(g)
            uses = [m for m in raw_legal_actions(g) if m[0]=="UseConsumable"]
            assert uses, key
            for a in uses:
                if key=="c_death":
                    a = ["DirectedDeath",a[1],*a[2],"UseConsumable"]
                assert _teacher_path(o,p,a,0),key
            for i,a in enumerate(p["actions"]):
                if a[0] in ("UseConsumable","DirectedDeath"):
                    execute(g.clone(),p,i)
                if a[0]=="ChooseCards" and a[1][0]=="UseConsumable":
                    assert list(check_page(g,o,follow_selection(p,o,a,0),deep=True))
        else:
            g = shop().shop_item(key).build()
            o,p = decision(g)
            kind = "OpenBooster" if family=="Booster" else "RedeemVoucher"
            idx = len(o["shop"]["boosters" if family=="Booster" else "vouchers"])-1
            i = p["actions"].index([kind,idx])
            assert p["c_obj"][i]==obj_id(key)
            execute(g,p,i)
            if family == "Booster":
                o,p = decision(g)
                token(p,"PACK",o["pack"]["kind"])
                assert list(check_page(g,o,p,deep=True))
                for a in raw_legal_actions(g):
                    if a[0] == "PickPackCard":
                        assert any((b[0]==a[0] and b[1]==a[1]) or
                                   (b[0]=="DirectedDeath" and b[4]==a[0] and b[1]==a[1]) for b in p["actions"])
            else:
                _,p = decision(g)
                token(p,"VOUCHER",key)
        counts[family]+=1
    assert counts == dict(Boss=28,Joker=150,Booster=32,Voucher=32,Tarot=22,Spectral=18,Planet=12)
    print("[PASS] real catalog probes",dict(counts))


def test_cross_phase():
    for k, key in (("bl_final_leaf","j_joker"),("bl_final_vessel","j_luchador"),("bl_plant","j_luchador")):
        g = build().joker(key).boss(k).select_blind().build()
        o,p = decision(g)
        a = ["SellCard","jokers",0]
        assert row(p,a)[37 if k=="bl_final_leaf" else 38]
        slot = _EnvSlot(SCORER)
        slot.reset("S8TEST",2)
        slot.g = g
        slot.step_until_decision()
        assert slot.apply_action(slot.pending_pack["actions"].index(a),0.,0.) is None
        after = g.player_view(1)
        assert after["blind"]["disabled"] and not any(c["debuff"] for c in after["hand"])
        if k=="bl_final_vessel":
            assert o["blind"]["chips"] == after["blind"]["chips"]*3
    for k in ("bl_eye","bl_mouth"):
        g = build().boss(k).select_blind().step(["PlayHand",[0]]).build()
        o,p = decision(g)
        assert token(p,"HAND_TYPE","High Card")[6 if k=="bl_eye" else 7]
        assert token(p,"HAND_TYPE",o["game"]["most_played_hand"])[5]
    g = build().consumable("c_pluto").consumable("c_fool").step(["UseConsumable",0,None]).build()
    o,p = decision(g)
    token(p,"LAST_TAROT","c_pluto")
    assert p["c_obj"][p["actions"].index(["SkipBlind"])] == obj_id(o["blinds"]["Small"]["tag"])
    execute(g,p,p["actions"].index(["UseConsumable",0,None]))
    assert g.player_view(1)["consumables"][0]["key"]=="c_pluto"
    g.step(["SkipBlind"])
    o,p = decision(g)
    token(p,"TAG","tag_double")
    assert p["c_obj"][p["actions"].index(["SkipBlind"])] == obj_id(o["blinds"]["Big"]["tag"])
    for retcon in (False,True):
        b = shop()
        for v in (["v_directors_cut","v_retcon"] if retcon else ["v_directors_cut"]):
            b.shop_item(v)
            b.step([a for a in raw_legal_actions(b.build()) if a[0]=="RedeemVoucher"][-1])
        g = b.build()
        o,p = decision(g)
        assert o["blind"] is None and p["s_obj"][0] == obj_id(o["blinds"]["Boss"]["key"])
        g.step(["NextRound"])
        before = g.dollars
        o,p = decision(g)
        execute(g,p,p["actions"].index(["RerollBoss"]))
        assert g.dollars == before-10 and g.player_view(1)["game"]["boss_rerolled"]
        assert (["RerollBoss"] in decision(g)[1]["actions"]) == retcon
    # Replace the shop offer only in this test fixture, preserving its slot.
    g = build().joker("j_campfire").money(100).select_blind().chips(400).step(["PlayHand",[0]],["CashOut"]).build()
    offer = g.view("shop_jokers")
    d = build().joker("j_diet_cola").build().view("jokers")[0]
    d["sort_id"] = offer[0]["sort_id"]
    offer[0] = d
    g.replace_view("shop_jokers",offer)
    g.step(["BuyCard",0])
    _,p = decision(g,bought={"j_diet_cola"})
    a = ["SellCard","jokers",1]
    assert row(p,a)[39] and row(p,a)[41]
    execute(g,p,p["actions"].index(a))
    assert g.player_view(1)["jokers"][0]["ability"]["x_mult"]==1.25
    token(decision(g)[1],"TAG","tag_double")
    b = build().joker("j_joker").joker("j_luchador").consumable("c_hermit")
    for phase in ("blind_select","selecting_hand","round_eval","shop","pack_opening"):
        g=b.build()
        assert g.phase.value==phase
        o,p=decision(g)
        for a in (["SellCard","consumables",0],["SellCard","jokers",1],["UseConsumable",0,None],["ReorderJokers",[1,0]]):
            execute(g.clone(),p,p["actions"].index(a))
        _,empty = decision(g,10)
        assert not any(a[0] in ("ReorderJokers","ArrangeHand") for a in empty["actions"])
        if phase=="blind_select":
            b.select_blind()
        elif phase=="selecting_hand":
            b.chips(500).step(["PlayHand",[0]])
        elif phase=="round_eval":
            b.step(["CashOut"])
        elif phase=="shop":
            b.money(50).shop_item("p_spectral_normal_1").step(["OpenBooster",2])
    print("[PASS] public blind/tag, Fool, Director/Retcon, sales, five phases, shared free limit")


def test_growth():
    from stage8.test_stage8 import _hand as make_hand
    def ready(cards,keys):
        g = make_hand(cards,keys)
        g.debug_set(chips=299)
        return g
    plain = [(r,{}) for r in ("S_K","H_2","C_2","H_9","D_9","C_6")]
    g=ready(plain,["j_green_joker","j_trousers","j_square","j_wee","j_supernova"])
    o,p=decision(g)
    assert o["current_round"]["hands_left"]>1 and p["c_num"][:,6].max()==1
    a=["PlayHand",[1,2,3,4]]
    f=row(p,a)
    assert f[36] and f[37] and f[38] and f[44] and f[47] and f[6]
    execute(g,p,p["actions"].index(a))
    ab=[j["ability"] for j in g.player_view(1)["jokers"]]
    assert (ab[0]["mult"],ab[1]["mult"],ab[2]["extra"]["chips"],ab[3]["extra"]["chips"])==(1,2,4,16)
    for key,kind,col in (("j_dna","PlayHand",48),("j_sixth_sense","PlayHand",49),
                         ("j_burnt","Discard",50),("j_trading","Discard",51)):
        g=ready(plain,[key])
        o,p=decision(g)
        a=[kind,[5]]
        if key=="j_burnt":
            a=[kind,[1,2]]
        assert row(p,a)[col] and p["c_num"][:,6].max()==1
        execute(g,p,p["actions"].index(a))
        v=g.player_view(2)
        if key=="j_dna":
            assert len(v["deck"])==len(o["deck"])+1
        if key=="j_sixth_sense":
            assert len(v["deck"])==len(o["deck"])-1 and len(v["consumables"])==1
        if key=="j_burnt":
            assert v["hands"]["Pair"]["level"]==2
        if key=="j_trading":
            assert len(v["deck"])==len(o["deck"])-1 and v["game"]["dollars"]==o["game"]["dollars"]+3
    for play,bus,obelisk in (([0],0,5.2),([1,2],6,1)):
        g=ready(plain,["j_ride_the_bus","j_obelisk"])
        h=g.view("hands")
        h["Pair"]["played"]=1
        g.replace_view("hands",h)
        js=g.view("jokers")
        js[0]["ability"]["mult"]=5
        js[1]["ability"]["x_mult"]=5
        g.replace_view("jokers",js)
        _,p=decision(g)
        a=["PlayHand",play]
        f=row(p,a)
        assert f[39]==(bus==0) and f[40]==(bus>0) and f[41]==(obelisk==1) and f[42]==(obelisk>1)
        execute(g,p,p["actions"].index(a))
        j=g.player_view(1)["jokers"]
        assert j[0]["ability"]["mult"]==bus and j[1]["ability"]["x_mult"]==obelisk
    g=ready([("S_2",{"enhancement":"m_mult"}),("H_3",{}),("S_4",{}),("H_5",{}),("S_6",{})],
            ["j_runner","j_vampire","j_space"])
    _,p=decision(g)
    a=["PlayHand",list(range(5))]
    f=row(p,a)
    assert f[43] and f[45] and f[46]
    execute(g,p,p["actions"].index(a))
    js=g.player_view(1)["jokers"]
    assert js[0]["ability"]["extra"]["chips"]==15 and js[1]["ability"]["x_mult"]==1.1
    g=ready([("D_2",{"seal":"Purple"}),("H_2",{"seal":"Blue"}),("S_3",{"enhancement":"m_gold"}),("C_7",{})],[])
    o,p=decision(g)
    assert row(p,["Discard",[0]])[54]
    assert row(p,["PlayHand",[3]])[55:57].tolist()==[1,1]
    b=g.clone()
    b.step(["Discard",[0]])
    assert len(b.player_view(1)["consumables"])==1
    g.step(["PlayHand",[3]])
    o=g.player_view(1)
    assert o["consumables"][0]["key"]=="c_pluto" and g.dollars>=7
    print("[PASS] growth and reset effects, first play/discard, hold and seal income")


def test_setup_and_selection():
    from stage8.test_stage8 import _hand as make_hand
    for copy in ("j_blueprint","j_brainstorm"):
        g=build().joker(copy).joker("j_joker").joker("j_burglar").build()
        _,p=decision(g)
        perm=[0,2,1] if copy=="j_blueprint" else [2,0,1]
        a=["ReorderJokers",perm]
        assert row(p,a)[52]
        execute(g,p,p["actions"].index(a))
        g.step(["SelectBlind"])
        assert g.hands_left==11
    g=build().joker("j_ceremonial").joker("j_joker",eternal=True).joker("j_sly").build()
    _,p=decision(g)
    move=["ReorderJokers",[0,2,1]]
    assert not row(p,move)[50]
    execute(g,p,p["actions"].index(move))
    g.step(["SelectBlind"])
    js=g.player_view(1)["jokers"]
    assert [j["key"] for j in js]==["j_ceremonial","j_joker"] and js[0]["ability"]["mult"]>0
    g=build().joker("j_invisible").joker("j_joker").select_blind().build()
    j=g.view("jokers")
    j[0]["ability"]["invis_rounds"]=2
    g.replace_view("jokers",j)
    _,p=decision(g)
    a=["SellCard","jokers",0]
    assert row(p,a)[40] and token(p,"JOKER","j_invisible")[21]==1
    execute(g,p,p["actions"].index(a))
    assert [j["key"] for j in g.player_view(1)["jokers"]]==["j_joker","j_joker"]
    g=(build().joker("j_ancient").joker("j_castle").joker("j_idol").joker("j_mail")
       .joker("j_todo_list").select_blind().build())
    o,p=decision(g)
    assert token(p,"JOKER","j_idol")[30:32].min()>0
    for name,slot in (("j_ancient",31),("j_castle",31),("j_mail",30),("j_todo_list",32)):
        assert token(p,"JOKER",name)[slot]>0
    # Targets change per round. Use a matching, visible draw from this fixture.
    for key,col in (("j_mail",53),("j_castle",52)):
        assert any(row(p,a)[col] for a in p["actions"] if a[0]=="Discard")
    for k in ("bl_psychic","bl_final_bell"):
        g=build().joker("j_joker").boss(k).consumable("c_strength").select_blind().build()
        o,p=decision(g)
        actions=list(check_page(g,o,p,deep=True))
        for kind in ("PlayHand","Discard"):
            legal={t for m in range(1,6) for t in combinations(range(len(o["hand"])),m)
                   if not g.check([kind,list(t)])}
            reachable={tuple(a[1]) for a in actions if a[0]==kind}
            assert legal==reachable
        if k=="bl_psychic":
            a=next(a for a in p["actions"] if a[0]=="PlayHand" and len(a[1])<5)
            assert row(p,a)[33]
    # A non-shortlisted subset with a card beyond the old nine-slot cutoff.
    g=make_hand([("S_"+r,{}) for r in "AKQJT987654"],[])
    o,p=decision(g)
    a=["PlayHand",[0,2,4,8,10]]
    path=_teacher_path(o,p,a,0)
    assert len(path)>1 and path[-1][0]["c_num"][:,11].max() == 1
    slot=_EnvSlot(SCORER)
    slot.reset("EXPAND",3)
    slot.g=g
    for page,i in path:
        _,done=slot.step_until_decision()
        assert done is None and page["actions"]==slot.pending_pack["actions"]
        slot.apply_action(i,0.,0.)
    assert slot.suffix_tape==[a] and sum(t.selection for t in slot.trs)==len(path)-1
    print("[PASS] setup order, Invisible Joker, round targets, all subsets, bounded manual selection")
