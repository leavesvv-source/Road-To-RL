"""Public lower-bound differential checks against live Jackdaw, without shared memory."""
import sys
from pathlib import Path
from collections import Counter
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage2.control import raw_legal_actions
from stage8_v231.features import build_decision_v231
from jackdaw.core.builder import GameBuilder
from jackdaw.engine import data
from stage8_v231.plan import public_obs,can_preview,PreviewBudget,PlanResult,execute
from stage8.hand_order import _shadow as original_shadow
from stage8.mechanics import CENTERS

JOKERS=sorted(k for k in CENTERS if k.startswith("j_"))
BLINDS=sorted(data.load("blinds"))
ENH=(None,"m_glass","m_lucky","m_stone","m_steel","m_mult","m_wild","m_gold","m_bonus")

def fixture(js=(),boss="bl_small",seed="LTS0",enh=None):
    b=GameBuilder("b_blue",8,seed).ante(7)
    if boss=="bl_big":
        b.step(["SkipBlind"])
    elif boss!="bl_small":
        b.boss(boss)
    for j in js:
        b.joker(j)
    b.select_blind().money(27)
    if enh:
        for k,e in zip(("H_K","H_Q","H_8","H_5","H_2","D_2","S_6","C_K"),enh):
            b.card(k,enhancement=e,seal="Red" if k=="H_K" else None)
    g=b.build()
    if enh:
        g.debug_set_hand([c["sort_id"] for c in g.view("hand")[-len(enh):]])
    return g


def compare(g,o,meter,sub,counts,context):
    """The live low is a diagnostic oracle confined to this test."""
    act=["PlayHand",list(sub)]
    if g.check(act) is not None:
        return
    plan=PlanResult(tuple(range(len(o["jokers"]))),subset=tuple(sub))
    result=meter.check(plan)
    if not meter.base:
        assert result.lethal_status=="unknown" and result.engine_lower_bound is None
        counts["state_excluded"]+=1
        return
    low=meter.base.preview_play(sub,rolls="low").total
    live=g.clone()
    live.step(act)
    actual=live.last_score.total
    counts["compared"]+=1
    if low>actual:
        counts["old_overestimate"]+=1
    if result.engine_lower_bound is None:
        assert not meter.opaque.isdisjoint(sub),context
        counts["opaque"]+=1
        assert not result.certified_lethal
    else:
        assert result.engine_lower_bound==low<=actual,(context,sub,low,actual)
        if result.certified_lethal:
            assert live.phase.value=="round_eval",(context,sub,low,actual)
            counts["certified"]+=1
    assert g.preview_play(sub,rolls="low").total<=actual,(context,sub,"roll bound")


def test_matrix():
    assert len(JOKERS)==150 and len(BLINDS)==30
    counts=Counter()
    for j in JOKERS:
        for bi,boss in enumerate(BLINDS):
            e=ENH[bi%len(ENH)]
            g=fixture((j,),boss,"LTS"+str(bi),[e,None,"m_glass","m_lucky","m_wild","m_mult","m_stone","m_steel"])
            for step in range(2):
                if g.phase.value!="selecting_hand":
                    break
                obs=public_obs(g.player_view(17))
                meter=PreviewBudget(obs,g.discards_left>0)
                before=g.state_hash()
                for sub in ([0],[0,1,2,3,4],[0,7],[2,3,4,5,6],[6]):
                    if max(sub)<len(obs["hand"]):
                        compare(g,obs,meter,sub,counts,(j,boss,step,e))
                assert g.state_hash()==before
                if g.check(["PlayHand",[1]]) is not None:
                    break
                g.step(["PlayHand",[1]])
    assert counts["compared"]>30000 and counts["old_overestimate"]>0
    print("150 jokers x 30 blinds",dict(counts),flush=True)


def test_stone():
    # Same public Stone, different private fronts. The shadow's made-up rank
    # must never be used as a lower bound once the enhancement can disappear.
    for js,old,actual in [(("j_vampire",),24,17),(("j_midas_mask","j_pareidolia"),22,15)]:
        g=fixture(js,enh=["m_stone","m_steel","m_lucky","m_mult","m_steel","m_stone"])
        g.debug_set(chips=g.blind.chips-20)
        o=g.player_view(1)
        before=g.state_hash()
        assert o["hand"][5]["front"] is None
        assert original_shadow(o).preview_play([5],rolls="low").total==old
        live=g.clone()
        live.step(["PlayHand",[5]])
        assert live.last_score.total==actual<20<=old and live.phase.value!="round_eval"
        m=PreviewBudget(o,True)
        for move in ((),(5,4,3,2,1)):
            p=PlanResult(tuple(range(len(js))),hand_swap_plan=move,subset=(5,),
                         engine_lower_bound=old,lethal_status="certified")
            q=m.check(p)
            assert q.lethal_status=="unknown" and q.engine_lower_bound is None
            assert not q.certified_lethal and m.used==0
        assert m.check(PlanResult(tuple(range(len(js))),subset=(1,))).engine_lower_bound is not None
        _,pack=build_decision_v231(o,raw_legal_actions(g),game=g)
        assert np.isfinite(pack["c_num"]).all() and np.isfinite(pack["s_num"]).all()
        battle=pack["_battle"]
        assert battle.proofs
        for row,ids in battle.proofs.items():
            for i in ids:
                p=battle.plan(row,i)
                assert p.certified_lethal and m.opaque.isdisjoint(p.subset)
                clone=g.clone()
                execute(clone,[],o,["PlayHand",list(p.subset)],p)
                assert clone.phase.value=="round_eval"
        assert g.state_hash()==before
    g=fixture(["j_vampire"],"bl_plant","LTS15",["m_stone",None,"m_glass","m_lucky","m_wild","m_mult","m_stone","m_steel"])
    g.debug_set(chips=g.blind.chips-20)
    o=g.player_view(4)
    assert original_shadow(o).preview_play([0],rolls="low").total==34
    assert PreviewBudget(o,False).check(PlanResult((0,),subset=(0,))).lethal_status=="unknown"
    g.step(["PlayHand",[0]])
    assert g.last_score.total==8
    g=fixture(["j_stone"],enh=["m_stone"])
    assert PreviewBudget(g.player_view(4),True).check(PlanResult((0,),subset=(0,))).engine_lower_bound>0


def test_swaps():
    g=fixture(["j_cavendish","j_joker"],enh=["m_glass","m_mult","m_mult","m_glass",None])
    g.debug_set(chips=g.blind.chips-1)
    o=g.player_view(1)
    meter=PreviewBudget(o,True)
    before=g.state_hash()
    scores=[]
    for perm,moves in [((0,1),()),((1,0),(("SwapJokersLeft",1),))]:
        for hand in [(),(1,),(2,1)]:
            p=PlanResult(perm,moves,hand,subset=(0,1,2,3,4))
            result=meter.check(p)
            assert result.certified_lethal
            trial=g.clone()
            tape=[]
            execute(trial,tape,o,["PlayHand",list(p.subset)],result)
            assert trial.last_score.total==result.engine_lower_bound and trial.phase.value=="round_eval"
            scores.append(result.engine_lower_bound)
            assert meter.check(p)==result
    assert len(set(scores))>1 and meter.used==6 and g.state_hash()==before


def test_chance_and_counters():
    counts=Counter()
    pairs=[("j_bootstraps","j_bull"),("j_card_sharp","j_supernova","j_loyalty_card"),
           ("j_green_joker","j_banner","j_mystic_summit","j_dusk","j_acrobat"),
           ("j_bloodstone","j_oops","j_hanging_chad","j_lucky_cat"),
           ("j_misprint","j_blueprint","j_brainstorm","j_baseball"),
           ("j_space","j_8_ball","j_oops","j_sock_and_buskin"),
           ("j_raised_fist","j_baron","j_mime","j_shoot_the_moon"),
           ("j_idol","j_ancient","j_castle","j_mail","j_todo_list"),
           ("j_midas_mask","j_pareidolia","j_vampire","j_splash")]
    for js in pairs:
        for i,boss in enumerate(BLINDS):
            # Real blind selection preserves the boss's original face-down/forced cards.
            g=fixture(js,boss,"N"+str(i))
            for t in range(3):
                if g.phase.value!="selecting_hand":
                    break
                o=public_obs(g.player_view(8))
                meter=PreviewBudget(o,g.discards_left>0)
                for sub in ([0],[0,1,2,3,4]):
                    compare(g,o,meter,sub,counts,(js,boss,t))
                if not meter.base:
                    assert not can_preview(o)
                mv=["PlayHand",[0]] if t==0 else ["Discard",[0]]
                if g.check(mv) is not None:
                    break
                g.step(mv)
        for i in range(12):
            g=fixture(js,"bl_tooth" if i%2 else "bl_arm","R"+str(i),
                      ["m_glass","m_lucky","m_lucky","m_lucky","m_wild","m_stone","m_glass","m_steel"])
            g.debug_set(hands=1,discards=0,money=5+i,chips=g.blind.chips-80)
            o=g.player_view(6)
            m=PreviewBudget(o,False)
            assert m.limit==32
            for sub in ([0,1,2,3,4],[2],[5],[2,5,6]):
                compare(g,o,m,sub,counts,(js,i))
    assert counts["certified"] and counts["state_excluded"]
    print("interactions",dict(counts),flush=True)


def tapes():
    from stage8_v231.pretrain import records
    from jackdaw.core.game import Game
    count=Counter()
    games=records()
    assert len(games)==500
    for rec in games:
        g=Game.new("b_blue",8,rec["seed"])
        for i,move in enumerate(rec['tape']):
            if move[0]!="PlayHand":
                g.step(move)
                continue
            o=public_obs(g.player_view(9))
            meter=PreviewBudget(o,g.discards_left>0)
            if meter.base is None:
                g.step(move)
                count["excluded"]+=1
                continue
            p=PlanResult(tuple(range(len(o["jokers"]))),subset=tuple(sorted(move[1])))
            low=meter.base.preview_play(move[1],rolls="low").total
            live_low=g.preview_play(move[1],rolls="low").total
            q=meter.check(p)
            g.step(move)
            actual=g.last_score.total
            count["plays"]+=1
            count["old_overestimate"]+=low>actual
            count["old_false_lethal"]+=low>=meter.needed>actual
            count["opaque"]+=q.engine_lower_bound is None
            count["certified"]+=q.certified_lethal
            count["false_lethal"]+=q.certified_lethal and g.phase.value!="round_eval"
            assert live_low<=actual,(rec["seed"],i,live_low,actual)
            assert q.engine_lower_bound is None or q.engine_lower_bound==live_low,(rec["seed"],i,low,live_low)
    print("500 tapes",dict(count),flush=True)
    assert count["false_lethal"]==0 and count["old_false_lethal"]>=2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes",action="store_true",help="also replay all 500 local Zenith-3 tapes")
    args=parser.parse_args()
    for fn in (test_stone,test_swaps,test_chance_and_counters,test_matrix):
        fn()
        print("PASS",fn.__name__,flush=True)
    if args.tapes:
        tapes()
