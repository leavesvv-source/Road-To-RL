"""Six local CPU gates. No server, no evaluation seeds, no persistent weights."""
import copy
from itertools import combinations
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
import torch
from jackdaw.core.builder import GameBuilder
from stage2.control import BACK, STAKE, raw_legal_actions
from stage8_v231.features import TOK, build_decision_v231, plan_options
from stage8_v231.native import CombatBatch, bits
from stage8_v231.model import (BalatroV231Actor,BalatroV231Critic,collate_ragged_v231,
    two_level_logp,two_level_greedy,two_level_entropy,sample_ragged)
from stage8_v231.pretrain import records,train
from stage8_v231.test_step1 import hand,CARDS


def fixture(boss):
    return (GameBuilder(back=BACK,stake=STAKE,seed="V231")
        .boss(boss).joker("j_green_joker").joker("j_trousers").joker("j_odd_todd")
        .select_blind().build())


def pack(g):
    return build_decision_v231(g.player_view(21),raw_legal_actions(g),audit=True,game=g)[1]


def test_native():
    subprocess.run(["bash",str(HERE/"build_native.sh")],check=True)
    for boss in ("bl_final_bell","bl_eye","bl_mouth","bl_psychic","bl_hook","bl_house","bl_serpent"):
        g=fixture(boss)
        o=g.player_view(42)
        if boss=="bl_eye":
            o["blind"]["eye_hands"]=["Pair"]
        b=CombatBatch(o,True,mode="shadow")
        f=b.emit()
        n=len(b.legal)
        assert n==(99 if boss=="bl_final_bell" else 218)
        if boss=="bl_hook":
            assert f[:n,74].all()
        if boss=="bl_psychic":
            assert (f[:n,74]==(f[:n,1]>.6)).all()
        # Independent brute force over the actual remainder, including Bell.
        for j,i in enumerate(b.legal):
            for disc in (0,1):
                row=f[j+disc*n]
                if row[74]:
                    continue
                allowed=(b.masks&b.masks[i])==0
                if boss=="bl_eye" and not disc:
                    allowed &= b.cls[:,0]!=b.cls[i,0]
                if boss=="bl_mouth" and not disc:
                    allowed &= b.cls[:,0]==b.cls[i,0]
                rest=b.selected[allowed,0].max(initial=0)
                assert abs(row[72]-math.log1p(rest)/15)<1e-5
        o["current_round"]["hands_left"]=1
        assert not CombatBatch(o,False,mode="shadow").emit()[:,72].any()
    for n in (11,12,13):
        o=hand((CARDS+("C_9","S_6","H_9","H_8","C_2"))[:n]).player_view(11)
        b=CombatBatch(o,True,mode="shadow")
        f=b.emit()
        assert len(f)==2*sum(math.comb(n,k) for k in range(1,6))
        assert list(b.masks)==[bits(sub) for k in range(1,6) for sub in combinations(range(n),k)]
    o=hand().player_view(12)
    # Keep four hearts and four distinct ranks. Draw four out of six.
    o["deck"]=[dict(c,remaining=True) for c in o["deck"] if c["front"] in
               ("H_3","D_A","D_3","C_5","D_Q","C_9")]
    o["deck_size"]=6
    b=CombatBatch(o,True,mode="shadow")
    row=b.emit()[len(b.legal)+list(b.masks).index(240)]
    assert abs(row[75]-4/6)<1e-6 and abs(row[76]-14/15)<1e-6


def test_no_leak():
    g=fixture("bl_house")
    o=g.player_view(11)
    assert any(c.get("face_down") for c in o["hand"])
    altered=copy.deepcopy(o)
    for i,c in enumerate(altered["hand"]):
        c.update(rank="King" if i%2 else "2",suit="Hearts",seal="Red",key="m_glass",edition="foil",
                 front="H_K",id=10000+i)
    altered["deck"].reverse()
    packs=[]
    for obs in (o,altered):
        b=CombatBatch(obs,True)
        assert b.meta[4]==obs["deck_size"]+8
        p=build_decision_v231(obs,raw_legal_actions(g),audit=True)[1]
        packs.append([x.tobytes() for x in (b.scores,b.cls,b.emit(),p["s_num"],p["s_obj"],
                      p["c_num"],p["c_obj"],p["c_sel"])])
    assert packs[0]==packs[1]


def test_shelf():
    b=GameBuilder(back=BACK,stake=STAKE,seed="PACK3")
    for j in ("j_joker","j_duo","j_green_joker","j_runner","j_square"):
        b.joker(j)
    g=b.select_blind().chips(300).money(50).step(["PlayHand",[0]],["CashOut"]).build()
    o,raw=g.player_view(11),raw_legal_actions(g)
    assert len(o["jokers"])==o["game"]["joker_slots"]
    assert ["BuyCard",0] not in raw
    feats=[]
    for k in ("j_odd_todd","j_blueprint"):
        o["shop"]["jokers"][0]["key"]=k
        p=build_decision_v231(o,raw,audit=True)[1]
        offer=np.flatnonzero(p["s_type"]==TOK["SHOP_OFFER"])[0]
        assert p["s_num"][offer,12] and not p["s_num"][offer,10]
        assert p["c_entity_tok"][p["actions"].index(["SellCard","jokers",0])]>=0
        feats.append(p)
    batch=collate_ragged_v231(feats)
    a,c=BalatroV231Actor(),BalatroV231Critic()
    z=a(batch)[0]
    v=c(batch)[0]
    assert not torch.equal(*z.chunk(2)) and float((v[0]-v[1]).detach().abs())>0
    v.sum().backward()
    assert all(t.grad is None for t in a.parameters())


def test_temperature():
    for temp in (1.,.25):
        probs=[]
        for n in (1,92):
            z=torch.tensor([1.]*n+[.7],dtype=torch.float64)
            args=(torch.tensor([0]*n+[1]),torch.tensor([0,0]),torch.tensor([n,1]))
            lp=two_level_logp(z,*args,temp,1)
            assert int(two_level_greedy(z,*args,1))==0
            between,within=two_level_entropy(z,*args,temp,1)
            probs.append((lp[:n].exp().sum(),between))
            assert within>=0 and torch.allclose(lp.exp().sum(),torch.tensor(1.,dtype=z.dtype))
            pick=sample_ragged(lp,torch.tensor([0,n+1]),torch.tensor([.9999]))
            assert int(pick)==n
        for x,y in zip(*probs):
            torch.testing.assert_close(x,y,rtol=0,atol=1e-12)


def test_ragged():
    feats=[pack(hand(cons=("c_sun",))),pack(hand(CARDS[:4],js=("j_duo","j_joker")))]
    model=BalatroV231Actor()
    batch=collate_ragged_v231(feats)
    assert len(batch["c_num"])==sum(len(p["c_num"]) for p in feats)
    def run(ref):
        model.zero_grad(set_to_none=True)
        z=model(batch,reference=ref)[0]
        args=(batch["c_grp"],batch["g_state"],batch["g_n"])
        if not ref:
            lp=two_level_logp(z,*args,.25,len(feats))
        else:
            # Ordinary dense softmax inside each state and target set.
            parts=[]
            for i,p in enumerate(feats):
                groups=z[batch["ptr"][i]:batch["ptr"][i+1]].split(p["g_n"].tolist())
                ell=torch.stack([g.logsumexp(0)-math.log(len(g)) for g in groups])
                outer=(ell/.25).log_softmax(0)
                parts.extend(outer[j]+(g/.25).log_softmax(0) for j,g in enumerate(groups))
            lp=torch.cat(parts)
        (-lp[batch["ptr"][:-1]]).sum().backward()
        return lp.detach(),torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    a,ga=run(False)
    b,gb=run(True)
    assert (a-b).abs().max()<1e-5
    assert (ga-gb).norm()/gb.norm()<1e-4
    big=pack(hand(CARDS+("C_9","S_6","H_9","H_8","C_2"),js=("j_green_joker",)))
    z=model(collate_ragged_v231([*feats,big]))[0]
    assert len(z)>=4758
    z.mean().backward()


def test_bc():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path=Path(tmp)/"v231_actor_bc.pt"
        tapes=records(limit=10)
        assert len(tapes)==10
        coverage,metrics=train(tapes,path,workers=4,device="cpu",epochs=1,batch_size=128,check=True)
        audit=coverage["all"]
        assert audit["games"]==10 and audit["claims_checked"]>0
        assert not audit["missing"] and not audit["false_certified_lethal"]
        assert audit["safety_exclusion_rate"]<=.02
        assert all(audit[k]["rate"]==1 for k in ("PlayHand","Discard","CombatTarot","PackTarot","SellCard"))
        actor=BalatroV231Actor()
        actor.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["actor_state"],strict=True)
        assert torch.isfinite(actor(collate_ragged_v231([pack(hand())]))[0]).all()
        assert math.isfinite(metrics["val"]["nll"])


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.mha.set_fastpath_enabled(False)
    start=time.monotonic()
    for fn in (test_native,test_no_leak,test_shelf,test_temperature,test_ragged,test_bc):
        fn()
        print("PASS",fn.__name__,round(time.monotonic()-start,2),flush=True)
