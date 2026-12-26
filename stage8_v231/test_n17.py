"""An 18-card hand must yield real raw indices and window-sized features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import stage8_v231.features as F
from stage8_v231.test_step2_b2 import rollout


def test_hand_window():
    seen,real=[],F.Battle
    F.Battle=lambda obs,raw,*a:(seen.append((obs,raw)),real(obs,raw,*a))[1]
    try:
        rollout(0,4,prefix="B2N18")  # Capture one genuine public combat state.
    finally:
        F.Battle=real
    obs,raw=seen[0]
    tmpl=obs["hand"][0]
    extra=[{**tmpl,**{k:v for k,v in c.items() if k!="remaining"}} for c in obs["deck"] if c.get("remaining")][:10]
    hand=[dict(c) for c in obs["hand"]]+extra
    assert len(hand)==18
    hand[17]["forced"]=True
    rem=set(range(len(obs["deck"])))
    deck=[]
    used=0
    for c in obs["deck"]:
        c2=dict(c)
        if c2.get("remaining") and used<10:
            c2["remaining"]=False
            used+=1
        deck.append(c2)
    big={**obs,"hand":hand,"deck":deck,"deck_remaining":len(deck)-18}
    if isinstance(big.get("game"),dict) and "deck_remaining" in big["game"]:
        big["game"]={**big["game"],"deck_remaining":len(deck)-18}
    for k in ("draw_pile","deck_cards_remaining"):
        if k in big:
            big[k]=max(0,big[k]-10)
        if isinstance(big.get("game"),dict) and k in big["game"]:
            big["game"]={**big["game"],k:max(0,big["game"][k]-10)}
    keep,pack=F._window(big),F._build(big,raw)[1]
    acts=pack["actions"]
    assert len(keep)==len(pack["hand_tok_idx"])==16 and keep[-1]==17
    for i in range(0,acts.start,97):
        a,p=acts[i],F.plan_options(pack,i)[0][0]
        assert 17 in a[1] and set(a[1])<=set(keep) and acts.index(a)==i
        assert F.bits([keep.index(x) for x in a[1]])==pack["c_sel"][i]
        if a[0]=="PlayHand":
            assert tuple(p.subset)==tuple(a[1]) and not p.hand_swap_plan
    pos={i:j for j,i in enumerate(keep)}
    out=next(i for i in range(18) if i not in pos)
    assert F._to_window(["DirectedDeath",0,17,keep[0],"UseConsumable"],pos)==["DirectedDeath",0,15,0,"UseConsumable"]
    assert F._to_window(["UseConsumable",0,[out]],pos) is None


if __name__=="__main__":
    test_hand_window()
    print("PASS n=18")
