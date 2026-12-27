"""Add actual public Boss views with reference actions from the original engine."""
import gzip, json
from pathlib import Path
from advisor import emulate, policy as p, schema
from advisor.pack_cases import FIELDS

folder=Path(__file__).parent/'cases'
def load(name):
    return list(map(json.loads,gzip.open(folder/name)))
def main():
    p.setup()
    models=p.Models('models')
    base=p.template()
    rows=load("full.jsonl.gz")
    start=next(r["table"] for r in rows if r["table"]["state"].get("phase")=="blind_select" and r["table"]["state"]["game"]["blind_on_deck"]=="Boss" and r["table"]["state"]["jokers"])
    new=[]
    for b in ('bl_house','bl_mark','bl_wheel','bl_fish','bl_final_acorn'):
        for seed in range(50):
            v=p.restore(base,start)
            v["blinds"]["Boss"]["key"]=b
            g=p.Game.from_player_view(v,seed=f"PUBLIC{seed}")
            g.step(["SelectBlind"])
            if b=="bl_fish":
                g.step(["PlayHand",[0,1,2]])
            x=p.player_view(g,3)
            if x['phase']=='selecting_hand' and any(c['face_down'] for c in x['hand']+x['jokers']):
                break
        else: raise ValueError(b)
        t=emulate.export(x)
        assert schema.valid(t)
        y=p.restore(base,t)
        assert p.raw_legal_actions(g)==p.raw_legal_actions(p.Game.from_player_view(y)),b
        row={'table':t}
        for model in models.actors:
            ref=models.answer(model,x)
            got=models.answer(model,y)
            assert all(ref[k]==got[k] for k in FIELDS),(b,ref,got)
            direct=p.decide(models.actors[model],p.public_obs(x),p.raw_legal_actions(g),x["game"]["ante"]-1,[])
            assert direct[0][0]=={'SellJoker':'SellCard','SellConsumable':'SellCard'}.get(ref['action'],ref['action']),direct[0]
            row[model]={k:ref[k] for k in FIELDS}
            print(b,model,ref['action'],ref['slots'])
        new.append(row)
    for name in ('few.jsonl.gz','full.jsonl.gz'):
        original=load(name)
        if original[-1]['table']['state'].get('blind',{}).get('key')=='bl_final_acorn':
            original=original[:-5]
        (folder/name).write_bytes(gzip.compress(b''.join(json.dumps(r,separators=(',',':')).encode()+b'\n' for r in original+new),mtime=0))
if __name__=='__main__':
    main()
