"""One public state, same BC/critic, a four-way masked feature check."""
import os,sys,json,torch,hashlib, numpy as np
from pathlib import Path
from jackdaw.core import GameBuilder
from stage2.control import feature_row,raw_legal_actions, filter_shop_legal,BCShop
from stage3.train import build_actor_critic,TrainConfig
from bc_pilot import collate
v=os.environ.get('BZ_VARIANT','original')
seed=17
model,_=build_actor_critic(TrainConfig(arm='plain',out=Path('/tmp'),seed=seed),torch.device('cpu'))
model.eval()
g=GameBuilder('b_blue',8,'COUPLE001').select_blind().chips(299).money(25).joker('j_duo',rental=True).build()
g.step(['PlayHand',[5,6]]);g.step(['CashOut'])
o=g.player_view(seed)
actions=filter_shop_legal(o,raw_legal_actions(g),set(),set(),0)
f,r=feature_row(o,actions)
*inp,_=collate([f],torch.device('cpu'))
with torch.inference_mode():
 logits,val=model(*inp)
 x,_=BCShop().score(o,actions)
 assert torch.allclose(x,logits[0],atol=1e-6)
digest=hashlib.sha256()
for k,t in model.state_dict().items():
 digest.update(k.encode());digest.update(t.cpu().numpy().tobytes())
summary=dict(sha=digest.hexdigest(),logits=x.tolist(),value=val.item(),state=f[0].tolist(),cand=f[3].tolist())
if v!='original':
 import stage4.econ as e,stage4.build as b
 from bc_pilot import dedup_legal
 acts=dedup_legal(actions,0)[0]
 assert len(f[0])==20+e.STATE_DIM+b.STATE_DIM
 assert f[3].shape[1]==17+e.CAND_DIM+b.CAND_DIM
 for mod,key,i,j in [(e,'econ',20,17),(b,'build',20+e.STATE_DIM,17+e.CAND_DIM)]:
  state,cand=mod.features(o,acts)
  if v in [key,'both']:assert np.any(state) and np.any(cand)
  else:state,cand=np.zeros_like(state),np.zeros_like(cand)
  assert np.array_equal(f[0][i:i+len(state)],state),key
  assert np.array_equal(f[3][:,j:j+mod.CAND_DIM],cand),key
 ref=json.load(open('logs/init-original.json'))
 assert np.allclose(summary['logits'],ref['logits'],atol=1e-5,rtol=1e-6)
 assert abs(summary['value']-ref['value'])<1e-5
 if v!='base':assert digest.hexdigest()==json.load(open('logs/init-base.json'))['sha']
Path('logs/init-'+v+'.json').write_text(json.dumps(summary))
print(v,f[0].shape,f[3].shape,digest.hexdigest()[:10],val.item(),int(x.argmax()))
