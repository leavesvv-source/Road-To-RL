"""V2.4 networks: the V2.3.1 actor plus zero-initialised side inputs, and the 2x2 survival critic."""
from __future__ import annotations
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from stage8_v231.model import BalatroV231Actor
from stage8_v24.clear_after import EXTRA_DIM
from stage8_v24.critic2x2 import CriticV24

ROOT=Path(__file__).resolve().parents[1]
SOURCES=("stage3/fast_tactics.py","stage8/features.py","stage8_v23/features.py","stage8_v231/features.py",
         "stage8_v231/fast_score_core.hpp","stage8_v231/fast_combat.cpp","stage8_v24/score_lift.cpp",
         "stage8_v24/score_lift.py","stage8_v24/clear_after.py","stage8_v24/fast_plan.py","stage8_v24/polish.py")
HIDDEN=64


def fingerprint():
    """Hashes of every source file that defines the features. Stored in each checkpoint."""
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}


class BalatroV24Actor(BalatroV231Actor):
    """V2.3.1 with side(c_extra) added to every candidate. side starts at zero, so logits start equal."""

    def __init__(self,d=128,layers=3):
        super().__init__()
        self.arch=(d,layers)
        if self.arch!=(128,3):
            self._resize(d,layers)
        self.side=nn.Sequential(nn.Linear(EXTRA_DIM,HIDDEN),nn.GELU(),nn.Linear(HIDDEN,d))
        nn.init.zeros_(self.side[2].weight)
        nn.init.zeros_(self.side[2].bias)

    def _resize(self,d,layers):
        """The same network with another width and depth. Item attention keeps its four heads of 16."""
        assert d%32==0
        self.state_in=nn.Sequential(nn.Linear(self.state_in[0].in_features,d),nn.LayerNorm(d),nn.GELU())
        self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        block=nn.TransformerEncoderLayer(d,d//32,4*d,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(block,layers,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        for i,old in enumerate(self.num_proj):
            self.num_proj[i]=nn.Linear(old.in_features,d)
        self.base=nn.Linear(3*d,d,bias=False)
        self.obj_proj=nn.Linear(self.obj_proj.in_features,d,bias=False)
        self.kind_proj=nn.Linear(self.kind_proj.in_features,d,bias=False)
        self.entity_proj=nn.Linear(d,d,bias=False)
        self.q=nn.Linear(self.q.in_features-128+d,64)
        self.kv=nn.Linear(d,128)
        self.cross_out=nn.Linear(64,d)
        self.tail=nn.Sequential(nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d),nn.GELU())
        self.action_out=nn.Linear(d,1)
        self.p_head=nn.Sequential(nn.Linear(self.p_head[0].in_features-256+2*d,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,1))

    def _items(self,b,tok):
        if self.arch[0]==128:
            return super()._items(b,tok)
        first=b["m_first"]
        st,idx=b["c_state"][first],b["c_entity_tok"][first]+1
        entity=tok[st,idx]*(idx>0)[:,None]
        q=self.q(torch.cat((entity,self.obj_emb(b["c_obj"][first]),self.kind_emb(b["c_kind"][first])),-1))
        keys,vals=self.kv(tok[:,1:]).reshape(len(tok),-1,2,4,16).unbind(2)
        ctx=F.scaled_dot_product_attention(q.reshape(-1,4,1,16),keys[st].transpose(1,2),vals[st].transpose(1,2),
            attn_mask=b["s_mask"][st,None,None,:])
        add=self.entity_proj(entity)+self.cross_out(ctx.reshape(-1,64))
        return tok.new_zeros((len(b["g_n"]),tok.size(2))).index_copy(0,b["c_grp"][first],add)

    def _sums(self,b,tok):
        """V2.3.1's pooling for any width: the class token, the mean selected card and the mean held card."""
        st,ids,d=b["c_state"],b["hand_idx"],tok.size(2)
        hand=tok[torch.arange(len(tok),device=tok.device)[:,None],ids]*(ids>0)[:,:,None]
        wc,ws,wh=self.base.weight.chunk(3,dim=1)
        sel=self.sel_lut[b["c_sel"]].long()
        idx=torch.where(sel>0,sel+16*st[:,None],0)
        k=(sel>0).sum(1,keepdim=True)
        bag=lambda t:F.embedding_bag(idx,torch.cat((t.new_zeros(1,d),t.reshape(-1,d))),mode="sum",padding_idx=0)
        hh=F.linear(hand,wh)
        held_n=b["hand_n"][st,None]-k
        return (F.linear(tok[:,0],wc)[st]+bag(F.linear(hand,ws))/k.clamp(min=1)
                +(hh.sum(1)[st]-bag(hh))*((k>0)&(held_n>0))/held_n.clamp(min=1))

    def _pool(self,b,tok,reference):
        # The one place every candidate of every phase passes through, in candidate order.
        extra=b["c_extra"]
        if extra.shape!=(len(b["c_state"]),EXTRA_DIM):
            raise ValueError(f"c_extra {tuple(extra.shape)} does not match {len(b['c_state'])} candidates")
        wide=self.arch[0]!=128 and not reference  # The reference path has no width of its own.
        return (self._sums(b,tok) if wide else super()._pool(b,tok,reference))+self.side(extra)

    def forward_actions_ragged(self,b,*,reference=False):
        """The V2.3.1 forward, bit for bit. Tables are read with index_select: the backward of table[idx]
        sums the rows of one entry serially, which took 70% of the update with 700k rows and 15 kinds."""
        tok=self.encode(b)
        x=self._pool(b,tok,reference)
        num=torch.empty_like(x)
        for i,proj in enumerate(self.num_proj):
            ix=b[f"proj{i}"]
            num.index_copy_(0,ix,proj(b["c_num"].index_select(0,ix)))
        # Row zero means "nothing" and must stay constant.
        obj=F.pad(self.obj_proj(self.obj_emb.weight)[1:],(0,0,1,0))
        kind=F.pad(self.kind_proj(self.kind_emb.weight)[1:],(0,0,1,0))
        x=(x+num+obj.index_select(0,b["c_obj"])+obj.index_select(0,b["c_aux"])
           +kind.index_select(0,b["c_kind"]))
        if len(b["m_first"]):
            x=x+self._items(b,tok).index_select(0,b["c_grp"])
        emb=self.tail(x)
        return self.action_out(emb).squeeze(-1).float(),tok[:,0],emb

    forward=forward_actions_ragged

    def param_groups(self,lr_trunk,lr_head,scale=3.):
        """Schedulers must set lr = base_lr * mult, or the side layers lose their higher rate."""
        trunk,heads=self.trunk_and_head_params()
        side=set(map(id,self.side.parameters()))
        groups=[(trunk,lr_trunk),([p for p in heads if id(p) not in side],lr_head),
                (list(self.side.parameters()),lr_head*scale)]
        assert sum(len(p) for p,_ in groups)==len(list(self.parameters()))
        return [dict(params=p,lr=lr,base_lr=lr) for p,lr in groups]


def load_v24(path,device):
    """A V2.4 checkpoint (feature code must match), or a V2.3.1 one grafted with an untrained side input."""
    blob=torch.load(path,map_location="cpu",weights_only=False)
    actor=BalatroV24Actor(*blob.get("arch",(128,3)))
    files=blob.get("files")
    if files is None:
        lost=actor.load_state_dict(blob["actor_state"],strict=False)
        if lost.unexpected_keys or {k.split(".")[0] for k in lost.missing_keys}!={"side"}:
            raise RuntimeError(f"not a V2.3.1 actor: {lost}")
    else:
        now=fingerprint()
        changed=sorted(k for k in now.keys()|files.keys() if now.get(k)!=files.get(k))
        if changed:
            raise RuntimeError(f"feature code differs from this checkpoint: {changed}")
        actor.load_state_dict(blob["actor_state"])
    return actor.to(device).eval()


def save_v24(path,actor,**more):
    torch.save(dict(more,version="v24",arch=actor.arch,actor_state=actor.state_dict(),files=fingerprint()),path)


def critic_blob(critic):
    return dict(critic_state=critic.state_dict(),config=critic.config)


def load_critic(blob):
    """The survival critic of critic2x2.py, in the size and with the inputs it was trained with."""
    critic=CriticV24(*blob["config"])
    critic.load_state_dict(blob["critic_state"])
    critic.config=tuple(blob["config"])
    return critic
