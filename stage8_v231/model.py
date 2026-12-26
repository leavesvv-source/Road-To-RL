"""Independent public-state encoders. Only states, never actions, use padding."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stage8.vocab import NUM_ACTION_KINDS, VOCAB_SIZE
from . import ANTE_REWARDS
from .features import CAND_NUM_DIM, STATE_NUM_DIM, P_DIM, TYPES


def seg_lse(z,seg,n):
    maximum=z.new_full((n,),-torch.inf).scatter_reduce_(0,seg,z.detach(),"amax")
    return z.new_zeros(n).index_add(0,seg,(z-maximum[seg]).exp()).log()+maximum


def _distribution(z,c_grp,g_state,g_n,T,B):
    temp=torch.as_tensor(T,device=z.device,dtype=z.dtype).expand(B)[g_state]
    ell=(seg_lse(z,c_grp,len(g_n))-g_n.to(z.dtype).log())/temp
    scaled=z/temp[c_grp]
    return (ell-seg_lse(ell,g_state,B)[g_state],
            scaled-seg_lse(scaled,c_grp,len(g_n))[c_grp])


def two_level_logp(z,c_grp,g_state,g_n,T,B):
    between,within=_distribution(z,c_grp,g_state,g_n,T,B)
    return between[c_grp]+within


def two_level_entropy(z,c_grp,g_state,g_n,T,B):
    """Only the first return value enters the entropy bonus."""
    between,within=_distribution(z,c_grp,g_state,g_n,T,B)
    outer=z.new_zeros(B).index_add(0,g_state,-between.exp()*between)
    inner=z.new_zeros(len(g_n)).index_add(0,c_grp,-within.exp()*within)
    return outer,z.new_zeros(B).index_add(0,g_state,between.exp()*inner)


def _argmax(z,seg,n):
    high=z.new_full((n,),-torch.inf).scatter_reduce_(0,seg,z,"amax")
    pos=torch.arange(len(z),device=z.device)
    return pos.new_full((n,),len(z)).scatter_reduce_(0,seg,torch.where(z==high[seg],pos,len(z)),"amin")


def two_level_greedy(z,c_grp,g_state,g_n,B):
    ell=seg_lse(z,c_grp,len(g_n))-g_n.to(z.dtype).log()
    return _argmax(z,c_grp,len(g_n))[_argmax(ell,g_state,B)]


def sample_ragged(logp,ptr,u):
    p=logp.double().exp()
    cs=p.cumsum(0)
    lo,hi=ptr[:-1],ptr[1:]-1
    base=cs[lo]-p[lo]
    return torch.searchsorted(cs,base+u.double()*(cs[hi]-base),right=True).clamp(lo,hi)


def collate_state_v231(feats,device="cpu"):
    b=len(feats)
    ns=np.array([len(f["s_type"]) for f in feats])
    t=int(ns.max())
    arrays={"s_num":np.zeros((b,t,STATE_NUM_DIM),np.float32),
            "s_mask":np.arange(t)[None,:]<ns[:,None],
            "max_ante_cleared":np.array([f["max_ante_cleared"] for f in feats],np.int64),
            "hand_n":np.array([len(f["hand_tok_idx"]) for f in feats],np.int64),
            "hand_idx":np.zeros((b,16),np.int64)}
    for k in ("s_type","s_slot","s_obj"):
        arrays[k]=np.zeros((b,t),np.int64)
    for i,(f,n) in enumerate(zip(feats,ns)):
        for k in ("s_type","s_slot","s_obj","s_num"):
            arrays[k][i,:n]=f[k]
        ids=f["hand_tok_idx"]
        arrays["hand_idx"][i,:len(ids)]=ids+1
    return {k:torch.from_numpy(x).to(device) for k,x in arrays.items()}


def collate_ragged_v231(feats,device="cpu"):
    b=collate_state_v231(feats,device)
    nc=np.array([len(f["c_kind"]) for f in feats])
    ng=np.array([len(f["g_n"]) for f in feats])
    arrays={"ptr":np.r_[0,nc.cumsum()],"g_ptr":np.r_[0,ng.cumsum()],
            "c_state":np.repeat(np.arange(len(feats)),nc),
            "g_state":np.repeat(np.arange(len(feats)),ng)}
    for k in ("c_num","c_kind","c_obj","c_aux","c_entity_tok","c_sel","c_grp","g_n","c_proj"):
        arrays[k]=np.concatenate([f[k] for f in feats]).astype(np.float32 if k=="c_num" else np.int64,copy=False)
    arrays["c_grp"]+=np.repeat(arrays["g_ptr"][:-1],nc)
    first=np.r_[0,arrays["g_n"].cumsum()[:-1]]
    arrays["m_first"]=first[arrays["c_proj"][first]>=2]
    for k in range(5):
        arrays[f"proj{k}"]=np.flatnonzero(arrays["c_proj"]==k)
    b.update({k:torch.from_numpy(x).to(device) for k,x in arrays.items()})
    return b


class Encoder(nn.Module):
    def __init__(self,layers,d=128):
        super().__init__()
        self.obj_emb=nn.Embedding(VOCAB_SIZE,48,padding_idx=0)
        self.type_emb=nn.Embedding(len(TYPES),16)
        self.slot_emb=nn.Embedding(32,16,padding_idx=0)
        self.state_in=nn.Sequential(nn.Linear(80+STATE_NUM_DIM,d),nn.LayerNorm(d),nn.GELU())
        self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        block=nn.TransformerEncoderLayer(d,4,512,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(block,layers,norm=nn.LayerNorm(d),enable_nested_tensor=False)

    def encode(self,b):
        x=self.state_in(torch.cat((self.obj_emb(b["s_obj"]),self.type_emb(b["s_type"]),
                                    self.slot_emb(b["s_slot"]),b["s_num"]),-1))
        x=torch.cat((self.cls.expand(len(x),-1,-1),x),1)
        return self.encoder(x,src_key_padding_mask=F.pad(~b["s_mask"],(1,0)))


class BalatroV231Critic(Encoder):
    def __init__(self):
        super().__init__(2)
        self.head=nn.Sequential(nn.Linear(128,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,8))
        self.register_buffer("weights",torch.tensor(ANTE_REWARDS))
        self.register_buffer("idx",torch.arange(8))

    def forward(self,b):
        logits=self.head(self.encode(b)[:,0])
        probs=logits.sigmoid()
        remaining=self.idx[None,:]>=b["max_ante_cleared"][:,None]
        return (probs*remaining*self.weights).sum(-1),probs,logits


def _lut():
    masks=np.arange(65536,dtype=np.int32)
    flags=(masks[:,None]>>np.arange(16))&1
    slots=np.where(flags,np.arange(1,17),17)
    rows=np.sort(slots,axis=1)[:,:5]
    return torch.from_numpy(np.where(rows==17,0,rows).astype(np.int32))


class BalatroV231Actor(Encoder):
    def __init__(self):
        super().__init__(3)
        self.register_buffer("sel_lut",_lut(),persistent=False)
        self.kind_emb=nn.Embedding(NUM_ACTION_KINDS,16,padding_idx=0)
        self.num_proj=nn.ModuleList(nn.Linear(CAND_NUM_DIM,128) for _ in range(5))
        self.base=nn.Linear(128*3,128,bias=False)
        self.obj_proj=nn.Linear(48,128,bias=False)
        self.kind_proj=nn.Linear(16,128,bias=False)
        self.entity_proj=nn.Linear(128,128,bias=False)
        self.q=nn.Linear(128+48+16,64)
        self.kv=nn.Linear(128,128)
        self.cross_out=nn.Linear(64,128)
        self.tail=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Linear(128,128),nn.LayerNorm(128),nn.GELU())
        self.action_out=nn.Linear(128,1)
        self.p_head=nn.Sequential(nn.Linear(256+P_DIM,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,1))

    def _items(self,b,tok):
        # One target-independent Q per public item, including full/blocked shelves as K,V.
        first=b["m_first"]
        st=b["c_state"][first]
        idx=b["c_entity_tok"][first]+1
        entity=tok[st,idx]*(idx>0)[:,None]
        q=self.q(torch.cat((entity,self.obj_emb(b["c_obj"][first]),self.kind_emb(b["c_kind"][first])),-1))
        q=q.reshape(-1,4,1,16)
        keys,vals=self.kv(tok[:,1:]).reshape(len(tok),-1,2,4,16).unbind(2)
        ctx=F.scaled_dot_product_attention(q,keys[st].transpose(1,2),vals[st].transpose(1,2),
            attn_mask=b["s_mask"][st,None,None,:])
        add=self.entity_proj(entity)+self.cross_out(ctx.reshape(-1,64))
        return tok.new_zeros((len(b["g_n"]),128)).index_copy(0,b["c_grp"][first],add)

    def _pool(self,b,tok,reference):
        st=b["c_state"]
        ids=b["hand_idx"]
        hand=tok[torch.arange(len(tok),device=tok.device)[:,None],ids]*(ids>0)[:,:,None]
        if reference:
            mask=((b["c_sel"][:,None]>>torch.arange(16,device=tok.device))&1).to(hand.dtype)
            rem=((ids[st]>0).to(hand.dtype)-mask)*(mask.sum(1,keepdim=True)>0)
            def mean(w):
                return torch.bmm(w[:,None],hand[st]).squeeze(1)/w.sum(1,keepdim=True).clamp(min=1)
            return self.base(torch.cat((tok[st,0],mean(mask),mean(rem)),-1))
        wc,ws,wh=self.base.weight.chunk(3,dim=1)
        sel=self.sel_lut[b["c_sel"]].long()
        idx=torch.where(sel>0,sel+16*st[:,None],0)
        k=(sel>0).sum(1,keepdim=True)
        def bag(t):
            t=t.reshape(-1,128)
            return F.embedding_bag(idx,torch.cat((t.new_zeros(1,128),t)),mode="sum",padding_idx=0)
        hh=F.linear(hand,wh)
        held_n=b["hand_n"][st,None]-k
        return (F.linear(tok[:,0],wc)[st]+bag(F.linear(hand,ws))/k.clamp(min=1)
                +(hh.sum(1)[st]-bag(hh))*((k>0)&(held_n>0))/held_n.clamp(min=1))

    def forward_actions_ragged(self,b,*,reference=False):
        tok=self.encode(b)
        x=self._pool(b,tok,reference)
        obj=self.obj_proj(self.obj_emb.weight)
        kind=self.kind_proj(self.kind_emb.weight)
        # Direct weight reads bypass Embedding.padding_idx. Keep row zero constant.
        obj=torch.cat((torch.zeros_like(obj[:1]),obj[1:]))
        kind=torch.cat((torch.zeros_like(kind[:1]),kind[1:]))
        num=torch.empty_like(x)
        for i,proj in enumerate(self.num_proj):
            ix=b[f"proj{i}"]
            num.index_copy_(0,ix,proj(b["c_num"][ix]))
        x=x+num+obj[b["c_obj"]]+obj[b["c_aux"]]+kind[b["c_kind"]]
        if len(b["m_first"]):
            x=x+self._items(b,tok)[b["c_grp"]]
        emb=self.tail(x)
        return self.action_out(emb).squeeze(-1).float(),tok[:,0],emb

    forward=forward_actions_ragged

    def score_plans(self,cls,chosen,p_num,p_mask):
        x=torch.cat((torch.cat((cls,chosen),-1)[:,None].expand(-1,p_num.size(1),-1),p_num),-1)
        return self.p_head(x).squeeze(-1).float().masked_fill(~p_mask,-torch.inf)

    def trunk_and_head_params(self):
        trunk,heads=[],[]
        for name,p in self.named_parameters():
            (trunk if name.split(".")[0] in ("cls","obj_emb","type_emb","slot_emb","state_in","encoder")
             else heads).append(p)
        return trunk,heads
