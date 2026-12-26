"""BalatroZero V2-S Unified Entity Transformer & Multi-Stage Value Network.

Architecture (Astra High V2-S spec):
- Collision-free Jackdaw 1.3.0 object vocabulary (~410 exact IDs, zero hash collisions)
- Ordered Joker slot embeddings + entity type embeddings + numeric attribute projections
- 3-layer Pre-Norm Transformer Encoder (d_model=128, nhead=4, FFN=512, GELU, ~1.05M params)
  over [CLS, state_tokens..., candidate_tokens...] so every shop/combat candidate attends
  to every owned joker, hand level, economy state, AND every other candidate!
- Unified policy head over all legal candidates (shop, pack, combat play/discard/consumable/reorder, blind_select, round_eval, selection continuations)
- Multi-stage value head:
    * scalar PPO value V(s)
    * 7 auxiliary survival milestone logits: [next_blind, cur_ante, A5+, A6+, A7+, A8+, Win]
    * 1 blind power-ratio regression head: log1p(achieved_chips / target)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from stage8.features import CAND_NUM_DIM, STATE_NUM_DIM
from stage8.vocab import NUM_ACTION_KINDS, NUM_TOKEN_TYPES, TOKEN_TYPE_TO_ID, VOCAB_SIZE

NUM_AUX_MILESTONES = 7  # next_blind, cur_ante, A5, A6, A7, A8, Win


class BalatroV2Net(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.obj_emb = nn.Embedding(VOCAB_SIZE, 48, padding_idx=0)
        self.type_emb = nn.Embedding(NUM_TOKEN_TYPES, 16)
        self.slot_emb = nn.Embedding(16, 16, padding_idx=0)
        self.kind_emb = nn.Embedding(NUM_ACTION_KINDS, 16, padding_idx=0)

        self.state_in = nn.Sequential(
            nn.Linear(48 + 16 + 16 + STATE_NUM_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cand_in = nn.Sequential(
            nn.Linear(48 + 16 + 16 + CAND_NUM_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        # Policy head: scores each candidate token after joint self-attention with state + sibling candidates
        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        nn.init.orthogonal_(self.policy_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.policy_head[0].bias)
        nn.init.orthogonal_(self.policy_head[2].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[2].bias)

        # Shared value trunk -> PPO scalar value + 7 milestone survival logits + 1 power ratio
        self.val_trunk = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.v_scalar = nn.Linear(128, 1)
        self.v_milestones = nn.Linear(128, NUM_AUX_MILESTONES)
        self.v_power = nn.Linear(128, 1)
        for lin in (self.v_scalar, self.v_milestones, self.v_power):
            nn.init.orthogonal_(lin.weight, gain=0.01)
            nn.init.zeros_(lin.bias)

    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass -> (logits [B, Lc], v_scalar [B], v_milestones [B, 7], v_power [B])."""
        s_type = batch["s_type"]        # [B, Ts]
        s_obj = batch["s_obj"]          # [B, Ts]
        s_slot = batch["s_slot"]        # [B, Ts]
        s_num = batch["s_num"]          # [B, Ts, STATE_NUM_DIM]
        s_mask = batch["s_mask"]        # [B, Ts] bool (True = valid)

        c_kind = batch["c_kind"]        # [B, Lc]
        c_obj = batch["c_obj"]          # [B, Lc]
        c_num = batch["c_num"]          # [B, Lc, CAND_NUM_DIM]
        c_mask = batch["c_mask"]        # [B, Lc] bool (True = valid)

        bsz, ts = s_type.shape
        lc = c_kind.shape[1]

        sx = torch.cat([self.obj_emb(s_obj), self.type_emb(s_type), self.slot_emb(s_slot), s_num], dim=-1)
        sh = self.state_in(sx)  # [B, Ts, D]

        cand_type = torch.full((bsz, lc), TOKEN_TYPE_TO_ID["CANDIDATE"], dtype=torch.long, device=c_kind.device)
        cx = torch.cat([self.obj_emb(c_obj), self.type_emb(cand_type), self.kind_emb(c_kind), c_num], dim=-1)
        ch = self.cand_in(cx)  # [B, Lc, D]

        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, sh, ch], dim=1)  # [B, 1 + Ts + Lc, D]

        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=s_mask.device)
        full_valid = torch.cat([cls_mask, s_mask, c_mask], dim=1)
        pad_mask = ~full_valid  # Transformer expects True = ignore

        out = self.final_norm(self.encoder(seq, src_key_padding_mask=pad_mask))
        cls_out = out[:, 0, :]                     # [B, D]
        cand_out = out[:, 1 + ts :, :]             # [B, Lc, D]

        cls_exp = cls_out.unsqueeze(1).expand(-1, lc, -1)
        logits = self.policy_head(torch.cat([cand_out, cls_exp], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~c_mask, -1e9)

        vh = self.val_trunk(cls_out)
        v_scalar = self.v_scalar(vh).squeeze(-1)
        v_milestones = self.v_milestones(vh)
        v_power = self.v_power(vh).squeeze(-1)
        return logits, v_scalar, v_milestones, v_power


def collate_v2(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    bsz = len(feats)
    max_ts = max(len(f["s_type"]) for f in feats)
    max_lc = max(len(f["c_kind"]) for f in feats)

    s_type = np.zeros((bsz, max_ts), dtype=np.int64)
    s_obj = np.zeros((bsz, max_ts), dtype=np.int64)
    s_slot = np.zeros((bsz, max_ts), dtype=np.int64)
    s_num = np.zeros((bsz, max_ts, STATE_NUM_DIM), dtype=np.float32)
    s_mask = np.zeros((bsz, max_ts), dtype=np.bool_)

    c_kind = np.zeros((bsz, max_lc), dtype=np.int64)
    c_obj = np.zeros((bsz, max_lc), dtype=np.int64)
    c_num = np.zeros((bsz, max_lc, CAND_NUM_DIM), dtype=np.float32)
    c_mask = np.zeros((bsz, max_lc), dtype=np.bool_)

    for i, f in enumerate(feats):
        ts = len(f["s_type"])
        lc = len(f["c_kind"])
        s_type[i, :ts] = f["s_type"]
        s_obj[i, :ts] = f["s_obj"]
        s_slot[i, :ts] = f["s_slot"]
        s_num[i, :ts] = f["s_num"]
        s_mask[i, :ts] = True

        c_kind[i, :lc] = f["c_kind"]
        c_obj[i, :lc] = f["c_obj"]
        c_num[i, :lc] = f["c_num"]
        c_mask[i, :lc] = True

    return {
        "s_type": torch.as_tensor(s_type, device=device),
        "s_obj": torch.as_tensor(s_obj, device=device),
        "s_slot": torch.as_tensor(s_slot, device=device),
        "s_num": torch.as_tensor(s_num, device=device),
        "s_mask": torch.as_tensor(s_mask, device=device),
        "c_kind": torch.as_tensor(c_kind, device=device),
        "c_obj": torch.as_tensor(c_obj, device=device),
        "c_num": torch.as_tensor(c_num, device=device),
        "c_mask": torch.as_tensor(c_mask, device=device),
    }
