"""Stage 8 V2.3 Completely Independent Dual-Network Actor and Survival Critic.

- BalatroV23Actor:
    * 3-layer Pre-Norm Transformer over [CLS, state_tokens] ONLY (fast O(Ts^2), NOT O((Ts+436)^2)!)
    * Vectorized all-subset action scorer pooling selected/held playing-card embeddings + candidate features
    * Conditional joker arrangement head pi(p | s, a)
- BalatroV23Critic:
    * 100% SEPARATE parameters, embeddings, and optimizer (ZERO gradient flow into Actor!)
    * 2-layer Pre-Norm Transformer over [CLS, state_tokens] (includes max_ante_cleared for Markov property)
    * Outputs 8-dim Ante survival logits S_1..S_8; scalar V(s) = sum_{k>=max_ante_cleared} w_k * S_k(s)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from stage8.mechanics import CAND_NUM_DIM, STATE_NUM_DIM
from stage8.vocab import NUM_ACTION_KINDS, NUM_TOKEN_TYPES, VOCAB_SIZE
from stage8_v23 import ANTE_CLEAR_REWARDS, NUM_ANTE_MILESTONES
from stage8_v23.arrange import MAX_PLANS, P_FEAT_DIM

MAX_HAND_SLOTS = 16


def _init_linear(lin: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(lin.weight, gain=gain)
    nn.init.zeros_(lin.bias)


class BalatroV23Actor(nn.Module):
    """Unified Entity-State Actor with Vectorized Direct All-Subset Scorer & Conditional Plan Head."""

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

        # Candidate projection -> action embedding (reused both for action logits and conditioning plan head!)
        cand_in_dim = d_model * 3 + 48 + 16 + CAND_NUM_DIM
        self.cand_proj = nn.Sequential(
            nn.Linear(cand_in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.action_out = nn.Linear(d_model, 1)
        _init_linear(self.action_out, gain=0.01)

        # Conditional joker arrangement head pi(p | s, a)
        self.plan_head = nn.Sequential(
            nn.Linear(d_model * 2 + P_FEAT_DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        _init_linear(self.plan_head[0], gain=math.sqrt(2.0))
        _init_linear(self.plan_head[3], gain=0.01)

    def encode_state(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Transformer ONCE on [CLS, state_tokens] -> (cls_out [B, D], hand_embs [B, H, D])."""
        s_type = batch["s_type"]
        s_obj = batch["s_obj"]
        s_slot = batch["s_slot"]
        s_num = batch["s_num"]
        s_mask = batch["s_mask"]
        bsz = s_type.shape[0]

        sx = torch.cat([self.obj_emb(s_obj), self.type_emb(s_type), self.slot_emb(s_slot), s_num], dim=-1)
        sh = self.state_in(sx)
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, sh], dim=1)

        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=s_mask.device)
        pad_mask = ~torch.cat([cls_mask, s_mask], dim=1)
        out = self.final_norm(self.encoder(seq, src_key_padding_mask=pad_mask))
        cls_out = out[:, 0, :]     # [B, D]
        tok_out = out[:, 1:, :]    # [B, Ts, D]

        # Gather hand card token embeddings -> [B, MAX_HAND_SLOTS, D]
        hand_idx = batch["hand_tok_idx"]   # [B, MAX_HAND_SLOTS] (0 where invalid)
        hand_valid = batch["hand_valid"]   # [B, MAX_HAND_SLOTS] float32 (1.0 or 0.0)
        gather_idx = hand_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        hand_embs = tok_out.gather(1, gather_idx) * hand_valid.unsqueeze(-1)
        return cls_out, hand_embs

    def forward_actions(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score all candidates in parallel -> (a_logits [B, Lc], cls_out [B, D], cand_emb [B, Lc, D])."""
        cls_out, hand_embs = self.encode_state(batch)
        c_kind = batch["c_kind"]           # [B, Lc]
        c_obj = batch["c_obj"]             # [B, Lc]
        c_num = batch["c_num"]             # [B, Lc, CAND_NUM_DIM]
        c_card_mask = batch["c_card_mask"] # [B, Lc, MAX_HAND_SLOTS] float32
        c_mask = batch["c_mask"]           # [B, Lc] bool
        hand_valid = batch["hand_valid"]   # [B, MAX_HAND_SLOTS] float32

        bsz, lc = c_kind.shape

        # Vectorized pooling of selected and held playing cards from Transformer hand embeddings
        sel_cnt = c_card_mask.sum(dim=-1, keepdim=True)                # [B, Lc, 1]
        has_sel = (sel_cnt > 0.5).to(c_card_mask.dtype)
        sel_pool = torch.bmm(c_card_mask, hand_embs) / sel_cnt.clamp(min=1.0)

        held_mask = (hand_valid.unsqueeze(1) - c_card_mask).clamp(min=0.0) * has_sel
        held_cnt = held_mask.sum(dim=-1, keepdim=True)
        held_pool = torch.bmm(held_mask, hand_embs) / held_cnt.clamp(min=1.0)

        cls_exp = cls_out.unsqueeze(1).expand(-1, lc, -1)
        x = torch.cat([
            cls_exp,
            sel_pool,
            held_pool,
            self.obj_emb(c_obj),
            self.kind_emb(c_kind),
            c_num,
        ], dim=-1)
        cand_emb = self.cand_proj(x)
        a_logits = self.action_out(cand_emb).squeeze(-1)
        a_logits = a_logits.masked_fill(~c_mask, -1e9)
        return a_logits, cls_out, cand_emb

    def score_plans(
        self,
        cls_out: torch.Tensor,
        chosen_cand_emb: torch.Tensor,
        p_num: torch.Tensor,
        p_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Conditional arrangement logits pi(p | s, a) -> [B, Lp]."""
        lp = p_num.shape[1]
        ctx = torch.cat([cls_out, chosen_cand_emb], dim=-1).unsqueeze(1).expand(-1, lp, -1)
        x = torch.cat([ctx, p_num], dim=-1)
        p_logits = self.plan_head(x).squeeze(-1)
        return p_logits.masked_fill(~p_mask, -1e9)

    def trunk_and_head_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Separate trunk (low LR) and action/plan heads (higher LR) parameter groups."""
        trunk_mods = (self.obj_emb, self.type_emb, self.slot_emb, self.kind_emb, self.state_in, self.encoder, self.final_norm)
        trunk_ids = {id(self.cls_token)}
        trunk = [self.cls_token]
        for m in trunk_mods:
            for p in m.parameters():
                if id(p) not in trunk_ids:
                    trunk_ids.add(id(p))
                    trunk.append(p)
        heads = [p for p in self.parameters() if id(p) not in trunk_ids]
        return trunk, heads


class BalatroV23Critic(nn.Module):
    """Completely Independent 8-Dim Ante Survival Critic (ZERO shared weights with Actor)."""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 512,
        ante_weights: tuple[float, ...] = ANTE_CLEAR_REWARDS,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.register_buffer("ante_weights", torch.tensor(ante_weights, dtype=torch.float32))
        self.register_buffer("ante_idx", torch.arange(NUM_ANTE_MILESTONES, dtype=torch.long))

        self.obj_emb = nn.Embedding(VOCAB_SIZE, 48, padding_idx=0)
        self.type_emb = nn.Embedding(NUM_TOKEN_TYPES, 16)
        self.slot_emb = nn.Embedding(16, 16, padding_idx=0)

        self.state_in = nn.Sequential(
            nn.Linear(48 + 16 + 16 + STATE_NUM_DIM, d_model),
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

        self.surv_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, NUM_ANTE_MILESTONES),
        )
        _init_linear(self.surv_head[5], gain=0.01)

    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (v_scalar [B], surv_probs [B, 8], surv_logits [B, 8])."""
        s_type = batch["s_type"]
        s_obj = batch["s_obj"]
        s_slot = batch["s_slot"]
        s_num = batch["s_num"]
        s_mask = batch["s_mask"]
        max_cleared = batch["max_ante_cleared"]  # int64 [B] in 0..8
        bsz = s_type.shape[0]

        sx = torch.cat([self.obj_emb(s_obj), self.type_emb(s_type), self.slot_emb(s_slot), s_num], dim=-1)
        sh = self.state_in(sx)
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, sh], dim=1)

        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=s_mask.device)
        pad_mask = ~torch.cat([cls_mask, s_mask], dim=1)
        cls_out = self.final_norm(self.encoder(seq, src_key_padding_mask=pad_mask))[:, 0, :]

        s_logits = self.surv_head(cls_out)         # [B, 8]
        s_probs = torch.sigmoid(s_logits)          # [B, 8]
        unfinished = (self.ante_idx.unsqueeze(0) >= max_cleared.unsqueeze(1)).to(s_probs.dtype)
        v_scalar = (s_probs * unfinished * self.ante_weights.unsqueeze(0)).sum(dim=-1)
        return v_scalar, s_probs, s_logits


def collate_state_v23(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    """Collate state-only batch (for Critic bootstrap or Actor state encoding)."""
    bsz = len(feats)
    max_ts = max(len(f["s_type"]) for f in feats)
    s_type = np.zeros((bsz, max_ts), dtype=np.int64)
    s_obj = np.zeros((bsz, max_ts), dtype=np.int64)
    s_slot = np.zeros((bsz, max_ts), dtype=np.int64)
    s_num = np.zeros((bsz, max_ts, STATE_NUM_DIM), dtype=np.float32)
    s_mask = np.zeros((bsz, max_ts), dtype=np.bool_)
    hand_tok_idx = np.zeros((bsz, MAX_HAND_SLOTS), dtype=np.int64)
    hand_valid = np.zeros((bsz, MAX_HAND_SLOTS), dtype=np.float32)
    max_cleared = np.zeros(bsz, dtype=np.int64)

    for i, f in enumerate(feats):
        ts = len(f["s_type"])
        s_type[i, :ts] = f["s_type"]
        s_obj[i, :ts] = f["s_obj"]
        s_slot[i, :ts] = f["s_slot"]
        s_num[i, :ts] = f["s_num"]
        s_mask[i, :ts] = True
        ht = f["hand_tok_idx"]
        nh = min(MAX_HAND_SLOTS, len(ht))
        if nh > 0:
            hand_tok_idx[i, :nh] = ht[:nh]
            hand_valid[i, :nh] = 1.0
        max_cleared[i] = int(f["max_ante_cleared"])

    return {
        "s_type": torch.as_tensor(s_type, device=device),
        "s_obj": torch.as_tensor(s_obj, device=device),
        "s_slot": torch.as_tensor(s_slot, device=device),
        "s_num": torch.as_tensor(s_num, device=device),
        "s_mask": torch.as_tensor(s_mask, device=device),
        "hand_tok_idx": torch.as_tensor(hand_tok_idx, device=device),
        "hand_valid": torch.as_tensor(hand_valid, device=device),
        "max_ante_cleared": torch.as_tensor(max_cleared, device=device),
    }


def collate_v23(
    feats: list[dict[str, Any]],
    device: torch.device,
    *,
    p_nums_list: list[np.ndarray] | None = None,
) -> dict[str, torch.Tensor]:
    """Collate full decision batch (state + candidates + optional stored p_plans for chosen action)."""
    out = collate_state_v23(feats, device)
    bsz = len(feats)
    max_lc = max(len(f["c_kind"]) for f in feats)

    c_kind = np.zeros((bsz, max_lc), dtype=np.int64)
    c_obj = np.zeros((bsz, max_lc), dtype=np.int64)
    c_num = np.zeros((bsz, max_lc, CAND_NUM_DIM), dtype=np.float32)
    c_card_mask = np.zeros((bsz, max_lc, MAX_HAND_SLOTS), dtype=np.float32)
    c_mask = np.zeros((bsz, max_lc), dtype=np.bool_)

    for i, f in enumerate(feats):
        lc = len(f["c_kind"])
        c_kind[i, :lc] = f["c_kind"]
        c_obj[i, :lc] = f["c_obj"]
        c_num[i, :lc] = f["c_num"]
        cm = f["c_card_mask"]
        nh = min(MAX_HAND_SLOTS, cm.shape[1]) if cm.ndim == 2 else 0
        if nh > 0:
            c_card_mask[i, :lc, :nh] = cm[:, :nh]
        c_mask[i, :lc] = True

    out["c_kind"] = torch.as_tensor(c_kind, device=device)
    out["c_obj"] = torch.as_tensor(c_obj, device=device)
    out["c_num"] = torch.as_tensor(c_num, device=device)
    out["c_card_mask"] = torch.as_tensor(c_card_mask, device=device)
    out["c_mask"] = torch.as_tensor(c_mask, device=device)

    if p_nums_list is not None:
        max_lp = max(1, max(len(pn) for pn in p_nums_list))
        p_num = np.zeros((bsz, max_lp, P_FEAT_DIM), dtype=np.float32)
        p_mask = np.zeros((bsz, max_lp), dtype=np.bool_)
        for i, pn in enumerate(p_nums_list):
            lp = min(max_lp, len(pn))
            p_num[i, :lp] = pn[:lp]
            p_mask[i, :lp] = True
        out["p_num"] = torch.as_tensor(p_num, device=device)
        out["p_mask"] = torch.as_tensor(p_mask, device=device)
    return out
