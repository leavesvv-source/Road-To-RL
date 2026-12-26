"""Stage 7 Actor-Critic:
- Shop network: exact Stage6ActorCritic (warm-started identically from S6-C@2M)
- Combat residual head (S7-C/D only): frozen TacticsNet ctx (128) + detached build vec (20)
  + combat state (40) + Amber Acorn public joker set emb (16) + candidate feat (24)
  -> 128 -> 64 -> 1 (zero-initialized output layer!)
- Independent gates for new combat action families (UseConsumable, ReorderJokers),
  so residual=0 strictly reproduces FastTactics on the shared Play/Discard subspace.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import bc_pilot
from stage6.model import Stage6ActorCritic, collate_s6
from stage7.combat import COMBAT_CAND_DIM, COMBAT_STATE_DIM, MAX_PRE_BOSS_JOKERS

BUILD_VEC_DIM = 20
TACTICS_CTX_DIM = 128
JOKER_SET_EMB_DIM = 16


class Stage7Agent(nn.Module):
    def __init__(self, combat_enhance: bool = False) -> None:
        super().__init__()
        self.combat_enhance = bool(combat_enhance)
        self.shop = Stage6ActorCritic()

        if self.combat_enhance:
            self.acorn_joker_emb = nn.Embedding(bc_pilot.KEY_BUCKETS + 1, JOKER_SET_EMB_DIM, padding_idx=0)
            ctx_in = TACTICS_CTX_DIM + BUILD_VEC_DIM + COMBAT_STATE_DIM + JOKER_SET_EMB_DIM  # 204
            self.combat_res = nn.Sequential(
                nn.Linear(ctx_in + COMBAT_CAND_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
            # Zero-init output layer so step-0 residual == 0
            nn.init.zeros_(self.combat_res[-1].weight)
            nn.init.zeros_(self.combat_res[-1].bias)

            self.combat_val = nn.Sequential(
                nn.Linear(ctx_in, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
            nn.init.orthogonal_(self.combat_val[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.combat_val[0].bias)
            nn.init.orthogonal_(self.combat_val[2].weight, gain=0.01)
            nn.init.zeros_(self.combat_val[2].bias)

            # Independent low-prob initial gates for new combat action families relative to max shared logit
            self.cons_gate = nn.Parameter(torch.tensor(-2.2))
            self.reord_gate = nn.Parameter(torch.tensor(-2.2))

    def shop_parameters(self):
        return self.shop.parameters()

    def combat_parameters(self):
        if not self.combat_enhance:
            return []
        return (
            list(self.acorn_joker_emb.parameters())
            + list(self.combat_res.parameters())
            + list(self.combat_val.parameters())
            + [self.cons_gate, self.reord_gate]
        )

    def load_s6_warm_start(self, s6_ckpt_path: Path, device: torch.device = torch.device("cpu")) -> None:
        """Warm-start shop actor+critic identically from Stage 6 S6-C@2M checkpoint."""
        ckpt = torch.load(s6_ckpt_path, map_location=device, weights_only=False)
        ms = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self.shop.load_state_dict(ms, strict=True)

    def forward_shop(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.shop(batch)

    def forward_combat(
        self,
        batch: dict[str, torch.Tensor],
        *,
        disable_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute unified combat candidate logits [B, K] and values [B].

        Shared actions (kind 0=Play, 1=Discard): L_base = base_logits
        New actions (kind 2=UseConsumable, 3=ReorderJokers):
          L_base = max(L_shared) + gate + base_logits (where base_logits is priority/gain bonus)
        Final: L_final = L_base + L_residual (or L_base if disable_residual=True).
        """
        mask = batch["mask"]                      # [B, K] bool
        base_l = batch["base_logits"]             # [B, K]
        ckind = batch["cand_kinds"]               # [B, K] int64
        cfeat = batch["cand_feats"]               # [B, K, 24]
        svec = batch["state_vec"]                 # [B, 40]
        bvec = batch["build_vec"].detach()        # [B, 20] detached per spec
        tctx = batch["tactics_ctx"].detach()      # [B, 128] frozen TacticsNet ctx
        pb_ids = batch["pre_boss_joker_ids"]      # [B, 8] int64

        pb_mask = (pb_ids != 0).unsqueeze(-1).to(svec.dtype)
        pb_pool = (self.acorn_joker_emb(pb_ids) * pb_mask).sum(dim=1) / pb_mask.sum(dim=1).clamp(min=1.0)

        ctx = torch.cat([tctx, bvec, svec, pb_pool], dim=-1)  # [B, 204]
        values = self.combat_val(ctx).squeeze(-1)

        is_shared = mask & (ckind <= 1)
        anchor = base_l.masked_fill(~is_shared, -1e9).max(dim=-1, keepdim=True).values
        # Guard against edge case where anchor is -1e9
        anchor = torch.where(is_shared.any(dim=-1, keepdim=True), anchor, torch.zeros_like(anchor))

        is_cons = ckind == 2
        is_reord = ckind == 3
        logits = base_l
        if is_cons.any():
            logits = torch.where(is_cons, anchor + self.cons_gate + base_l, logits)
        if is_reord.any():
            logits = torch.where(is_reord, anchor + self.reord_gate + base_l, logits)

        if not disable_residual:
            kmax = cfeat.size(1)
            x = torch.cat([ctx.unsqueeze(1).expand(-1, kmax, -1), cfeat], dim=-1)
            res = self.combat_res(x).squeeze(-1)
            logits = logits + res

        logits = logits.masked_fill(~mask, -1e9)
        return logits, values


def collate_combat_s7(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    bsz = len(feats)
    max_k = max(len(f["base_logits"]) for f in feats)

    base_logits = np.zeros((bsz, max_k), dtype=np.float32)
    cand_feats = np.zeros((bsz, max_k, COMBAT_CAND_DIM), dtype=np.float32)
    cand_kinds = np.zeros((bsz, max_k), dtype=np.int64)
    mask = np.zeros((bsz, max_k), dtype=np.bool_)

    for i, f in enumerate(feats):
        k = len(f["base_logits"])
        base_logits[i, :k] = f["base_logits"]
        cand_feats[i, :k] = f["cand_feats"]
        cand_kinds[i, :k] = f["cand_kinds"]
        mask[i, :k] = True

    return {
        "base_logits": torch.as_tensor(base_logits, device=device),
        "cand_feats": torch.as_tensor(cand_feats, device=device),
        "cand_kinds": torch.as_tensor(cand_kinds, device=device),
        "mask": torch.as_tensor(mask, device=device),
        "state_vec": torch.as_tensor(np.stack([f["state_vec"] for f in feats]), device=device),
        "build_vec": torch.as_tensor(np.stack([f["build_vec"] for f in feats]), device=device),
        "tactics_ctx": torch.as_tensor(np.stack([f["tactics_ctx"] for f in feats]), device=device),
        "pre_boss_joker_ids": torch.as_tensor(np.stack([f["pre_boss_joker_ids"] for f in feats]), device=device),
    }
