"""Stage 6 pure-build actor-critic (no economy branch!) with lightweight residual head for
Top-K joker reordering and explicit tarot hand-target selection.

Warm-starts with zero degradation from Stage 4 build@1000000 (resume_1000000.pt).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import bc_pilot
from stage5.actions import EXTRA_ACTION_CAND_DIM, S4_CAND_DIM
from stage5.model import BuildScorerBase, S4_IN_DIM


class Stage6ActorCritic(nn.Module):
    """Pure Stage 4 build scorer + value_head + lightweight zero-init head for reorder/tarot actions.

    No economy branch, no heavy attention overhead -> ~800-900 steps/s throughput.
    """

    def __init__(self) -> None:
        super().__init__()
        self.scorer = BuildScorerBase()
        self.value_head = nn.Sequential(
            nn.Linear(S4_IN_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.value_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.value_head[0].bias)
        nn.init.orthogonal_(self.value_head[2].weight, gain=0.01)
        nn.init.zeros_(self.value_head[2].bias)

        # Lightweight zero-init head for the 12-dim ReorderJokers & Tarot-target features
        # Conditioned on scorer's 64-dim hidden layer + 12-dim extra action features -> 1
        self.extra_head = nn.Sequential(
            nn.Linear(64 + EXTRA_ACTION_CAND_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.extra_head[-1].weight)
        nn.init.zeros_(self.extra_head[-1].bias)
        # Learnable relative anchor for unseen ReorderJokers candidate
        self.reorder_prior = nn.Parameter(torch.tensor([-0.5, 2.0]))

    def load_warm_start(self, build_resume_path: Path, device: torch.device = torch.device("cpu")) -> None:
        ckpt = torch.load(build_resume_path, map_location=device, weights_only=False)
        ms = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        scorer_sd = {k[len("scorer."):]: v for k, v in ms.items() if k.startswith("scorer.")}
        vh_sd = {k[len("value_head."):]: v for k, v in ms.items() if k.startswith("value_head.")}
        if not scorer_sd:
            scorer_sd = ms
        self.scorer.load_state_dict(scorer_sd, strict=True)
        if vh_sd:
            self.value_head.load_state_dict(vh_sd, strict=True)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        s, c = self.scorer.encode_sc(
            batch["s_num"], batch["pack_id"], batch["owned"],
            batch["c_num"], batch["c_kind"], batch["c_key"],
        )
        mask = batch["mask"]
        x = torch.cat([s.unsqueeze(1).expand(-1, c.size(1), -1), c], dim=-1)
        # Run scorer MLP layers explicitly so we reuse the 64-dim hidden representation cleanly
        h = self.scorer.mlp[1](self.scorer.mlp[0](x))
        h = self.scorer.mlp[3](self.scorer.mlp[2](h))  # [B, L, 64]
        logits = self.scorer.mlp[4](h).squeeze(-1)     # [B, L]

        extra_cand = batch["extra_cand"]
        is_reord = extra_cand[:, :, 0] > 0.5
        if is_reord.any():
            non_reord_mask = mask & (~is_reord)
            anchor = logits.masked_fill(~non_reord_mask, -1e9).max(dim=-1, keepdim=True).values
            reord_base = anchor + self.reorder_prior[0] + self.reorder_prior[1] * extra_cand[:, :, 1]
            logits = torch.where(is_reord, reord_base, logits)

        # Only add extra_head residual where extra_cand is active (ReorderJokers or Tarot targets)
        has_extra = (extra_cand[:, :, 0] > 0.5) | (extra_cand[:, :, 3] > 0.5)
        if has_extra.any():
            res = self.extra_head(torch.cat([h, extra_cand], dim=-1)).squeeze(-1)
            logits = torch.where(has_extra, logits + res, logits)

        logits = logits.masked_fill(~mask, -1e9)

        m = mask.unsqueeze(-1).to(c.dtype)
        c_pooled = (c * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        values = self.value_head(torch.cat([s, c_pooled], dim=-1)).squeeze(-1)
        return logits, values


def collate_s6(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    bsz = len(feats)
    max_o = max(len(f["owned"]) for f in feats)
    max_l = max(len(f["c_kind"]) for f in feats)

    s_num = np.stack([f["s_num"] for f in feats])
    pack_id = np.array([f["pack_id"] for f in feats], dtype=np.int64)
    owned = np.zeros((bsz, max_o), dtype=np.int64)
    c_num = np.zeros((bsz, max_l, S4_CAND_DIM), dtype=np.float32)
    c_kind = np.zeros((bsz, max_l), dtype=np.int64)
    c_key = np.zeros((bsz, max_l), dtype=np.int64)
    extra_cand = np.zeros((bsz, max_l, EXTRA_ACTION_CAND_DIM), dtype=np.float32)
    mask = np.zeros((bsz, max_l), dtype=np.bool_)

    for i, f in enumerate(feats):
        n = len(f["c_kind"])
        owned[i, : len(f["owned"])] = f["owned"]
        c_num[i, :n] = f["c_num"]
        c_kind[i, :n] = f["c_kind"]
        c_key[i, :n] = f["c_key"]
        extra_cand[i, :n] = f["extra_cand"]
        mask[i, :n] = True

    return {
        "s_num": torch.as_tensor(s_num, device=device),
        "pack_id": torch.as_tensor(pack_id, device=device),
        "owned": torch.as_tensor(owned, device=device),
        "c_num": torch.as_tensor(c_num, device=device),
        "c_kind": torch.as_tensor(c_kind, device=device),
        "c_key": torch.as_tensor(c_key, device=device),
        "extra_cand": torch.as_tensor(extra_cand, device=device),
        "mask": torch.as_tensor(mask, device=device),
    }
