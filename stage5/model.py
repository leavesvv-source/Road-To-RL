"""Stage 5 neural architecture:
- SharedBuildEncoder (Econ MLP->64, Joker slot Attention->128, Deck/Hand MLP->128 => fused 256)
- Stage5Agent supporting S5-A, S5-B, S5-C, S5-D with zero-degradation warm start from build@1000000 + tactics.pt
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import bc_pilot
from stage2.tactics import TacticsNet
from stage5 import VALID_MODES
from stage5.actions import (
    COMPACT_ECON_DIM,
    DECK_HAND_DIM,
    EXTRA_ACTION_CAND_DIM,
    JOKER_SLOT_ATTR_DIM,
    JOKER_SLOT_COUNT,
    S4_CAND_DIM,
    S4_STATE_DIM,
)

S4_IN_DIM = S4_STATE_DIM + 8 + 32 + S4_CAND_DIM + 16 + 32  # 358
SHARED_DIM = 256


class BuildScorerBase(nn.Module):
    """Exact Stage 4 CandidateScorer layout (input width 358) for warm start from build@1000000."""

    def __init__(self) -> None:
        super().__init__()
        self.kind_emb = nn.Embedding(bc_pilot.KIND_BUCKETS, 16)
        self.pack_emb = nn.Embedding(bc_pilot.PACK_BUCKETS, 8)
        self.key_emb = nn.Embedding(bc_pilot.KEY_BUCKETS + 1, 32, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(S4_IN_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def encode_sc(
        self,
        s_num: torch.Tensor,
        p_id: torch.Tensor,
        o_ids: torch.Tensor,
        c_num: torch.Tensor,
        c_kind: torch.Tensor,
        c_key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o_cnt = (o_ids != 0).sum(dim=1, keepdim=True).clamp(min=1)
        s = torch.cat([s_num, self.pack_emb(p_id), self.key_emb(o_ids).sum(dim=1) / o_cnt], dim=-1)
        c = torch.cat([c_num, self.kind_emb(c_kind), self.key_emb(c_key)], dim=-1)
        return s, c

    def forward_from_sc(self, s: torch.Tensor, c: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s.unsqueeze(1).expand(-1, c.size(1), -1), c], dim=-1)
        return self.mlp(x).squeeze(-1).masked_fill(~mask, -1e9)


class SharedBuildEncoder(nn.Module):
    """Block-structured shared build encoder:
    - Econ encoder: LayerNorm + MLP -> 64
    - Joker encoder: per-slot key emb + pos emb + attrs + Attention -> 128
    - Deck & hand encoder: LayerNorm + MLP -> 128
    - Fused shared build representation -> 256
    """

    def __init__(self) -> None:
        super().__init__()
        self.econ_enc = nn.Sequential(
            nn.LayerNorm(COMPACT_ECON_DIM),
            nn.Linear(COMPACT_ECON_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.joker_key_emb = nn.Embedding(bc_pilot.KEY_BUCKETS + 1, 32, padding_idx=0)
        self.joker_pos_emb = nn.Embedding(JOKER_SLOT_COUNT, 8)
        self.joker_in = nn.Sequential(
            nn.Linear(32 + 8 + JOKER_SLOT_ATTR_DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.joker_norm1 = nn.LayerNorm(128)
        self.joker_attn = nn.MultiheadAttention(128, num_heads=4, batch_first=True)
        self.joker_norm2 = nn.LayerNorm(128)
        self.joker_ff = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )
        self.joker_pool_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.deck_enc = nn.Sequential(
            nn.LayerNorm(DECK_HAND_DIM),
            nn.Linear(DECK_HAND_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(64 + 128 + 128, SHARED_DIM),
            nn.LayerNorm(SHARED_DIM),
            nn.GELU(),
        )

    def forward(
        self,
        econ_vec: torch.Tensor,   # [B, 14]
        j_ids: torch.Tensor,      # [B, 5] int64
        j_attrs: torch.Tensor,    # [B, 5, 10]
        j_mask: torch.Tensor,     # [B, 5] bool
        deck_hand: torch.Tensor,  # [B, 89]
    ) -> torch.Tensor:
        e_h = self.econ_enc(econ_vec)
        d_h = self.deck_enc(deck_hand)

        bsz = j_ids.size(0)
        pos = torch.arange(JOKER_SLOT_COUNT, device=j_ids.device).unsqueeze(0).expand(bsz, -1)
        jx = torch.cat([self.joker_key_emb(j_ids), self.joker_pos_emb(pos), j_attrs], dim=-1)
        jh = self.joker_in(jx)

        # Avoid all-masked rows causing NaN in MultiheadAttention
        any_j = j_mask.any(dim=1)
        safe_mask = j_mask.clone()
        safe_mask[~any_j, 0] = True
        normed = self.joker_norm1(jh)
        attn_out, _ = self.joker_attn(normed, normed, normed, key_padding_mask=~safe_mask, need_weights=False)
        jh = jh + attn_out
        jh = jh + self.joker_ff(self.joker_norm2(jh))
        mf = j_mask.unsqueeze(-1).to(jh.dtype)
        jh = jh * mf
        j_mean = jh.sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        j_max = jh.masked_fill(~j_mask.unsqueeze(-1), -1e4).max(dim=1).values
        j_max = torch.where(any_j.unsqueeze(-1), j_max, torch.zeros_like(j_max))
        j_h = self.joker_pool_proj(torch.cat([j_mean, j_max], dim=-1))

        return self.fuse(torch.cat([e_h, j_h, d_h], dim=-1))


class Stage5Agent(nn.Module):
    """Unified Stage 5 actor-critic supporting all 4 ablation arms (S5-A/B/C/D)."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.mode = mode
        self.use_blocks = mode in ("s5b_blocks", "s5c_actions", "s5d_joint")
        self.use_joint = mode == "s5d_joint"

        # Base Stage 4 build scorer + value head (exact parameter names for warm start)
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

        if self.use_blocks:
            self.shared_enc = SharedBuildEncoder()
            # Zero-init residual shop head -> exact build@1000000 policy at step 0!
            cand_total = S4_CAND_DIM + 16 + 32 + EXTRA_ACTION_CAND_DIM  # 99 + 12 = 111
            self.shop_res = nn.Sequential(
                nn.Linear(SHARED_DIM + cand_total, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.shop_res[-1].weight)
            nn.init.zeros_(self.shop_res[-1].bias)
            # Learnable anchor for unseen ReorderJokers action (replaces untrained -6.0 base logit)
            self.reorder_prior = nn.Parameter(torch.tensor([-0.5, 2.0]))  # [offset_from_max, gain_scale]

            # Unified phase-aware value head (residual on shop, direct on combat)
            self.phase_emb = nn.Embedding(2, 16)  # 0=combat, 1=shop
            self.val_res = nn.Sequential(
                nn.Linear(SHARED_DIM + 16, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.val_res[-1].weight)
            nn.init.zeros_(self.val_res[-1].bias)

        if self.use_joint:
            self.tactics_net = TacticsNet(d_model=128, n_layers=2, n_heads=4, dropout=0.0)
            # Zero-init residual injection of 256-dim shared build representation into TacticsNet g_e
            self.tactics_build_proj = nn.Linear(SHARED_DIM, 128)
            nn.init.zeros_(self.tactics_build_proj.weight)
            nn.init.zeros_(self.tactics_build_proj.bias)
            self.combat_score_scale = nn.Parameter(torch.tensor(1.0))
            # Combat value head conditioned on shared_ctx + combat ctx + phase_emb
            self.combat_val = nn.Sequential(
                nn.Linear(SHARED_DIM + 128 + 16, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.orthogonal_(self.combat_val[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.combat_val[0].bias)
            nn.init.orthogonal_(self.combat_val[3].weight, gain=0.01)
            nn.init.zeros_(self.combat_val[3].bias)

    def load_warm_start(
        self,
        build_resume_path: Path,
        tactics_ckpt_path: Path | None = None,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """Warm-start scorer + value_head from Stage 4 build@1000000 and tactics from tactics.pt."""
        ckpt = torch.load(build_resume_path, map_location=device, weights_only=False)
        ms = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        scorer_sd = {k[len("scorer."):]: v for k, v in ms.items() if k.startswith("scorer.")}
        vh_sd = {k[len("value_head."):]: v for k, v in ms.items() if k.startswith("value_head.")}
        if not scorer_sd:
            # Allow policy-only checkpoint
            scorer_sd = ms
        self.scorer.load_state_dict(scorer_sd, strict=True)
        if vh_sd:
            self.value_head.load_state_dict(vh_sd, strict=True)

        if self.use_joint and tactics_ckpt_path is not None:
            t_payload = torch.load(tactics_ckpt_path, map_location=device, weights_only=False)
            self.tactics_net.load_state_dict(t_payload["model_state"], strict=True)

    def forward_shop(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        s, c = self.scorer.encode_sc(
            batch["s_num"], batch["pack_id"], batch["owned"],
            batch["c_num"], batch["c_kind"], batch["c_key"],
        )
        mask = batch["mask"]
        logits = self.scorer.forward_from_sc(s, c, mask)

        m = mask.unsqueeze(-1).to(c.dtype)
        c_pooled = (c * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        values = self.value_head(torch.cat([s, c_pooled], dim=-1)).squeeze(-1)

        if self.use_blocks:
            shared = self.shared_enc(
                batch["econ_vec"], batch["j_ids"], batch["j_attrs"], batch["j_mask"], batch["deck_hand"]
            )
            c_aug = torch.cat([c, batch["extra_cand"]], dim=-1)
            sh_exp = shared.unsqueeze(1).expand(-1, c_aug.size(1), -1)
            res_logits = self.shop_res(torch.cat([sh_exp, c_aug], dim=-1)).squeeze(-1)
            is_reord = batch["extra_cand"][:, :, 0] > 0.5
            if is_reord.any():
                non_reord_mask = mask & (~is_reord)
                anchor = logits.masked_fill(~non_reord_mask, -1e9).max(dim=-1, keepdim=True).values
                reord_base = anchor + self.reorder_prior[0] + self.reorder_prior[1] * batch["extra_cand"][:, :, 1]
                logits = torch.where(is_reord, reord_base, logits)
            logits = (logits + res_logits).masked_fill(~mask, -1e9)
            p_emb = self.phase_emb(torch.ones(shared.size(0), dtype=torch.long, device=shared.device))
            values = values + self.val_res(torch.cat([shared, p_emb], dim=-1)).squeeze(-1)

        return logits, values

    def forward_combat_raw(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run TacticsNet with shared build representation injected -> (act_l, cnt_l, card_l, values)."""
        shared = self.shared_enc(
            batch["econ_vec"], batch["j_ids"], batch["j_attrs"], batch["j_mask"], batch["deck_hand"]
        )
        tn = self.tactics_net
        card_x = batch["card_x"]
        card_mask = batch["card_mask"]
        glob_x = batch["glob_x"]
        joker_ids = batch["t_joker_ids"]
        boss_id = batch["boss_id"]
        can_discard = batch["can_discard"]

        j_mask = (joker_ids != 0).unsqueeze(-1).to(glob_x.dtype)
        j_pool = (tn.joker_emb(joker_ids) * j_mask).sum(dim=1) / j_mask.sum(dim=1).clamp(min=1.0)
        b_e = tn.boss_emb(boss_id)
        g_e = tn.global_enc(torch.cat([glob_x, j_pool, b_e], dim=-1)) + self.tactics_build_proj(shared)

        n = card_x.size(1)
        h = tn.card_in(torch.cat([card_x, g_e.unsqueeze(1).expand(-1, n, -1)], dim=-1)) * card_mask.unsqueeze(-1).to(card_x.dtype)
        for blk in tn.blocks:
            h = blk(h, card_mask)

        m_f = card_mask.unsqueeze(-1).to(h.dtype)
        h_mean = h.sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        h_max = h.masked_fill(~card_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(card_mask.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))

        ctx = tn.ctx_proj(torch.cat([g_e, h_mean, h_max], dim=-1))
        act_logits = tn.act_head(ctx).clone()
        act_logits[:, 1] = act_logits[:, 1].masked_fill(~can_discard, -1e9)
        cnt_logits = tn.cnt_head(ctx).view(-1, 2, 5)
        card_logits = tn.card_head(torch.cat([h, ctx.unsqueeze(1).expand(-1, n, -1)], dim=-1))

        p_emb = self.phase_emb(torch.zeros(shared.size(0), dtype=torch.long, device=shared.device))
        values = self.combat_val(torch.cat([shared, ctx, p_emb], dim=-1)).squeeze(-1)
        return act_logits, cnt_logits, card_logits, values

    def score_combat_candidates(
        self,
        act_logits: torch.Tensor,   # [B, 2]
        cnt_logits: torch.Tensor,   # [B, 2, 5]
        card_logits: torch.Tensor,  # [B, N, 2]
        card_mask: torch.Tensor,    # [B, N] bool
        cand_kind: torch.Tensor,    # [B, K] int64 (0=Play, 1=Discard)
        cand_cnt: torch.Tensor,     # [B, K] int64 (0..4 for k=1..5)
        cand_cards: torch.Tensor,   # [B, K, N] float32 (1 if card in subset else 0)
        cand_mask: torch.Tensor,    # [B, K] bool
        cand_bonus: torch.Tensor | None = None,  # [B, K] float32 visible score prior
    ) -> torch.Tensor:
        """Compute factored log-likelihood logits for Top-K combat candidates -> [B, K]."""
        act_lp = F.log_softmax(act_logits, dim=-1)  # [B, 2]
        cnt_lp = F.log_softmax(cnt_logits, dim=-1)  # [B, 2, 5]
        # Per-card Bernoulli log probs for Play (0) and Discard (1)
        log_p1 = -F.softplus(-card_logits)  # [B, N, 2]
        log_p0 = -F.softplus(card_logits)   # [B, N, 2]
        cm = card_mask.unsqueeze(-1).to(card_logits.dtype)
        log_p1 = log_p1 * cm
        log_p0 = log_p0 * cm

        bsz, kmax = cand_kind.shape
        safe_kind = cand_kind.clamp(0, 1)
        safe_cnt = cand_cnt.clamp(0, 4)

        # Gather action kind logp: [B, K]
        a_lp = act_lp.gather(1, safe_kind)
        # Gather count logp: [B, K]
        c_lp_kind = cnt_lp.gather(1, safe_kind.unsqueeze(-1).expand(-1, -1, 5))  # [B, K, 5]
        c_lp = c_lp_kind.gather(2, safe_cnt.unsqueeze(-1)).squeeze(-1)

        # Card subset logp: pick channel 0 (Play) or 1 (Discard) per candidate
        # sum_{n in S} log_p1 + sum_{n not in S} log_p0 = sum_n log_p0 + sum_{n in S} (log_p1 - log_p0)
        diff = log_p1 - log_p0  # [B, N, 2]
        base_p0 = log_p0.sum(dim=1)  # [B, 2]
        # Play channel [B, K] and Discard channel [B, K]
        play_cards = torch.bmm(cand_cards, diff[:, :, 0:1]).squeeze(-1) + base_p0[:, 0:1]
        disc_cards = torch.bmm(cand_cards, diff[:, :, 1:2]).squeeze(-1) + base_p0[:, 1:2]
        is_disc = (safe_kind == 1)
        card_lp = torch.where(is_disc, disc_cards, play_cards)

        logits = a_lp + c_lp + card_lp
        if cand_bonus is not None:
            logits = logits + self.combat_score_scale * cand_bonus
        return logits.masked_fill(~cand_mask, -1e9)

    def forward_combat(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        act_l, cnt_l, card_l, values = self.forward_combat_raw(batch)
        logits = self.score_combat_candidates(
            act_l, cnt_l, card_l, batch["card_mask"],
            batch["cand_kind"], batch["cand_cnt"], batch["cand_cards"], batch["cand_mask"],
        )
        return logits, values

    def param_groups(self, shop_lr: float, combat_lr: float) -> list[dict[str, Any]]:
        if not self.use_joint:
            return [{"params": list(self.parameters()), "lr": shop_lr}]
        combat_ids = {id(p) for p in self.tactics_net.parameters()} | {id(p) for p in self.tactics_build_proj.parameters()}
        shop_params = [p for p in self.parameters() if id(p) not in combat_ids]
        combat_params = [p for p in self.parameters() if id(p) in combat_ids]
        return [
            {"params": shop_params, "lr": shop_lr},
            {"params": combat_params, "lr": combat_lr},
        ]


def collate_shop(feats: list[dict[str, Any]], device: torch.device, *, use_blocks: bool) -> dict[str, torch.Tensor]:
    bsz = len(feats)
    max_o = max(len(f["owned"]) for f in feats)
    max_l = max(len(f["c_kind"]) for f in feats)

    s_num = np.stack([f["s_num"] for f in feats])
    pack_id = np.array([f["pack_id"] for f in feats], dtype=np.int64)
    owned = np.zeros((bsz, max_o), dtype=np.int64)
    c_num = np.zeros((bsz, max_l, S4_CAND_DIM), dtype=np.float32)
    c_kind = np.zeros((bsz, max_l), dtype=np.int64)
    c_key = np.zeros((bsz, max_l), dtype=np.int64)
    mask = np.zeros((bsz, max_l), dtype=np.bool_)

    for i, f in enumerate(feats):
        n = len(f["c_kind"])
        owned[i, : len(f["owned"])] = f["owned"]
        c_num[i, :n] = f["c_num"]
        c_kind[i, :n] = f["c_kind"]
        c_key[i, :n] = f["c_key"]
        mask[i, :n] = True

    out = {
        "s_num": torch.as_tensor(s_num, device=device),
        "pack_id": torch.as_tensor(pack_id, device=device),
        "owned": torch.as_tensor(owned, device=device),
        "c_num": torch.as_tensor(c_num, device=device),
        "c_kind": torch.as_tensor(c_kind, device=device),
        "c_key": torch.as_tensor(c_key, device=device),
        "mask": torch.as_tensor(mask, device=device),
    }
    if use_blocks:
        extra_cand = np.zeros((bsz, max_l, EXTRA_ACTION_CAND_DIM), dtype=np.float32)
        for i, f in enumerate(feats):
            n = len(f["c_kind"])
            extra_cand[i, :n] = f["extra_cand"]
        out["econ_vec"] = torch.as_tensor(np.stack([f["econ_vec"] for f in feats]), device=device)
        out["j_ids"] = torch.as_tensor(np.stack([f["j_ids"] for f in feats]), device=device)
        out["j_attrs"] = torch.as_tensor(np.stack([f["j_attrs"] for f in feats]), device=device)
        out["j_mask"] = torch.as_tensor(np.stack([f["j_mask"] for f in feats]), device=device)
        out["deck_hand"] = torch.as_tensor(np.stack([f["deck_hand"] for f in feats]), device=device)
        out["extra_cand"] = torch.as_tensor(extra_cand, device=device)
    return out


def collate_combat(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    bsz = len(feats)
    max_n = max(f["card_x"].shape[0] for f in feats)
    max_j = max(len(f["t_joker_ids"]) for f in feats)
    max_k = max(len(f["cand_kind"]) for f in feats)

    card_x = np.zeros((bsz, max_n, feats[0]["card_x"].shape[1]), dtype=np.float32)
    card_mask = np.zeros((bsz, max_n), dtype=np.bool_)
    glob_x = np.stack([f["glob_x"] for f in feats])
    t_joker_ids = np.zeros((bsz, max_j), dtype=np.int64)
    boss_id = np.array([f["boss_id"] for f in feats], dtype=np.int64)
    can_discard = np.array([f["can_discard"] for f in feats], dtype=np.bool_)
    cand_kind = np.zeros((bsz, max_k), dtype=np.int64)
    cand_cnt = np.zeros((bsz, max_k), dtype=np.int64)
    cand_cards = np.zeros((bsz, max_k, max_n), dtype=np.float32)
    cand_bonus = np.zeros((bsz, max_k), dtype=np.float32)
    cand_mask = np.zeros((bsz, max_k), dtype=np.bool_)

    for i, f in enumerate(feats):
        n = f["card_x"].shape[0]
        k = len(f["cand_kind"])
        card_x[i, :n] = f["card_x"]
        card_mask[i, :n] = True
        t_joker_ids[i, : len(f["t_joker_ids"])] = f["t_joker_ids"]
        cand_kind[i, :k] = f["cand_kind"]
        cand_cnt[i, :k] = f["cand_cnt"]
        cand_cards[i, :k, :n] = f["cand_cards"]
        cand_bonus[i, :k] = f["cand_bonus"]
        cand_mask[i, :k] = True

    return {
        "econ_vec": torch.as_tensor(np.stack([f["econ_vec"] for f in feats]), device=device),
        "j_ids": torch.as_tensor(np.stack([f["j_ids"] for f in feats]), device=device),
        "j_attrs": torch.as_tensor(np.stack([f["j_attrs"] for f in feats]), device=device),
        "j_mask": torch.as_tensor(np.stack([f["j_mask"] for f in feats]), device=device),
        "deck_hand": torch.as_tensor(np.stack([f["deck_hand"] for f in feats]), device=device),
        "card_x": torch.as_tensor(card_x, device=device),
        "card_mask": torch.as_tensor(card_mask, device=device),
        "glob_x": torch.as_tensor(glob_x, device=device),
        "t_joker_ids": torch.as_tensor(t_joker_ids, device=device),
        "boss_id": torch.as_tensor(boss_id, device=device),
        "can_discard": torch.as_tensor(can_discard, device=device),
        "cand_kind": torch.as_tensor(cand_kind, device=device),
        "cand_cnt": torch.as_tensor(cand_cnt, device=device),
        "cand_cards": torch.as_tensor(cand_cards, device=device),
        "cand_bonus": torch.as_tensor(cand_bonus, device=device),
        "cand_mask": torch.as_tensor(cand_mask, device=device),
    }
