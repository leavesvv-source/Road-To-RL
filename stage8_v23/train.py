#!/usr/bin/env python3
"""Stage 8 V2.3 Synchronized Fixed-Horizon PPO Trainer.

Implements the complete Astra High + Claude Opus xhigh converged V2.3 specification:
- Completely independent Actor (`BalatroV23Actor`) and 8-dim Survival Critic (`BalatroV23Critic`) with
  separate optimizers and ZERO cross-gradient leakage.
- Strictly synchronized fixed-horizon rollout (`horizon=512`, `policy_version_span == 0`), asserting
  pre-update log-prob consistency (`max_abs_diff < 1e-4`, `ratio ≈ 1.0`).
- Dual independent GAE traces (gamma=1.0; Macro 1.0/0.90, Combat 0.95/0.90) + `S_k(s_T)` soft bootstrap.
- Full-batch per-phase advantage normalization (`combat`, `shop+pack`, `bs+re`, std floor + clip ±5).
- Per-phase rollout temperature `T_0` applied identically to rollout, PPO log-prob, entropy, update KL, and ref KL.
- Annealable Shop-Only forward Reference KL Anchor (`beta=0.2` for 0..500k shop steps, linear decay 500k..1.5M -> 0;
  applied ONLY to `pi(a|s)` on shop/pack/blind_select; combat beta=0).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.ppo import masked_categorical_stats
from stage3.train import (
    _atomic_torch_save,
    _to_cpu_clone,
    capture_rng_state,
    resolve_resume_path,
    restore_rng_state,
    set_deterministic,
)
from stage8_v23 import (
    ANTE_CLEAR_REWARDS,
    PHASE_GROUP_COMBAT,
    PHASE_GROUP_OTHER,
    PHASE_GROUP_SHOP,
    VALID_ARMS,
)
from stage8_v23.calibrate import _critic_surv_loss
from stage8_v23.model import (
    BalatroV23Actor,
    BalatroV23Critic,
    collate_state_v23,
    collate_v23,
)
from stage8_v23.rollout import (
    SyncHorizonRolloutPool,
    V23StepRecord,
    _phase_temps_tensor,
)


@dataclass
class V23TrainConfig:
    arm: str
    out: Path
    actor_init_ckpt: Path
    critic_init_ckpt: Path
    device: str = "cuda:0"
    workers: int = 8
    m_envs: int = 16
    horizon: int = 512                # 128 envs × 512 = 65,536 decisions/batch!
    steps: int = 2_000_000            # target REAL shop steps (no free actions!)
    checkpoint_every: int = 50_000
    resume: Path | None = None
    seed: int = 17
    seed_prefix: str = "S8V23"
    # Per-phase temperatures baked into policy definition
    temp_shop: float = 0.40
    temp_combat: float = 0.25
    temp_other: float = 0.25
    # Independent Actor & Critic LRs
    lr_actor_trunk: float = 1e-5
    lr_actor_head: float = 3e-5
    lr_critic: float = 1e-4
    lr_min_frac: float = 0.2
    warmup_shop_steps: int = 50_000
    # PPO hyperparams
    epochs: int = 2
    minibatch: int = 4096
    microbatch: int = 512
    clip_eps: float = 0.10
    ent_coef: float = 0.0005
    target_kl: float = 0.008
    kl_early_stop: float = 0.015
    actor_max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 1.0
    # Shop-only annealable forward reference KL anchor (beta=0 for v23_free)
    ref_kl_beta: float = 0.20
    ref_kl_hold_steps: int = 500_000
    ref_kl_zero_steps: int = 1_500_000
    allow_lethal_bypass: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def lr_mult(cur_shop: int, cfg: V23TrainConfig) -> float:
    if cfg.warmup_shop_steps > 0 and cur_shop < cfg.warmup_shop_steps:
        return max(0.1, float(cur_shop) / float(cfg.warmup_shop_steps))
    denom = max(1, cfg.steps - cfg.warmup_shop_steps)
    prog = min(1.0, max(0.0, float(cur_shop - cfg.warmup_shop_steps) / float(denom)))
    return cfg.lr_min_frac + 0.5 * (1.0 - cfg.lr_min_frac) * (1.0 + math.cos(math.pi * prog))


def ref_kl_beta_at(cur_shop: int, cfg: V23TrainConfig) -> float:
    if cfg.ref_kl_beta <= 0.0:
        return 0.0
    if cur_shop <= cfg.ref_kl_hold_steps:
        return float(cfg.ref_kl_beta)
    if cur_shop >= cfg.ref_kl_zero_steps:
        return 0.0
    span = max(1, cfg.ref_kl_zero_steps - cfg.ref_kl_hold_steps)
    frac = 1.0 - float(cur_shop - cfg.ref_kl_hold_steps) / float(span)
    return float(cfg.ref_kl_beta) * max(0.0, min(1.0, frac))


def normalize_advantages_by_phase(
    trs: Sequence[V23StepRecord],
    *,
    std_floor: float = 0.05,
    min_group_n: int = 64,
    clip_val: float = 5.0,
) -> np.ndarray:
    """Full-batch per-phase advantage normalization with std floor and global fallback."""
    raw = np.array([t.advantage for t in trs], dtype=np.float32)
    pgs = np.array([t.phase_group for t in trs], dtype=np.int64)
    g_mean = float(raw.mean()) if len(raw) else 0.0
    g_std = max(std_floor, float(raw.std(ddof=0))) if len(raw) > 1 else 1.0

    out = np.empty_like(raw)
    for pg in (PHASE_GROUP_COMBAT, PHASE_GROUP_SHOP, PHASE_GROUP_OTHER):
        mask = pgs == pg
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        if cnt < min_group_n:
            normed = (raw[mask] - g_mean) / g_std
        else:
            vals = raw[mask]
            sd = max(std_floor, float(vals.std(ddof=0)))
            normed = (vals - float(vals.mean())) / sd
        out[mask] = np.clip(normed, -clip_val, clip_val)
    return out


def ppo_update_v23(
    actor: BalatroV23Actor,
    critic: BalatroV23Critic,
    ref_actor: BalatroV23Actor | None,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    trs: Sequence[V23StepRecord],
    cfg: V23TrainConfig,
    cur_ref_beta: float,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(trs)
    # 1. Hard assertion: strictly single policy version across entire rollout fragment!
    pvers = {t.policy_version for t in trs}
    if len(pvers) != 1:
        raise AssertionError(f"policy_version_span != 0: found versions {sorted(pvers)}")

    adv_arr = normalize_advantages_by_phase(trs)
    acts = np.array([t.action for t in trs], dtype=np.int64)
    plans = np.array([t.plan_idx for t in trs], dtype=np.int64)
    old_lp_a = np.array([t.old_logp_a for t in trs], dtype=np.float32)
    old_lp_p = np.array([t.old_logp_p for t in trs], dtype=np.float32)
    old_lp_joint = old_lp_a + old_lp_p
    pgs = np.array([t.phase_group for t in trs], dtype=np.int64)
    surv_y = np.stack([t.surv_target for t in trs], axis=0)
    surv_m = np.stack([t.surv_mask for t in trs], axis=0)

    # 2. Hard pre-update consistency assertion on first minibatch (logp diff < 1e-4, ratio ≈ 1.0)!
    actor.eval()
    chk_n = min(n, max(64, min(512, cfg.minibatch)))
    chk_idxs = np.arange(chk_n)
    chk_batch = collate_v23(
        [trs[int(i)].feature for i in chk_idxs],
        device,
        p_nums_list=[trs[int(i)].p_num for i in chk_idxs],
    )
    chk_temps = _phase_temps_tensor([int(pgs[i]) for i in chk_idxs], cfg.temp_shop, cfg.temp_combat, cfg.temp_other, device)
    chk_a = torch.as_tensor(acts[chk_idxs], dtype=torch.long, device=device)
    chk_p = torch.as_tensor(plans[chk_idxs], dtype=torch.long, device=device)
    with torch.no_grad():
        al, cl, ce = actor.forward_actions(chk_batch)
        _, _, _, lpa = masked_categorical_stats(al / chk_temps.unsqueeze(-1), chk_batch["c_mask"], chk_a)
        assert lpa is not None
        chosen_e = ce.gather(1, chk_a.view(-1, 1, 1).expand(-1, 1, ce.shape[-1])).squeeze(1)
        pl = actor.score_plans(cl, chosen_e, chk_batch["p_num"], chk_batch["p_mask"])
        _, _, _, lpp = masked_categorical_stats(pl / chk_temps.unsqueeze(-1), chk_batch["p_mask"], chk_p)
        assert lpp is not None
        lpp = lpp.masked_fill(chk_batch["p_mask"].sum(dim=-1) <= 1, 0.0)
        recomp_lp = (lpa + lpp).cpu().numpy()
    max_lp_err = float(np.max(np.abs(recomp_lp - old_lp_joint[chk_idxs])))
    if max_lp_err > 1e-4:
        raise AssertionError(f"Pre-update logprob mismatch: max_abs_diff={max_lp_err:.6f} > 1e-4")

    # 3. Pre-update Critic audit on freshly rolled-out batch (8-dim BCE, A8 BCE vs base rate, phase EV)
    critic.eval()
    pre_v = np.empty(n, dtype=np.float32)
    pre_sl = np.empty((n, surv_y.shape[1]), dtype=np.float32)
    mb_sz = max(64, int(cfg.microbatch))
    with torch.no_grad():
        for s0 in range(0, n, mb_sz * 2):
            s1 = min(n, s0 + mb_sz * 2)
            sb = collate_state_v23([trs[i].feature for i in range(s0, s1)], device)
            vs, _, sl = critic(sb)
            pre_v[s0:s1] = vs.cpu().numpy()
            pre_sl[s0:s1] = sl.cpu().numpy()
    sl_t = torch.from_numpy(pre_sl)
    sy_t = torch.from_numpy(surv_y)
    sm_t = torch.from_numpy(surv_m)
    pre_c_bce = float(((F.binary_cross_entropy_with_logits(sl_t, sy_t, reduction="none") * sm_t).sum() / sm_t.sum().clamp(min=1.0)).item())
    m8 = sm_t[:, 7] > 0.5
    if m8.any():
        y8, l8 = sy_t[m8, 7], sl_t[m8, 7]
        pre_a8_bce = float(F.binary_cross_entropy_with_logits(l8, y8).item())
        p8 = min(1.0 - 1e-6, max(1e-6, float(y8.mean().item())))
        pre_a8_base = float(-(p8 * math.log(p8) + (1.0 - p8) * math.log(1.0 - p8)))
    else:
        pre_a8_bce, pre_a8_base = 0.0, 0.0
    # Proxy returns for EV = old_value + advantage (GAE return target)
    ret_proxy = np.array([t.old_value + t.advantage for t in trs], dtype=np.float64)
    def _phase_ev(pg_code: int) -> float:
        m_pg = pgs == pg_code
        if int(m_pg.sum()) < 32:
            return 0.0
        yt = ret_proxy[m_pg]
        vp = pre_v[m_pg].astype(np.float64)
        return float(1.0 - np.var(yt - vp) / max(1e-9, np.var(yt)))
    pre_shop_ev = _phase_ev(PHASE_GROUP_SHOP)
    pre_comb_ev = _phase_ev(PHASE_GROUP_COMBAT)

    # Shop-only reference KL mask: shop, pack_opening, blind_select (exclude combat & round_eval)
    ref_kl_eligible = np.array([t.feature.get("phase") in ("shop", "pack_opening", "blind_select") for t in trs], dtype=np.bool_)

    actor.train()
    critic.train()
    if ref_actor is not None:
        ref_actor.eval()

    stats = {
        "pi_loss": 0.0, "c_loss": 0.0, "c_bce": 0.0, "ent": 0.0,
        "upd_kl": 0.0, "ref_kl": 0.0, "clipfrac": 0.0,
        "gn_actor": 0.0, "gn_critic": 0.0, "pre_lp_err": max_lp_err,
        "pre_c_bce": pre_c_bce, "pre_a8_bce": pre_a8_bce, "pre_a8_base": pre_a8_base,
        "pre_shop_ev": pre_shop_ev, "pre_comb_ev": pre_comb_ev,
        "early_stopped": 0.0, "mb_updates": 0.0,
    }
    actor_updates = 0
    critic_updates = 0
    stop_actor = False

    for _ in range(cfg.epochs):
        order = rng.permutation(n)
        for start in range(0, n, cfg.minibatch):
            idxs = order[start : start + cfg.minibatch]
            m_tot = len(idxs)

            # --- A. Independent Critic Update via microbatches (ZERO gradient into Actor!) ---
            critic_opt.zero_grad(set_to_none=True)
            mb_c_loss = 0.0
            mb_c_bce = 0.0
            for ms in range(0, m_tot, mb_sz):
                sub_idxs = idxs[ms : ms + mb_sz]
                w = float(len(sub_idxs)) / float(m_tot)
                sb = collate_state_v23([trs[int(i)].feature for i in sub_idxs], device)
                mb_sy = torch.as_tensor(surv_y[sub_idxs], dtype=torch.float32, device=device)
                mb_sm = torch.as_tensor(surv_m[sub_idxs], dtype=torch.float32, device=device)
                _, s_probs, s_logits = critic(sb)
                c_loss, c_bce = _critic_surv_loss(s_logits, s_probs, mb_sy, mb_sm)
                if not torch.isfinite(c_loss):
                    raise FloatingPointError(f"Non-finite critic loss: {c_loss.item()}")
                (c_loss * w).backward()
                mb_c_loss += float(c_loss.item()) * w
                mb_c_bce += float(c_bce.item()) * w
            gn_c = float(torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.critic_max_grad_norm))
            if not math.isfinite(gn_c):
                raise FloatingPointError(f"Non-finite critic grad_norm: {gn_c}")
            critic_opt.step()
            stats["c_loss"] += mb_c_loss
            stats["c_bce"] += mb_c_bce
            stats["gn_critic"] += gn_c
            critic_updates += 1

            # --- B. Independent Actor Update via microbatches (KL early stop + Shop-Only Reference KL) ---
            if stop_actor:
                continue

            actor_opt.zero_grad(set_to_none=True)
            mb_pi = mb_ent = mb_kl = mb_cf = 0.0
            mb_rkl_sum = 0.0
            mb_rkl_cnt = 0
            total_rkl_eligible = int(ref_kl_eligible[idxs].sum())

            for ms in range(0, m_tot, mb_sz):
                sub_idxs = idxs[ms : ms + mb_sz]
                w = float(len(sub_idxs)) / float(m_tot)
                batch = collate_v23(
                    [trs[int(i)].feature for i in sub_idxs],
                    device,
                    p_nums_list=[trs[int(i)].p_num for i in sub_idxs],
                )
                mb_a = torch.as_tensor(acts[sub_idxs], dtype=torch.long, device=device)
                mb_p = torch.as_tensor(plans[sub_idxs], dtype=torch.long, device=device)
                mb_olp = torch.as_tensor(old_lp_joint[sub_idxs], dtype=torch.float32, device=device)
                mb_adv = torch.as_tensor(adv_arr[sub_idxs], dtype=torch.float32, device=device)
                mb_temps = _phase_temps_tensor([int(pgs[i]) for i in sub_idxs], cfg.temp_shop, cfg.temp_combat, cfg.temp_other, device)

                a_logits, cls_out, cand_emb = actor.forward_actions(batch)
                scaled_a = a_logits / mb_temps.unsqueeze(-1)
                _, logp_all_a, ent_a, new_lpa = masked_categorical_stats(scaled_a, batch["c_mask"], mb_a)
                assert new_lpa is not None

                chosen_emb = cand_emb.gather(1, mb_a.view(-1, 1, 1).expand(-1, 1, cand_emb.shape[-1])).squeeze(1)
                p_logits = actor.score_plans(cls_out, chosen_emb, batch["p_num"], batch["p_mask"])
                multi_p = batch["p_mask"].sum(dim=-1) > 1
                _, _, ent_p, new_lpp = masked_categorical_stats(p_logits / mb_temps.unsqueeze(-1), batch["p_mask"], mb_p)
                assert new_lpp is not None
                new_lpp = new_lpp.masked_fill(~multi_p, 0.0)
                ent_p = ent_p.masked_fill(~multi_p, 0.0)

                new_lp_joint = new_lpa + new_lpp
                log_ratio = new_lp_joint - mb_olp
                ratio = torch.exp(log_ratio)
                sub_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                sub_cf = float(((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item())

                pi_loss = -torch.min(
                    ratio * mb_adv,
                    torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv,
                ).mean()
                ent_mean = (ent_a + ent_p).mean()

                # Shop/pack/blind_select-only forward Reference KL (combat & round_eval beta=0!)
                rkl_term = torch.zeros((), device=device)
                if ref_actor is not None and total_rkl_eligible > 0:
                    shop_mask = torch.as_tensor(ref_kl_eligible[sub_idxs], dtype=torch.bool, device=device)
                    if shop_mask.any():
                        with torch.no_grad():
                            ref_a_logits, _, _ = ref_actor.forward_actions(batch)
                            ref_probs_a, ref_logp_a, _, _ = masked_categorical_stats(
                                ref_a_logits / mb_temps.unsqueeze(-1), batch["c_mask"]
                            )
                        diff_lp = torch.where(batch["c_mask"], ref_logp_a - logp_all_a, torch.zeros_like(logp_all_a))
                        kl_per_state = (ref_probs_a * diff_lp).sum(dim=-1)
                        sub_rkl_sum = kl_per_state[shop_mask].sum()
                        rkl_term = sub_rkl_sum / float(total_rkl_eligible)
                        mb_rkl_sum += float(sub_rkl_sum.item())
                        mb_rkl_cnt += int(shop_mask.sum().item())

                micro_loss = (pi_loss - cfg.ent_coef * ent_mean) * w + cur_ref_beta * rkl_term
                if not torch.isfinite(micro_loss):
                    raise FloatingPointError(f"Non-finite actor loss: {micro_loss.item()}")
                micro_loss.backward()

                mb_pi += float(pi_loss.item()) * w
                mb_ent += float(ent_mean.item()) * w
                mb_kl += sub_kl * w
                mb_cf += sub_cf * w

            if mb_kl > cfg.kl_early_stop and actor_updates > 0:
                actor_opt.zero_grad(set_to_none=True)
                stop_actor = True
                stats["early_stopped"] = 1.0
                continue

            gn_a = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.actor_max_grad_norm))
            if not math.isfinite(gn_a):
                raise FloatingPointError(f"Non-finite actor grad_norm: {gn_a}")
            actor_opt.step()

            stats["pi_loss"] += mb_pi
            stats["ent"] += mb_ent
            stats["upd_kl"] += mb_kl
            stats["ref_kl"] += mb_rkl_sum / max(1, mb_rkl_cnt)
            stats["clipfrac"] += mb_cf
            stats["gn_actor"] += gn_a
            actor_updates += 1

    stats["mb_updates"] = float(actor_updates)
    for k in ("pi_loss", "ent", "upd_kl", "ref_kl", "clipfrac", "gn_actor"):
        stats[k] /= max(1, actor_updates)
    for k in ("c_loss", "c_bce", "gn_critic"):
        stats[k] /= max(1, critic_updates)
    return stats


def save_v23_checkpoints(
    out_dir: Path,
    step: int,
    *,
    actor: BalatroV23Actor,
    critic: BalatroV23Critic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    device: torch.device,
    update_rng: np.random.Generator,
    counters: dict[str, Any],
    seed_cursor: int,
    cfg: V23TrainConfig,
) -> tuple[Path, Path]:
    pol_path = out_dir / f"policy_{step:08d}.pt"
    res_path = out_dir / f"resume_{step:08d}.pt"
    a_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    c_sd = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    temps = {"shop": cfg.temp_shop, "combat": cfg.temp_combat, "other": cfg.temp_other}
    _atomic_torch_save({
        "version": "v23_policy",
        "arm": cfg.arm,
        "step": int(step),
        "actor_state": a_sd,
        "critic_state": c_sd,
        "temps": temps,
        "ante_weights": list(ANTE_CLEAR_REWARDS),
    }, pol_path)
    _atomic_torch_save({
        "version": "v23_resume",
        "arm": cfg.arm,
        "step": int(step),
        "actor_state": a_sd,
        "critic_state": c_sd,
        "actor_opt_state": _to_cpu_clone(actor_opt.state_dict()),
        "critic_opt_state": _to_cpu_clone(critic_opt.state_dict()),
        "rng_state": capture_rng_state(device, update_rng),
        "counters": dict(counters),
        "seed_cursor": int(seed_cursor),
        "config": cfg.to_dict(),
    }, res_path)
    return pol_path, res_path


def train_v23(cfg: V23TrainConfig) -> dict[str, Any]:
    if cfg.arm not in VALID_ARMS:
        raise ValueError(f"Invalid V2.3 arm {cfg.arm!r}")

    device = torch.device(cfg.device)
    cfg.out.mkdir(parents=True, exist_ok=True)
    wins_path = cfg.out / "wins.jsonl"

    set_deterministic(cfg.seed, device)
    actor = BalatroV23Actor()
    critic = BalatroV23Critic()
    update_rng = np.random.default_rng(cfg.seed)

    # Frozen reference BC Actor (always loaded so we can log ref_kl on BOTH arms!)
    bc_blob = torch.load(cfg.actor_init_ckpt, map_location="cpu", weights_only=False)
    ref_actor = BalatroV23Actor().to(device)
    ref_actor.load_state_dict(bc_blob["actor_state"], strict=True)
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    resume_ckpt = None
    if cfg.resume is not None:
        rpath = resolve_resume_path(cfg.resume)
        resume_ckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        assert resume_ckpt.get("arm") == cfg.arm
        actor.load_state_dict(resume_ckpt["actor_state"], strict=True)
        critic.load_state_dict(resume_ckpt["critic_state"], strict=True)
    else:
        actor.load_state_dict(bc_blob["actor_state"], strict=True)
        crit_blob = torch.load(cfg.critic_init_ckpt, map_location="cpu", weights_only=False)
        critic.load_state_dict(crit_blob["critic_state"], strict=True)

    actor = actor.to(device)
    critic = critic.to(device)
    trunk_p, head_p = actor.trunk_and_head_params()
    actor_opt = torch.optim.AdamW(
        [
            {"params": trunk_p, "lr": cfg.lr_actor_trunk},
            {"params": head_p, "lr": cfg.lr_actor_head},
        ],
        weight_decay=1e-4,
    )
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.lr_critic, weight_decay=1e-4)

    if resume_ckpt is not None:
        actor_opt.load_state_dict(resume_ckpt["actor_opt_state"])
        critic_opt.load_state_dict(resume_ckpt["critic_opt_state"])
        counters = dict(resume_ckpt["counters"])
        seed_cursor = int(resume_ckpt["seed_cursor"])
        restore_rng_state(resume_ckpt["rng_state"], device, update_rng)
    else:
        counters = {
            "shop_steps": 0,
            "combat_steps": 0,
            "other_steps": 0,
            "total_decisions": 0,
            "updates": 0,
            "policy_version": 0,
            "episodes": 0,
            "wins": 0,
            "a5": 0,
            "a6": 0,
            "a8": 0,
            "missed_lethal_deaths": 0,
            "errors": 0,
            "elapsed_sec": 0.0,
            "last_checkpoint_step": 0,
        }
        seed_cursor = 0
        # Save step-0 baseline checkpoint
        save_v23_checkpoints(
            cfg.out, 0,
            actor=actor, critic=critic, actor_opt=actor_opt, critic_opt=critic_opt,
            device=device, update_rng=update_rng, counters=counters, seed_cursor=seed_cursor, cfg=cfg,
        )

    pool = SyncHorizonRolloutPool(
        workers=cfg.workers,
        m_envs=cfg.m_envs,
        device=device,
        allow_lethal_bypass=cfg.allow_lethal_bypass,
    )
    log_path = cfg.out / "train.jsonl"
    log_mode = "a" if (resume_ckpt is not None and log_path.exists()) else "w"
    elapsed_offset = float(counters.get("elapsed_sec", 0.0))
    t0 = time.perf_counter()

    try:
        with open(log_path, log_mode, encoding="utf-8") as log_fh, open(wins_path, "a", encoding="utf-8") as wins_fh:
            while int(counters["shop_steps"]) < cfg.steps:
                cur_shop = int(counters["shop_steps"])
                mult = lr_mult(cur_shop, cfg)
                actor_opt.param_groups[0]["lr"] = cfg.lr_actor_trunk * mult
                actor_opt.param_groups[1]["lr"] = cfg.lr_actor_head * mult
                critic_opt.param_groups[0]["lr"] = cfg.lr_critic * mult
                cur_beta = ref_kl_beta_at(cur_shop, cfg)

                pver = int(counters["policy_version"])
                bt0 = time.perf_counter()
                trs, done_eps, seed_cursor = pool.collect_horizon(
                    actor,
                    critic,
                    horizon=cfg.horizon,
                    policy_version=pver,
                    seed_prefix=cfg.seed_prefix,
                    seed_cursor=seed_cursor,
                    temp_shop=cfg.temp_shop,
                    temp_combat=cfg.temp_combat,
                    temp_other=cfg.temp_other,
                )
                roll_s = time.perf_counter() - bt0

                ut0 = time.perf_counter()
                pstats = ppo_update_v23(
                    actor, critic, ref_actor, actor_opt, critic_opt,
                    trs, cfg, cur_beta, device, update_rng,
                )
                upd_s = time.perf_counter() - ut0

                # Update counters strictly from real substantive decisions (no free actions!)
                b_shop = sum(1 for t in trs if t.phase_group == PHASE_GROUP_SHOP)
                b_comb = sum(1 for t in trs if t.phase_group == PHASE_GROUP_COMBAT)
                b_oth = len(trs) - b_shop - b_comb
                counters["shop_steps"] = int(counters["shop_steps"]) + b_shop
                counters["combat_steps"] = int(counters["combat_steps"]) + b_comb
                counters["other_steps"] = int(counters["other_steps"]) + b_oth
                counters["total_decisions"] = int(counters["total_decisions"]) + len(trs)
                counters["updates"] = int(counters["updates"]) + 1
                counters["policy_version"] = pver + 1

                b_eps = 0
                b_wins = b_a5 = b_a6 = b_a8 = b_mld = 0
                b_rbl_sum = 0
                b_a4_cash: list[float] = []
                for ep in done_eps:
                    if ep["end_reason"] == "error":
                        counters["errors"] = int(counters["errors"]) + 1
                        continue
                    b_eps += 1
                    b_rbl_sum += int(ep["reached_blind_idx"])
                    b_mld += int(ep["missed_lethal_deaths"])
                    if ep["ante"] >= 5:
                        b_a5 += 1
                    if ep["ante"] >= 6:
                        b_a6 += 1
                    if ep["ante"] >= 8:
                        b_a8 += 1
                    if ep["a4_cash"] is not None:
                        b_a4_cash.append(float(ep["a4_cash"]))
                    if ep["won"]:
                        b_wins += 1
                        if ep.get("tape"):
                            wins_fh.write(json.dumps({
                                "shop_step": int(counters["shop_steps"]),
                                "seed": ep["seed"],
                                "blinds": ep["blinds"],
                                "tape": ep["tape"],
                            }, separators=(",", ":")) + "\n")
                            wins_fh.flush()

                counters["episodes"] = int(counters["episodes"]) + b_eps
                counters["wins"] = int(counters["wins"]) + b_wins
                counters["a5"] = int(counters["a5"]) + b_a5
                counters["a6"] = int(counters["a6"]) + b_a6
                counters["a8"] = int(counters["a8"]) + b_a8
                counters["missed_lethal_deaths"] = int(counters["missed_lethal_deaths"]) + b_mld

                elapsed = elapsed_offset + (time.perf_counter() - t0)
                counters["elapsed_sec"] = elapsed

                # Save checkpoint when crossing checkpoint_every shop step boundary or final target
                new_shop = int(counters["shop_steps"])
                last_ck = int(counters["last_checkpoint_step"])
                ckpt_saved = None
                next_ck_target = ((last_ck // cfg.checkpoint_every) + 1) * cfg.checkpoint_every
                if new_shop >= next_ck_target or new_shop >= cfg.steps:
                    ck_step = min(cfg.steps, (new_shop // cfg.checkpoint_every) * cfg.checkpoint_every)
                    if ck_step <= last_ck:
                        ck_step = new_shop
                    counters["last_checkpoint_step"] = ck_step
                    save_v23_checkpoints(
                        cfg.out, ck_step,
                        actor=actor, critic=critic, actor_opt=actor_opt, critic_opt=critic_opt,
                        device=device, update_rng=update_rng, counters=counters, seed_cursor=seed_cursor, cfg=cfg,
                    )
                    ckpt_saved = ck_step

                row = {
                    "arm": cfg.arm,
                    "update": int(counters["updates"]),
                    "shop_steps": new_shop,
                    "combat_steps": int(counters["combat_steps"]),
                    "total_decisions": int(counters["total_decisions"]),
                    "lr_head": round(actor_opt.param_groups[1]["lr"], 7),
                    "ref_beta": round(cur_beta, 4),
                    "batch_eps": b_eps,
                    "batch_rbl": round(b_rbl_sum / max(1, b_eps), 3),
                    "batch_a6": round(b_a6 / max(1, b_eps), 4),
                    "batch_a8": round(b_a8 / max(1, b_eps), 4),
                    "batch_wins": b_wins,
                    "tot_wins": int(counters["wins"]),
                    "batch_a4_cash": round(sum(b_a4_cash) / len(b_a4_cash), 2) if b_a4_cash else None,
                    "batch_mld": b_mld,
                    "c_bce": round(pstats["c_bce"], 4),
                    "pre_c_bce": round(pstats["pre_c_bce"], 4),
                    "pre_a8_bce": round(pstats["pre_a8_bce"], 4),
                    "pre_a8_base": round(pstats["pre_a8_base"], 4),
                    "pre_shop_ev": round(pstats["pre_shop_ev"], 4),
                    "pre_comb_ev": round(pstats["pre_comb_ev"], 4),
                    "pre_lp_err": round(pstats["pre_lp_err"], 6),
                    "ent": round(pstats["ent"], 4),
                    "upd_kl": round(pstats["upd_kl"], 5),
                    "ref_kl": round(pstats["ref_kl"], 5),
                    "clipfrac": round(pstats["clipfrac"], 4),
                    "early_stop": int(pstats["early_stopped"]),
                    "dec_sps": round(len(trs) / max(1e-3, roll_s + upd_s), 1),
                    "roll_s": round(roll_s, 2),
                    "upd_s": round(upd_s, 2),
                    "elapsed": round(elapsed, 1),
                    "checkpoint": ckpt_saved,
                }
                log_fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                log_fh.flush()
                print(
                    f"{cfg.arm} u={row['update']:03d} shop={new_shop}/{cfg.steps} dec={row['total_decisions']} "
                    f"eps={b_eps} rbl={row['batch_rbl']:.2f} a6={row['batch_a6']*100:.1f}% a8={row['batch_a8']*100:.1f}% "
                    f"w={b_wins}/{row['tot_wins']} a4$={row['batch_a4_cash']} bce={row['c_bce']:.3f} "
                    f"a8bce={row['pre_a8_bce']:.3f}/{row['pre_a8_base']:.3f} sev={row['pre_shop_ev']:.2f} "
                    f"kl={row['upd_kl']:.4f} rkl={row['ref_kl']:.4f}(b={cur_beta:.2f}) ent={row['ent']:.3f} "
                    f"cf={row['clipfrac']*100:.1f}% sps={row['dec_sps']:.0f} ({row['roll_s']:.1f}s+{row['upd_s']:.1f}s)",
                    flush=True,
                )
    finally:
        pool.close()

    return dict(counters)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--actor-init", type=Path, required=True)
    ap.add_argument("--critic-init", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--m-envs", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--checkpoint-every", type=int, default=50_000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seed-prefix", default="S8V23")
    ap.add_argument("--temp-shop", type=float, default=0.40)
    ap.add_argument("--temp-combat", type=float, default=0.25)
    ap.add_argument("--temp-other", type=float, default=0.25)
    ap.add_argument("--lr-actor-trunk", type=float, default=1e-5)
    ap.add_argument("--lr-actor-head", type=float, default=3e-5)
    ap.add_argument("--lr-critic", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--microbatch", type=int, default=512)
    ap.add_argument("--clip-eps", type=float, default=0.10)
    ap.add_argument("--ent-coef", type=float, default=0.0005)
    ap.add_argument("--ref-kl-beta", type=float, default=0.20)
    ap.add_argument("--ref-kl-hold", type=int, default=500_000)
    ap.add_argument("--ref-kl-zero", type=int, default=1_500_000)
    args = ap.parse_args()

    cfg = V23TrainConfig(
        arm=args.arm,
        out=args.out,
        actor_init_ckpt=args.actor_init,
        critic_init_ckpt=args.critic_init,
        device=args.device,
        workers=args.workers,
        m_envs=args.m_envs,
        horizon=args.horizon,
        steps=args.steps,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        seed=args.seed,
        seed_prefix=args.seed_prefix,
        temp_shop=args.temp_shop,
        temp_combat=args.temp_combat,
        temp_other=args.temp_other,
        lr_actor_trunk=args.lr_actor_trunk,
        lr_actor_head=args.lr_actor_head,
        lr_critic=args.lr_critic,
        epochs=args.epochs,
        minibatch=args.minibatch,
        microbatch=args.microbatch,
        clip_eps=args.clip_eps,
        ent_coef=args.ent_coef,
        ref_kl_beta=0.0 if args.arm == "v23_free" else args.ref_kl_beta,
        ref_kl_hold_steps=args.ref_kl_hold,
        ref_kl_zero_steps=args.ref_kl_zero,
    )
    train_v23(cfg)


if __name__ == "__main__":
    main()
