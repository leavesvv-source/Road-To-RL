#!/usr/bin/env python3
"""Stage 8 BalatroZero V2 Unified Batched-GPU PPO Trainer.

Supports:
- v2_warm:    Cold-start initialized from v2_warm_init.pt -> ZERO permanent BC/KL anchor -> pure autonomous unified PPO
- v2_scratch: Pure random initialization -> ZERO expert data, ZERO old-model states -> pure from-scratch unified PPO

Both arms share the EXACT same V2-S Entity Transformer, engine-computed public action consequences,
multi-stage survival + power auxiliary heads, progressive blind rewards, and online Failure-Driven Restarts.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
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

from stage2.ppo import compute_episode_gae, masked_categorical_stats
from stage3.train import (
    _atomic_torch_save,
    _to_cpu_clone,
    capture_rng_state,
    resolve_resume_path,
    restore_rng_state,
    set_deterministic,
)
from stage8 import VALID_ARMS
from stage8.model import BalatroV2Net, collate_v2
from stage8.rollout import BatchedGPURolloutPool, FailureRestartBuffer, V2Transition


@dataclass
class V2TrainConfig:
    arm: str
    out: Path
    device: str = "cuda:0"
    workers: int = 6
    m_envs: int = 16
    steps: int = 10_000_000        # target shop steps (unified decisions ~2.5-3.5x this!)
    batch_shop: int = 4096
    checkpoint_every: int = 250_000
    resume: Path | None = None
    init_ckpt: Path | None = None
    seed: int = 17
    seed_prefix: str = "S8V2"
    lr_max: float = 1e-4
    lr_min: float = 1e-5
    warmup_steps: int = 200_000
    clip_eps: float = 0.2
    gamma: float = 0.995
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    aux_bce_coef: float = 0.2
    aux_pow_coef: float = 0.1
    restart_prob: float = 0.40
    epochs: int = 3
    minibatch: int = 512
    max_grad_norm: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def lr_schedule(cur_step: int, cfg: V2TrainConfig) -> float:
    if cfg.warmup_steps > 0 and cur_step < cfg.warmup_steps:
        frac = max(0.1, float(cur_step) / float(cfg.warmup_steps))
        return cfg.lr_max * frac
    denom = max(1, cfg.steps - cfg.warmup_steps)
    prog = min(1.0, max(0.0, float(cur_step - cfg.warmup_steps) / float(denom)))
    return cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + math.cos(math.pi * prog))


def ppo_update_v2(
    model: BalatroV2Net,
    optimizer: torch.optim.Optimizer,
    trs: Sequence[V2Transition],
    advantages: np.ndarray,
    returns: np.ndarray,
    cfg: V2TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(trs)
    adv = np.asarray(advantages, dtype=np.float32).copy()
    ret = np.asarray(returns, dtype=np.float32).copy()
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std(ddof=0) + 1e-8)

    old_lps = np.array([t.old_logp for t in trs], dtype=np.float32)
    acts = np.array([t.action for t in trs], dtype=np.int64)
    aux_y = np.stack([t.aux_targets for t in trs], axis=0)
    aux_m = np.stack([t.aux_mask for t in trs], axis=0)
    pow_y = np.array([t.power_target for t in trs], dtype=np.float32)
    pow_m = np.array([t.power_mask for t in trs], dtype=np.float32)

    model.train()
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "aux_bce": 0.0, "aux_pow": 0.0, "ent": 0.0, "kl": 0.0, "gn": 0.0}
    updates = 0
    for _ in range(cfg.epochs):
        order = rng.permutation(n)
        for start in range(0, n, cfg.minibatch):
            idxs = order[start : start + cfg.minibatch]
            batch = collate_v2([trs[int(i)].feature for i in idxs], device)
            mb_a = torch.as_tensor(acts[idxs], dtype=torch.long, device=device)
            mb_olp = torch.as_tensor(old_lps[idxs], dtype=torch.float32, device=device)
            mb_adv = torch.as_tensor(adv[idxs], dtype=torch.float32, device=device)
            mb_ret = torch.as_tensor(ret[idxs], dtype=torch.float32, device=device)
            mb_ay = torch.as_tensor(aux_y[idxs], dtype=torch.float32, device=device)
            mb_am = torch.as_tensor(aux_m[idxs], dtype=torch.float32, device=device)
            mb_py = torch.as_tensor(pow_y[idxs], dtype=torch.float32, device=device)
            mb_pm = torch.as_tensor(pow_m[idxs], dtype=torch.float32, device=device)

            logits, v_sc, v_ms, v_pw = model(batch)
            _, _, ent, new_lp = masked_categorical_stats(logits, batch["c_mask"], mb_a)
            assert new_lp is not None
            lr_t = new_lp - mb_olp
            ratio = torch.exp(lr_t)
            pl = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv).mean()
            vl = F.smooth_l1_loss(v_sc, mb_ret)
            bce = (F.binary_cross_entropy_with_logits(v_ms, mb_ay, reduction="none") * mb_am).sum() / mb_am.sum().clamp(min=1.0)
            pwl = (F.smooth_l1_loss(v_pw, mb_py, reduction="none") * mb_pm).sum() / mb_pm.sum().clamp(min=1.0)
            em = ent.mean()
            loss = pl + cfg.vf_coef * vl + cfg.aux_bce_coef * bce + cfg.aux_pow_coef * pwl - cfg.ent_coef * em
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss: {loss.item()}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm))
            if not math.isfinite(gn):
                raise FloatingPointError(f"Non-finite grad_norm: {gn}")
            optimizer.step()

            stats["pi_loss"] += float(pl.item())
            stats["v_loss"] += float(vl.item())
            stats["aux_bce"] += float(bce.item())
            stats["aux_pow"] += float(pwl.item())
            stats["ent"] += float(em.item())
            stats["kl"] += float(((ratio - 1.0) - lr_t).mean().item())
            stats["gn"] += gn
            updates += 1

    return {k: v / max(1, updates) for k, v in stats.items()}


def save_v2_checkpoints(
    out_dir: Path,
    step: int,
    *,
    model: BalatroV2Net,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    update_rng: np.random.Generator,
    rollout_rng: np.random.Generator,
    restart_buf: FailureRestartBuffer,
    counters: dict[str, Any],
    seed_cursor: int,
    cfg: V2TrainConfig,
) -> tuple[Path, Path]:
    pol_path = out_dir / f"policy_{step:08d}.pt"
    res_path = out_dir / f"resume_{step:08d}.pt"
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _atomic_torch_save({"arm": cfg.arm, "step": int(step), "model_state": sd}, pol_path)
    _atomic_torch_save({
        "version": 1,
        "arm": cfg.arm,
        "step": int(step),
        "model_state": sd,
        "optimizer_state": _to_cpu_clone(optimizer.state_dict()),
        "rng_state": capture_rng_state(device, update_rng),
        "rollout_rng_state": rollout_rng.bit_generator.state,
        "restart_buf": restart_buf.state_dict(),
        "counters": dict(counters),
        "seed_cursor": int(seed_cursor),
        "config": cfg.to_dict(),
    }, res_path)
    return pol_path, res_path


def _decision_gae(trs, gamma, lam):
    """Menu choices train the policy but advance neither game time nor GAE decay."""
    if not any(t.selection for t in trs):
        return compute_episode_gae([t.reward for t in trs],[t.old_value for t in trs],gamma,lam)
    adv = np.empty(len(trs), np.float32)
    ret = np.empty_like(adv)
    carry = following = 0.
    for i in reversed(range(len(trs))):
        t = trs[i]
        discount, trace = (1.,1.) if t.selection else (gamma,lam)
        carry = t.reward + discount*(following + trace*carry) - t.old_value
        adv[i], ret[i] = carry, carry + t.old_value
        following = t.old_value
    if not np.isfinite(ret).all() or not np.isfinite(adv).all():
        raise FloatingPointError("nonfinite selection advantage")
    return adv,ret


def train_v2(cfg: V2TrainConfig) -> dict[str, Any]:
    if cfg.arm not in VALID_ARMS:
        raise ValueError(f"Invalid arm {cfg.arm!r}")
    if cfg.arm == "v2_scratch" and cfg.init_ckpt is not None:
        raise ValueError("v2_scratch must start from pure random weights (init_ckpt must be None)!")

    device = torch.device(cfg.device)
    cfg.out.mkdir(parents=True, exist_ok=True)
    wins_path = cfg.out / "wins.jsonl"

    set_deterministic(cfg.seed, device)
    model = BalatroV2Net()
    restart_buf = FailureRestartBuffer(cap_per_ante=400, seed=cfg.seed + 77)
    update_rng = np.random.default_rng(cfg.seed)
    rollout_rng = np.random.default_rng(cfg.seed + 313)

    resume_ckpt = None
    if cfg.resume is not None:
        rpath = resolve_resume_path(cfg.resume)
        resume_ckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        assert resume_ckpt.get("arm") == cfg.arm
        model.load_state_dict(resume_ckpt["model_state"], strict=True)
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_max, weight_decay=1e-4)
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        restart_buf.load_state_dict(resume_ckpt["restart_buf"])
        counters = dict(resume_ckpt["counters"])
        seed_cursor = int(resume_ckpt["seed_cursor"])
    else:
        if cfg.init_ckpt is not None:
            ic = torch.load(cfg.init_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ic["model_state"], strict=True)
            print(f"[{cfg.arm}] loaded cold-start weights from {cfg.init_ckpt}", flush=True)
        else:
            print(f"[{cfg.arm}] pure random initialization (from scratch!)", flush=True)
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_max, weight_decay=1e-4)
        counters = {
            "shop_steps": 0,
            "total_decisions": 0,
            "combat_steps": 0,
            "updates": 0,
            "episodes": 0,
            "normal_a1_eps": 0,
            "normal_a1_blinds": 0,
            "normal_a1_a6": 0,
            "normal_a1_a8": 0,
            "normal_a1_wins": 0,
            "restart_eps": 0,
            "restart_wins": 0,
            "combat_cons": 0,
            "combat_reorders": 0,
            "skips": 0,
            "errors": 0,
            "rollbacks": 0,
            "elapsed_sec": 0.0,
            "last_checkpoint_step": 0,
        }
        seed_cursor = 0

    pool = BatchedGPURolloutPool(workers=cfg.workers, m_envs=cfg.m_envs, device=device)
    if resume_ckpt is not None:
        restore_rng_state(resume_ckpt["rng_state"], device, update_rng)
        if "rollout_rng_state" in resume_ckpt:
            rollout_rng.bit_generator.state = resume_ckpt["rollout_rng_state"]

    log_path = cfg.out / "train.jsonl"
    log_mode = "a" if resume_ckpt is not None and log_path.exists() else "w"
    elapsed_offset = float(counters.get("elapsed_sec", 0.0))
    t0 = time.perf_counter()
    rolled_back = False

    try:
        with open(log_path, log_mode, encoding="utf-8") as log_fh, open(wins_path, "a", encoding="utf-8") as wins_fh:
            while int(counters["shop_steps"]) < cfg.steps:
                cur_shop = int(counters["shop_steps"])
                cur_lr = lr_schedule(cur_shop, cfg)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                next_ckpt = ((cur_shop // cfg.checkpoint_every) + 1) * cfg.checkpoint_every
                next_boundary = min(cfg.steps, next_ckpt)
                rem_to_b = next_boundary - cur_shop
                target_shop = min(cfg.batch_shop, rem_to_b)

                bt0 = time.perf_counter()
                episodes, seed_cursor = pool.collect_episodes(
                    model,
                    target_shop_steps=target_shop,
                    seed_prefix=cfg.seed_prefix,
                    seed_cursor=seed_cursor,
                    restart_buf=restart_buf,
                    restart_prob=cfg.restart_prob,
                    rng=rollout_rng,
                )
                rollout_sec = time.perf_counter() - bt0

                all_trs: list[V2Transition] = []
                adv_parts, ret_parts = [], []
                batch_shop_cnt = 0
                batch_combat_cnt = 0
                valid_eps = []
                for ep in episodes:
                    if ep["end_reason"] == "error":
                        counters["errors"] = int(counters["errors"]) + 1
                        continue
                    valid_eps.append(ep)
                    if ep["end_reason"] == "won" and ep.get("tape"):
                        wins_fh.write(json.dumps({
                            "shop_step": cur_shop, "seed": ep["seed"], "is_restart": ep["is_restart"],
                            "start_ante": ep["start_ante"], "blinds": ep["blinds"], "tape": ep["tape"],
                        }, separators=(",", ":")) + "\n")
                        wins_fh.flush()
                    trs = ep["transitions"]
                    if not trs:
                        continue
                    ea, er = _decision_gae(trs,cfg.gamma,cfg.gae_lambda)
                    all_trs.extend(trs)
                    adv_parts.append(ea)
                    ret_parts.append(er)
                    batch_shop_cnt += ep["shop_steps"]
                    batch_combat_cnt += ep["combat_steps"]

                if not all_trs:
                    continue

                adv_arr = np.concatenate(adv_parts, axis=0)
                ret_arr = np.concatenate(ret_parts, axis=0)

                ut0 = time.perf_counter()
                try:
                    pstats = ppo_update_v2(model, optimizer, all_trs, adv_arr, ret_arr, cfg, device, update_rng)
                    rolled_back = False
                except FloatingPointError as exc:
                    if rolled_back or int(counters["last_checkpoint_step"]) == 0:
                        raise
                    rolled_back = True
                    counters["rollbacks"] = int(counters["rollbacks"]) + 1
                    rb_p = cfg.out / f"resume_{int(counters['last_checkpoint_step']):08d}.pt"
                    rb = torch.load(rb_p, map_location="cpu", weights_only=False)
                    model.load_state_dict(rb["model_state"], strict=True)
                    model = model.to(device)
                    optimizer.load_state_dict(rb["optimizer_state"])
                    print(f"[WARN] {cfg.arm} NaN/Inf ({exc}); rolled back to {rb_p.name}", flush=True)
                    continue
                update_sec = time.perf_counter() - ut0
                elapsed_sec = elapsed_offset + (time.perf_counter() - t0)

                add_shop = min(batch_shop_cnt, rem_to_b)
                counters["shop_steps"] = cur_shop + add_shop
                counters["total_decisions"] = int(counters["total_decisions"]) + len(all_trs)
                counters["combat_steps"] = int(counters["combat_steps"]) + batch_combat_cnt
                counters["updates"] = int(counters["updates"]) + 1
                counters["episodes"] = int(counters["episodes"]) + len(valid_eps)

                a1_eps = [e for e in valid_eps if not e["is_restart"]]
                rs_eps = [e for e in valid_eps if e["is_restart"]]
                counters["normal_a1_eps"] = int(counters["normal_a1_eps"]) + len(a1_eps)
                counters["normal_a1_blinds"] = int(counters["normal_a1_blinds"]) + sum(e["blinds"] for e in a1_eps)
                counters["normal_a1_a6"] = int(counters["normal_a1_a6"]) + sum(1 for e in a1_eps if e["ante"] >= 6)
                counters["normal_a1_a8"] = int(counters["normal_a1_a8"]) + sum(1 for e in a1_eps if e["ante"] >= 8)
                counters["normal_a1_wins"] = int(counters["normal_a1_wins"]) + sum(1 for e in a1_eps if e["end_reason"] == "won")
                counters["restart_eps"] = int(counters["restart_eps"]) + len(rs_eps)
                counters["restart_wins"] = int(counters["restart_wins"]) + sum(1 for e in rs_eps if e["end_reason"] == "won")
                counters["combat_cons"] = int(counters["combat_cons"]) + sum(e["combat_cons"] for e in valid_eps)
                counters["combat_reorders"] = int(counters["combat_reorders"]) + sum(e["combat_reorders"] for e in valid_eps)
                counters["skips"] = int(counters["skips"]) + sum(e["skips"] for e in valid_eps)
                counters["elapsed_sec"] = elapsed_sec

                new_shop = int(counters["shop_steps"])
                ckpt_name = None
                if new_shop == next_boundary:
                    counters["last_checkpoint_step"] = new_shop
                    pp, _ = save_v2_checkpoints(
                        cfg.out, new_shop, model=model, optimizer=optimizer, device=device,
                        update_rng=update_rng, rollout_rng=rollout_rng, restart_buf=restart_buf,
                        counters=counters, seed_cursor=seed_cursor, cfg=cfg,
                    )
                    ckpt_name = pp.name

                a1_n = max(1, len(a1_eps))
                b_a1_bl = sum(e["blinds"] for e in a1_eps) / a1_n if a1_eps else 0.0
                b_a1_a6 = sum(1 for e in a1_eps if e["ante"] >= 6) / a1_n if a1_eps else 0.0
                tot_sps = int(counters["total_decisions"]) / max(1e-3, elapsed_sec)
                shop_sps = new_shop / max(1e-3, elapsed_sec)
                row = {
                    "arm": cfg.arm,
                    "update": int(counters["updates"]),
                    "shop_steps": new_shop,
                    "total_decisions": int(counters["total_decisions"]),
                    "lr": round(cur_lr, 8),
                    "batch_a1_blinds": round(b_a1_bl, 3),
                    "batch_a1_a6": round(b_a1_a6, 4),
                    "a1_wins": int(counters["normal_a1_wins"]),
                    "rs_wins": int(counters["restart_wins"]),
                    "ccons": int(counters["combat_cons"]),
                    "creor": int(counters["combat_reorders"]),
                    "skips": int(counters["skips"]),
                    "errors": int(counters["errors"]),
                    "buf_counts": restart_buf.counts(),
                    "aux_bce": round(pstats["aux_bce"], 4),
                    "ent": round(pstats["ent"], 4),
                    "kl": round(pstats["kl"], 5),
                    "shop_sps": round(shop_sps, 1),
                    "dec_sps": round(tot_sps, 1),
                    "roll_s": round(rollout_sec, 2),
                    "upd_s": round(update_sec, 2),
                    "elapsed": round(elapsed_sec, 1),
                    "checkpoint": ckpt_name,
                }
                log_fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                log_fh.flush()
                print(
                    f"{cfg.arm} shop={new_shop}/{cfg.steps} dec={counters['total_decisions']} "
                    f"a1_bl={b_a1_bl:.2f} a1_a6={100*b_a1_a6:.1f}% w={counters['normal_a1_wins']}/{counters['restart_wins']} "
                    f"cc={counters['combat_cons']} bce={row['aux_bce']:.3f} ent={row['ent']:.2f} "
                    f"sps={shop_sps:.0f}/{tot_sps:.0f} roll={rollout_sec:.1f}s upd={update_sec:.1f}s",
                    flush=True,
                )
    finally:
        pool.close()

    return {"arm": cfg.arm, "out": str(cfg.out), "seed_cursor": seed_cursor, "counters": dict(counters)}


def parse_args(argv: Sequence[str] | None = None) -> V2TrainConfig:
    ap = argparse.ArgumentParser(description="Stage 8 BalatroZero V2 Unified Batched-GPU PPO")
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--m-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--batch-shop", type=int, default=4096)
    ap.add_argument("--checkpoint-every", type=int, default=250_000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seed-prefix", default="S8V2")
    ap.add_argument("--lr-max", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=200_000)
    ap.add_argument("--restart-prob", type=float, default=0.40)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=512)
    ns = ap.parse_args(argv)
    return V2TrainConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> int:
    summary = train_v2(parse_args(argv))
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
