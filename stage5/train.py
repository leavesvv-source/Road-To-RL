#!/usr/bin/env python3
"""Stage 5 parallel synchronous clipped PPO trainer (supports S5-A, S5-B, S5-C, S5-D).

Features:
- Warm start from Stage 4 build@1000000 + tactics.pt with zero-degradation init
- Per-phase discount GAE (gamma_shop=0.99, gamma_combat=0.998) across full trajectories
- Differential learning rates (combat_lr = 0.1 * shop_lr) + frozen reference tactics KL penalty
- Exact atomic checkpointing (policy_NNNNNNN.pt + resume_NNNNNNN.pt) and exact resume
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
import pickle
import random
import sys
import time
import traceback
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.ppo import load_seeds, masked_categorical_stats
from stage2.tactics import TacticsNet
from stage3.rollout import _partition_jobs, _plan_wave_games
from stage3.train import (
    _atomic_torch_save,
    _to_cpu_clone,
    capture_rng_state,
    resolve_resume_path,
    restore_rng_state,
    set_deterministic,
)
from stage5 import VALID_MODES
from stage5.env import S5Transition, make_frozen_tactics, run_game_s5
from stage5.model import Stage5Agent, collate_combat, collate_shop

DEFAULT_SEEDS = Path("results/stage3/rl_seeds.json")
DEFAULT_BUILD_CKPT = Path("results/stage4/build/resume_1000000.pt")
DEFAULT_TACTICS_CKPT = Path("results/stage2/tactics.pt")
DEFAULT_SEED_OFFSET = 40_000  # Fresh slice of 80,000 unseen seeds after build@1M's 36,823


@dataclass
class S5TrainConfig:
    mode: str
    out: Path
    device: str = "cpu"
    workers: int = 6
    steps: int = 1_000_000       # target shop+pack decisions
    batch: int = 4096            # shop+pack decisions per PPO update
    checkpoint_every: int = 50_000
    resume: Path | None = None
    seed: int = 17
    seed_offset: int = DEFAULT_SEED_OFFSET
    seeds: Path = DEFAULT_SEEDS
    build_ckpt: Path = DEFAULT_BUILD_CKPT
    tactics_ckpt: Path = DEFAULT_TACTICS_CKPT
    clip_eps: float = 0.2
    gamma_shop: float = 0.99
    gamma_combat: float = 0.998
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    kl_coef: float = 0.05        # frozen reference tactics KL penalty for S5-D
    lr: float = 3e-4
    combat_lr_mult: float = 0.1
    epochs: int = 4
    minibatch: int = 256
    max_grad_norm: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def compute_phased_gae(
    transitions: Sequence[S5Transition],
    *,
    gamma_shop: float,
    gamma_combat: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-episode GAE with per-phase discount factors."""
    n = len(transitions)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        tr = transitions[t]
        g = gamma_combat if tr.phase == 0 else gamma_shop
        next_v = 0.0 if t == n - 1 else float(transitions[t + 1].old_value)
        delta = float(tr.reward) + g * next_v - float(tr.old_value)
        gae = delta + g * gae_lambda * gae
        adv[t] = gae
        ret[t] = gae + float(tr.old_value)
    return adv, ret


def _episode_seeds(seed_base: int, game_seed: str) -> tuple[int, int]:
    digest = hashlib.blake2b(f"{int(seed_base)}:{game_seed}".encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF, int.from_bytes(digest[8:], "little")


def _serialize_sd(state_dict: dict[str, torch.Tensor]) -> bytes:
    payload = {k: v.detach().cpu().contiguous().numpy() for k, v in state_dict.items()}
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def _worker_main(worker_id: int, conn: Connection, mode: str) -> None:
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tactics = make_frozen_tactics()
        model = Stage5Agent(mode)
        model.eval()
        conn.send(("ready", None))
    except BaseException:
        conn.send(("init_error", traceback.format_exc()))
        return

    try:
        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break
            if cmd == "close":
                break
            weights_bytes, jobs, seed_base = payload
            cur_seed = None
            try:
                if weights_bytes is not None:
                    raw = pickle.loads(weights_bytes)
                    model.load_state_dict({k: torch.from_numpy(a) for k, a in raw.items()}, strict=True)
                    model.eval()
                results = []
                for ep_idx, game_seed in jobs:
                    cur_seed = game_seed
                    rng_seed, view_key = _episode_seeds(seed_base, game_seed)
                    random.seed(rng_seed)
                    np.random.seed(rng_seed & 0xFFFF_FFFF)
                    torch.manual_seed(rng_seed)
                    rec, trs = run_game_s5(
                        game_seed, model, tactics, sample=True,
                        device=torch.device("cpu"), run_id=f"s5-{seed_base}-{game_seed}",
                        view_key=view_key, verify=False,
                    )
                    if rec["end_reason"] == "error":
                        raise RuntimeError(f"Game error seed={game_seed}: {rec['error']}")
                    results.append((ep_idx, {
                        "transitions": trs,
                        "end_reason": rec["end_reason"],
                        "blinds": rec["blinds"],
                        "ante": rec["ante"],
                        "reorders": rec["reorder_count"],
                        "tarot_targets": rec["tarot_target_count"],
                    }))
                conn.send(("ok", results))
            except BaseException:
                conn.send(("error", cur_seed, traceback.format_exc()))
    finally:
        conn.close()


class S5RolloutPool:
    """Spawn-based CPU actor pool counting target shop+pack decisions."""

    def __init__(self, workers: int, mode: str) -> None:
        self.workers = int(workers)
        self.mode = mode
        self._closed = False
        self._batch_id = 0
        self._synced = [0] * self.workers
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        ctx = mp.get_context("spawn")
        try:
            for wid in range(self.workers):
                pconn, cconn = ctx.Pipe(duplex=True)
                proc = ctx.Process(target=_worker_main, args=(wid, cconn, mode), name=f"s5-worker-{wid}")
                proc.start()
                cconn.close()
                self._conns.append(pconn)
                self._procs.append(proc)
            for wid, conn in enumerate(self._conns):
                status, info = conn.recv()
                if status != "ready":
                    raise RuntimeError(f"Worker {wid} init failed:\n{info}")
        except BaseException:
            self.close()
            raise

    def collect(
        self,
        state_dict: dict[str, torch.Tensor],
        seeds: Sequence[str],
        seed_base: int,
        target_shop_steps: int,
    ) -> tuple[list[dict[str, Any]], int]:
        weights_bytes = _serialize_sd(state_dict)
        self._batch_id += 1
        bid = self._batch_id

        episodes: list[dict[str, Any]] = []
        collected_shop = 0
        consumed = 0
        total_seeds = len(seeds)

        while collected_shop < target_shop_steps:
            rem = total_seeds - consumed
            if rem <= 0:
                raise RuntimeError(f"Exhausted seeds at collected_shop={collected_shop}/{target_shop_steps}")
            wave_n = _plan_wave_games(target_shop_steps - collected_shop, collected_shop, consumed, self.workers, rem)
            wave_jobs = [(consumed + i, str(seeds[consumed + i])) for i in range(wave_n)]
            chunks = _partition_jobs(wave_jobs, self.workers)
            for wid, chunk in enumerate(chunks):
                wb = weights_bytes if self._synced[wid] != bid else None
                self._synced[wid] = bid
                self._conns[wid].send(("run_batch", (wb, chunk, seed_base)))
            wave_res = []
            for wid in range(len(chunks)):
                msg = self._conns[wid].recv()
                if msg[0] != "ok":
                    raise RuntimeError(f"Worker {wid} failed on seed={msg[1]}:\n{msg[2]}")
                wave_res.extend(msg[1])
            wave_res.sort(key=lambda x: x[0])
            for _, ep in wave_res:
                episodes.append(ep)
                collected_shop += sum(1 for tr in ep["transitions"] if tr.phase == 1)
            consumed += wave_n
        return episodes, consumed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        for c in self._conns:
            try:
                c.close()
            except Exception:
                pass
        self._conns.clear()
        self._procs.clear()


def ppo_update_s5(
    model: Stage5Agent,
    ref_tactics: TacticsNet | None,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[S5Transition],
    advantages: np.ndarray,
    returns: np.ndarray,
    config: S5TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Run clipped PPO across shop and (for S5-D) combat transitions with reference KL."""
    adv = np.asarray(advantages, dtype=np.float32).copy()
    ret = np.asarray(returns, dtype=np.float32).copy()

    shop_idx = np.array([i for i, tr in enumerate(transitions) if tr.phase == 1], dtype=np.int64)
    combat_idx = np.array([i for i, tr in enumerate(transitions) if tr.phase == 0], dtype=np.int64)

    # Normalize advantages per phase so combat & shop policy gradients stay well-scaled
    for idxs in (shop_idx, combat_idx):
        if len(idxs) > 1:
            sub = adv[idxs]
            adv[idxs] = (sub - sub.mean()) / (sub.std(ddof=0) + 1e-8)

    old_logps = np.array([tr.old_logp for tr in transitions], dtype=np.float32)
    actions_all = np.array([tr.action for tr in transitions], dtype=np.int64)

    model.train()
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "ref_kl": 0.0, "grad_norm": 0.0}
    updates = 0

    for _ in range(config.epochs):
        s_ord = rng.permutation(shop_idx) if len(shop_idx) else np.zeros(0, dtype=np.int64)
        c_ord = rng.permutation(combat_idx) if len(combat_idx) else np.zeros(0, dtype=np.int64)
        n_s_mb = math.ceil(len(s_ord) / config.minibatch) if len(s_ord) else 0
        n_c_mb = math.ceil(len(c_ord) / config.minibatch) if len(c_ord) else 0
        n_steps = max(n_s_mb, n_c_mb)

        for step_i in range(n_steps):
            total_loss = torch.zeros((), device=device)
            p_loss_val, v_loss_val, ent_val, kl_val, rkl_val = 0.0, 0.0, 0.0, 0.0, 0.0
            parts = 0

            # Shop minibatch
            if step_i < n_s_mb:
                mb_i = s_ord[step_i * config.minibatch : (step_i + 1) * config.minibatch]
                mb_feats = [transitions[int(k)].feature for k in mb_i]
                batch = collate_shop(mb_feats, device, use_blocks=model.use_blocks)
                mb_a = torch.as_tensor(actions_all[mb_i], dtype=torch.long, device=device)
                mb_olp = torch.as_tensor(old_logps[mb_i], dtype=torch.float32, device=device)
                mb_adv = torch.as_tensor(adv[mb_i], dtype=torch.float32, device=device)
                mb_ret = torch.as_tensor(ret[mb_i], dtype=torch.float32, device=device)

                logits, values = model.forward_shop(batch)
                _, _, ent, new_lp = masked_categorical_stats(logits, batch["mask"], mb_a)
                assert new_lp is not None
                lr_t = new_lp - mb_olp
                ratio = torch.exp(lr_t)
                pl = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv).mean()
                vl = 0.5 * F.mse_loss(values, mb_ret)
                em = ent.mean()
                total_loss = total_loss + pl + config.vf_coef * vl - config.ent_coef * em
                p_loss_val += float(pl.item()); v_loss_val += float(vl.item()); ent_val += float(em.item())
                kl_val += float(((ratio - 1.0) - lr_t).mean().item())
                parts += 1

            # Combat minibatch (S5-D only)
            if step_i < n_c_mb and model.use_joint:
                mb_i = c_ord[step_i * config.minibatch : (step_i + 1) * config.minibatch]
                mb_feats = [transitions[int(k)].feature for k in mb_i]
                cb = collate_combat(mb_feats, device)
                mb_a = torch.as_tensor(actions_all[mb_i], dtype=torch.long, device=device)
                mb_olp = torch.as_tensor(old_logps[mb_i], dtype=torch.float32, device=device)
                mb_adv = torch.as_tensor(adv[mb_i], dtype=torch.float32, device=device)
                mb_ret = torch.as_tensor(ret[mb_i], dtype=torch.float32, device=device)

                act_l, cnt_l, card_l, values = model.forward_combat_raw(cb)
                logits = model.score_combat_candidates(
                    act_l, cnt_l, card_l, cb["card_mask"],
                    cb["cand_kind"], cb["cand_cnt"], cb["cand_cards"], cb["cand_mask"], cb["cand_bonus"],
                )
                probs, log_probs, ent, new_lp = masked_categorical_stats(logits, cb["cand_mask"], mb_a)
                assert new_lp is not None
                lr_t = new_lp - mb_olp
                ratio = torch.exp(lr_t)
                pl = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv).mean()
                vl = 0.5 * F.mse_loss(values, mb_ret)
                em = ent.mean()
                c_loss = pl + config.vf_coef * vl - config.ent_coef * em

                # KL penalty against frozen reference TacticsNet to prevent catastrophic forgetting
                if ref_tactics is not None and config.kl_coef > 0.0:
                    with torch.no_grad():
                        r_act, r_cnt, r_card = ref_tactics(
                            cb["card_x"], cb["card_mask"], cb["glob_x"],
                            cb["t_joker_ids"], cb["boss_id"], cb["can_discard"],
                        )
                        r_logits = model.score_combat_candidates(
                            r_act, r_cnt, r_card, cb["card_mask"],
                            cb["cand_kind"], cb["cand_cnt"], cb["cand_cards"], cb["cand_mask"], cb["cand_bonus"],
                        )
                        _, r_lp, _, _ = masked_categorical_stats(r_logits, cb["cand_mask"])
                    mask_f = cb["cand_mask"]
                    safe_diff = torch.where(mask_f, log_probs - r_lp, torch.zeros_like(log_probs))
                    ref_kl = (probs * safe_diff).sum(dim=-1).mean()
                    c_loss = c_loss + config.kl_coef * ref_kl
                    rkl_val += float(ref_kl.item())

                total_loss = total_loss + c_loss
                p_loss_val += float(pl.item()); v_loss_val += float(vl.item()); ent_val += float(em.item())
                kl_val += float(((ratio - 1.0) - lr_t).mean().item())
                parts += 1

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
            optimizer.step()

            stats["policy_loss"] += p_loss_val / parts
            stats["value_loss"] += v_loss_val / parts
            stats["entropy"] += ent_val / parts
            stats["approx_kl"] += kl_val / parts
            stats["ref_kl"] += rkl_val
            stats["grad_norm"] += gn
            updates += 1

    return {k: v / max(1, updates) for k, v in stats.items()}


def save_s5_checkpoints(
    out_dir: Path,
    step: int,
    *,
    model: Stage5Agent,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    update_rng: np.random.Generator,
    counters: dict[str, Any],
    seed_cursor: int,
    config: S5TrainConfig,
) -> tuple[Path, Path]:
    pol_path = out_dir / f"policy_{step:07d}.pt"
    res_path = out_dir / f"resume_{step:07d}.pt"
    full_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _atomic_torch_save({"mode": config.mode, "step": int(step), "model_state": full_sd}, pol_path)
    _atomic_torch_save({
        "version": 1,
        "mode": config.mode,
        "step": int(step),
        "model_state": full_sd,
        "optimizer_state": _to_cpu_clone(optimizer.state_dict()),
        "rng_state": capture_rng_state(device, update_rng),
        "counters": dict(counters),
        "seed_cursor": int(seed_cursor),
        "config": config.to_dict(),
    }, res_path)
    return pol_path, res_path


def train_s5(config: S5TrainConfig) -> dict[str, Any]:
    if config.mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {config.mode!r}")
    device = torch.device(config.device)
    all_seeds = [str(s) for s in load_seeds(config.seeds)]
    seeds = all_seeds[config.seed_offset :]
    if not seeds:
        raise ValueError(f"No seeds available after offset {config.seed_offset}")
    config.out.mkdir(parents=True, exist_ok=True)

    resume_ckpt = None
    set_deterministic(config.seed, device)
    model = Stage5Agent(config.mode)

    if config.resume is not None:
        rpath = resolve_resume_path(config.resume)
        resume_ckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        if resume_ckpt.get("mode") != config.mode:
            raise ValueError(f"Resume mode {resume_ckpt.get('mode')!r} != {config.mode!r}")
        model.load_state_dict(resume_ckpt["model_state"], strict=True)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.param_groups(config.lr, config.lr * config.combat_lr_mult))
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        update_rng = np.random.default_rng(config.seed)
        counters = dict(resume_ckpt["counters"])
        seed_cursor = int(resume_ckpt["seed_cursor"])
    else:
        model.load_warm_start(config.build_ckpt, config.tactics_ckpt, torch.device("cpu"))
        model = model.to(device)
        optimizer = torch.optim.Adam(model.param_groups(config.lr, config.lr * config.combat_lr_mult))
        update_rng = np.random.default_rng(config.seed)
        counters = {
            "training_steps": 0,
            "collected_steps": 0,
            "combat_steps": 0,
            "updates": 0,
            "episodes": 0,
            "wins": 0,
            "losses": 0,
            "truncated": 0,
            "blinds": 0,
            "reorders": 0,
            "tarot_targets": 0,
            "elapsed_sec": 0.0,
            "last_checkpoint_step": 0,
        }
        seed_cursor = 0

    ref_tactics: TacticsNet | None = None
    if model.use_joint:
        ref_tactics = TacticsNet(d_model=128, n_layers=2, n_heads=4, dropout=0.0)
        t_payload = torch.load(config.tactics_ckpt, map_location="cpu", weights_only=False)
        ref_tactics.load_state_dict(t_payload["model_state"], strict=True)
        ref_tactics = ref_tactics.to(device).eval()
        for p in ref_tactics.parameters():
            p.requires_grad_(False)

    pool = S5RolloutPool(config.workers, config.mode)
    if resume_ckpt is not None:
        restore_rng_state(resume_ckpt["rng_state"], device, update_rng)

    log_path = config.out / "train.jsonl"
    log_mode = "a" if resume_ckpt is not None and log_path.exists() else "w"
    elapsed_offset = float(counters.get("elapsed_sec", 0.0))
    t0 = time.perf_counter()

    try:
        with open(log_path, log_mode, encoding="utf-8") as log_fh:
            while int(counters["training_steps"]) < config.steps:
                cur_shop = int(counters["training_steps"])
                next_ckpt = ((cur_shop // config.checkpoint_every) + 1) * config.checkpoint_every
                next_boundary = min(config.steps, next_ckpt)
                rem_to_boundary = next_boundary - cur_shop
                target = min(config.batch, rem_to_boundary)

                bt0 = time.perf_counter()
                cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                episodes, consumed = pool.collect(cpu_sd, seeds[seed_cursor:], config.seed + seed_cursor, target)
                seed_cursor += consumed

                all_trs: list[S5Transition] = []
                adv_parts: list[np.ndarray] = []
                ret_parts: list[np.ndarray] = []
                for ep in episodes:
                    trs = ep["transitions"]
                    if not trs:
                        continue
                    e_adv, e_ret = compute_phased_gae(
                        trs,
                        gamma_shop=config.gamma_shop,
                        gamma_combat=config.gamma_combat,
                        gae_lambda=config.gae_lambda,
                    )
                    all_trs.extend(trs)
                    adv_parts.append(e_adv)
                    ret_parts.append(e_ret)

                # Slice to exact rem_to_boundary shop decisions (keeping associated combat steps before that cut)
                used_shop = 0
                cut_idx = len(all_trs)
                for idx_t, tr in enumerate(all_trs):
                    if tr.phase == 1:
                        used_shop += 1
                        if used_shop == rem_to_boundary:
                            cut_idx = idx_t + 1
                            break
                collected_shop = sum(1 for tr in all_trs if tr.phase == 1)
                used_trs = all_trs[:cut_idx]
                used_adv = np.concatenate(adv_parts, axis=0)[:cut_idx]
                used_ret = np.concatenate(ret_parts, axis=0)[:cut_idx]
                used_shop_final = sum(1 for tr in used_trs if tr.phase == 1)
                used_combat = len(used_trs) - used_shop_final

                rollout_sec = time.perf_counter() - bt0
                ut0 = time.perf_counter()
                ppo_stats = ppo_update_s5(
                    model, ref_tactics, optimizer, used_trs, used_adv, used_ret, config, device, update_rng
                )
                update_sec = time.perf_counter() - ut0
                elapsed_sec = elapsed_offset + (time.perf_counter() - t0)

                b_ep = len(episodes)
                b_wins = sum(1 for e in episodes if e["end_reason"] == "won")
                b_losses = sum(1 for e in episodes if e["end_reason"] == "lost")
                b_trunc = sum(1 for e in episodes if e["end_reason"] == "truncated")
                b_blinds = sum(e["blinds"] for e in episodes)
                b_reord = sum(e["reorders"] for e in episodes)
                b_tarot = sum(e["tarot_targets"] for e in episodes)

                counters["training_steps"] = cur_shop + used_shop_final
                counters["collected_steps"] = int(counters["collected_steps"]) + collected_shop
                counters["combat_steps"] = int(counters["combat_steps"]) + used_combat
                counters["updates"] = int(counters["updates"]) + 1
                counters["episodes"] = int(counters["episodes"]) + b_ep
                counters["wins"] = int(counters["wins"]) + b_wins
                counters["losses"] = int(counters["losses"]) + b_losses
                counters["truncated"] = int(counters["truncated"]) + b_trunc
                counters["blinds"] = int(counters["blinds"]) + b_blinds
                counters["reorders"] = int(counters["reorders"]) + b_reord
                counters["tarot_targets"] = int(counters["tarot_targets"]) + b_tarot
                counters["elapsed_sec"] = elapsed_sec

                new_steps = int(counters["training_steps"])
                ckpt_name = None
                if new_steps == next_boundary:
                    counters["last_checkpoint_step"] = new_steps
                    pp, _ = save_s5_checkpoints(
                        config.out, new_steps, model=model, optimizer=optimizer, device=device,
                        update_rng=update_rng, counters=counters, seed_cursor=seed_cursor, config=config,
                    )
                    ckpt_name = pp.name

                ep_tot = int(counters["episodes"])
                sps = new_steps / elapsed_sec if elapsed_sec > 0 else 0.0
                row = {
                    "mode": config.mode,
                    "update": int(counters["updates"]),
                    "training_steps": new_steps,
                    "combat_steps": int(counters["combat_steps"]),
                    "batch_used_steps": used_shop_final,
                    "episodes": ep_tot,
                    "seed_cursor": seed_cursor,
                    "wins": int(counters["wins"]),
                    "truncated": int(counters["truncated"]),
                    "mean_blinds": round(counters["blinds"] / ep_tot, 6) if ep_tot else 0.0,
                    "reorders": int(counters["reorders"]),
                    "tarot_targets": int(counters["tarot_targets"]),
                    "throughput": round(sps, 2),
                    "elapsed": round(elapsed_sec, 2),
                    "rollout_sec": round(rollout_sec, 2),
                    "update_sec": round(update_sec, 2),
                    "approx_kl": round(ppo_stats["approx_kl"], 6),
                    "ref_kl": round(ppo_stats["ref_kl"], 6),
                    "entropy": round(ppo_stats["entropy"], 6),
                    "checkpoint": ckpt_name,
                }
                log_fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                log_fh.flush()
                print(
                    f"{config.mode} step={new_steps}/{config.steps} combat={counters['combat_steps']} "
                    f"ep={ep_tot} wins={counters['wins']} blinds={row['mean_blinds']:.2f} "
                    f"reord={counters['reorders']} kl={row['approx_kl']:.4f} rkl={row['ref_kl']:.4f} sps={sps:.1f}",
                    flush=True,
                )
    finally:
        pool.close()

    return {"mode": config.mode, "out": str(config.out), "seed_cursor": seed_cursor, "counters": dict(counters)}


def parse_args(argv: Sequence[str] | None = None) -> S5TrainConfig:
    ap = argparse.ArgumentParser(description="Stage 5 PPO trainer")
    ap.add_argument("--mode", required=True, choices=VALID_MODES)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--checkpoint-every", type=int, default=50_000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seed-offset", type=int, default=DEFAULT_SEED_OFFSET)
    ap.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    ap.add_argument("--build-ckpt", type=Path, default=DEFAULT_BUILD_CKPT)
    ap.add_argument("--tactics-ckpt", type=Path, default=DEFAULT_TACTICS_CKPT)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--combat-lr-mult", type=float, default=0.1)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--gamma-shop", type=float, default=0.99)
    ap.add_argument("--gamma-combat", type=float, default=0.998)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ns = ap.parse_args(argv)
    return S5TrainConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> int:
    summary = train_s5(parse_args(argv))
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
