#!/usr/bin/env python3
"""Stage 8 V2.3 Frozen-Actor Temperature Sweep & Independent Survival Critic Calibration.

1. `--sweep-temps`: Evaluates new V2.3 BC Actor across (T_shop, T_combat, T_other) candidates on
   dev/pilot seeds so we pick the highest rollout temperature retaining >=90% A6 / >=80% A8.
2. `--calibrate`: Freezes `BalatroV23Actor`, collects `--games` (default 5,000) COMPLETE normal A1
   games at `(temp_shop, temp_combat, temp_other)` on GPU, trains `BalatroV23Critic` from scratch
   using exact 8-dim survival BCE + monotonicity penalty, audits per-phase EV / corr / milestone
   BCE vs constant base-rate BCE, and saves `v23_critic_init.pt`.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.ppo import masked_categorical_stats
from stage8_v23 import (
    ANTE_CLEAR_REWARDS,
    NUM_ANTE_MILESTONES,
    PHASE_GROUP_COMBAT,
    PHASE_GROUP_OTHER,
    PHASE_GROUP_SHOP,
    PHASE_TO_GROUP,
)
from stage8_v23.model import (
    BalatroV23Actor,
    BalatroV23Critic,
    collate_state_v23,
    collate_v23,
)
from stage8_v23.rollout import _phase_temps_tensor, _v23_worker_main


def _critic_surv_loss(
    s_logits: torch.Tensor,
    s_probs: torch.Tensor,
    y_surv: torch.Tensor,
    m_surv: torch.Tensor,
    mono_coef: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    bce_mat = F.binary_cross_entropy_with_logits(s_logits, y_surv, reduction="none") * m_surv
    bce = bce_mat.sum() / m_surv.sum().clamp(min=1.0)
    # Enforce monotonicity S_1 >= S_2 >= ... >= S_8 via soft penalty
    mono = F.relu(s_probs[:, 1:] - s_probs[:, :-1]).pow(2).mean()
    return bce + mono_coef * mono, bce


@torch.no_grad()
def _collect_complete_calibration_games(
    actor: BalatroV23Actor,
    *,
    n_games: int,
    workers: int,
    m_envs: int,
    device: torch.device,
    seed_prefix: str,
    temp_shop: float,
    temp_combat: float,
    temp_other: float,
    allow_lethal_bypass: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect `n_games` COMPLETE normal A1 games under frozen Actor at rollout temperatures."""
    actor.eval()
    n_envs = workers * m_envs
    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    for wid in range(workers):
        p_c, c_c = ctx.Pipe()
        p = ctx.Process(target=_v23_worker_main, args=(wid, c_c, m_envs, allow_lethal_bypass), daemon=True)
        p.start()
        c_c.close()
        conns.append(p_c)
        procs.append(p)
    for wid, c in enumerate(conns):
        msg = c.recv()
        if msg[0] != "ready":
            raise RuntimeError(f"Calib worker {wid} init failed:\n{msg[1]}")

    seed_cursor = 0
    gid_counter = 0

    def _next_spec() -> tuple[str, int, int]:
        nonlocal seed_cursor, gid_counter
        s_str = f"{seed_prefix}_{seed_cursor:07d}"
        seed_cursor += 1
        gid_counter += 1
        vk = int.from_bytes(hashlib.blake2b(f"v23cal:{s_str}".encode(), digest_size=8).digest(), "little")
        return s_str, vk, gid_counter

    cur_feats: list[list[dict[str, Any]]] = []
    for wid in range(workers):
        specs = [_next_spec() for _ in range(m_envs)]
        conns[wid].send(("reset_all", specs))
    for wid in range(workers):
        msg = conns[wid].recv()
        if msg[0] != "ready_feats":
            raise RuntimeError(f"Calib reset error:\n{msg[1]}")
        cur_feats.append(msg[1])

    # Per-slot live episode buffer: list of (slim_state_feat, phase_group, pre_max_cleared, step_reward)
    slot_bufs: list[list[tuple[dict[str, Any], int, int, float]]] = [[] for _ in range(n_envs)]
    dataset: list[dict[str, Any]] = []
    ep_summaries: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        while len(ep_summaries) < n_games:
            flat_feats = [cur_feats[w][s] for w in range(workers) for s in range(m_envs)]
            pgs = [PHASE_TO_GROUP.get(f["phase"], PHASE_GROUP_OTHER) for f in flat_feats]
            batch = collate_v23(flat_feats, device)
            temps = _phase_temps_tensor(pgs, temp_shop, temp_combat, temp_other, device)

            a_logits, cls_out, cand_emb = actor.forward_actions(batch)
            if (temps > 0.0).any():
                safe_t = temps.clamp(min=1e-4).unsqueeze(-1)
                probs_a, _, _, _ = masked_categorical_stats(a_logits / safe_t, batch["c_mask"])
                act_t = torch.where(
                    temps > 0.0,
                    torch.multinomial(probs_a, num_samples=1).squeeze(-1),
                    a_logits.argmax(dim=-1),
                )
            else:
                act_t = a_logits.argmax(dim=-1)
            act_np = act_t.cpu().numpy()

            p_nums_chosen = [flat_feats[i]["p_feats"][int(act_np[i])] for i in range(n_envs)]
            max_lp = max(len(pn) for pn in p_nums_chosen)
            if max_lp > 1:
                p_num_arr = np.zeros((n_envs, max_lp, p_nums_chosen[0].shape[1]), dtype=np.float32)
                p_mask_arr = np.zeros((n_envs, max_lp), dtype=np.bool_)
                for i, pn in enumerate(p_nums_chosen):
                    p_num_arr[i, : len(pn)] = pn
                    p_mask_arr[i, : len(pn)] = True
                p_num_t = torch.as_tensor(p_num_arr, device=device)
                p_mask_t = torch.as_tensor(p_mask_arr, device=device)
                chosen_emb = cand_emb.gather(1, act_t.view(-1, 1, 1).expand(-1, 1, cand_emb.shape[-1])).squeeze(1)
                p_logits = actor.score_plans(cls_out, chosen_emb, p_num_t, p_mask_t)
                if (temps > 0.0).any():
                    safe_t = temps.clamp(min=1e-4).unsqueeze(-1)
                    probs_p, _, _, _ = masked_categorical_stats(p_logits / safe_t, p_mask_t)
                    plan_t = torch.where(
                        (temps > 0.0) & (p_mask_t.sum(dim=-1) > 1),
                        torch.multinomial(probs_p, num_samples=1).squeeze(-1),
                        p_logits.argmax(dim=-1),
                    )
                else:
                    plan_t = p_logits.argmax(dim=-1)
                plan_np = plan_t.cpu().numpy()
            else:
                plan_np = np.zeros(n_envs, dtype=np.int64)

            for wid in range(workers):
                lo, hi = wid * m_envs, (wid + 1) * m_envs
                repl = [_next_spec() for _ in range(m_envs * 2)]
                conns[wid].send(("step", (act_np[lo:hi].tolist(), plan_np[lo:hi].tolist(), repl)))

            for wid in range(workers):
                msg = conns[wid].recv()
                if msg[0] != "stepped":
                    raise RuntimeError(f"Calib step error:\n{msg[1]}")
                _, step_info, next_feats = msg
                cur_feats[wid] = next_feats
                for s_i, (rew, _, _, done_ep) in enumerate(step_info):
                    e_idx = wid * m_envs + s_i
                    f = flat_feats[e_idx]
                    state_only = {
                        "s_type": f["s_type"],
                        "s_obj": f["s_obj"],
                        "s_slot": f["s_slot"],
                        "s_num": f["s_num"],
                        "hand_tok_idx": f["hand_tok_idx"],
                        "max_ante_cleared": f["max_ante_cleared"],
                    }
                    slot_bufs[e_idx].append((state_only, pgs[e_idx], int(f["max_ante_cleared"]), float(rew)))
                    if done_ep is not None:
                        buf = slot_bufs[e_idx]
                        slot_bufs[e_idx] = []
                        if done_ep["end_reason"] != "error" and len(ep_summaries) < n_games:
                            ep_summaries.append(done_ep)
                            final_c = 8 if done_ep["won"] else int(done_ep["max_ante_cleared"])
                            # Exact undiscounted remaining return (gamma=1.0)
                            rem_ret = 0.0
                            ep_rows = []
                            for st_f, pg, pre_c, r_step in reversed(buf):
                                rem_ret += r_step
                                y = np.zeros(NUM_ANTE_MILESTONES, dtype=np.float32)
                                m = np.zeros(NUM_ANTE_MILESTONES, dtype=np.float32)
                                for k in range(pre_c, NUM_ANTE_MILESTONES):
                                    m[k] = 1.0
                                    y[k] = 1.0 if k < final_c else 0.0
                                ep_rows.append({
                                    "state": st_f,
                                    "phase_group": pg,
                                    "y_surv": y,
                                    "m_surv": m,
                                    "ret": float(rem_ret),
                                    "game_idx": len(ep_summaries) - 1,
                                })
                            ep_rows.reverse()
                            dataset.extend(ep_rows)
    finally:
        for c in conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass

    n_ep = len(ep_summaries)
    wins = sum(1 for e in ep_summaries if e["won"])
    a5 = sum(1 for e in ep_summaries if e["ante"] >= 5)
    a6 = sum(1 for e in ep_summaries if e["ante"] >= 6)
    a8 = sum(1 for e in ep_summaries if e["ante"] >= 8)
    mld = sum(e["missed_lethal_deaths"] for e in ep_summaries)
    roll_stats = {
        "n_games": n_ep,
        "n_transitions": len(dataset),
        "wins": wins,
        "win_rate": round(wins / max(1, n_ep), 5),
        "a5": a5, "a6": a6, "a8": a8,
        "mean_reached_blind": round(sum(e["reached_blind_idx"] for e in ep_summaries) / max(1, n_ep), 3),
        "missed_lethal_deaths": mld,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return dataset, roll_stats


@torch.no_grad()
def audit_critic(
    critic: BalatroV23Critic,
    val_rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, Any]:
    critic.eval()
    by_pg: dict[int, list[tuple[float, float]]] = {0: [], 1: [], 2: []}
    all_logits, all_y, all_m = [], [], []
    for start in range(0, len(val_rows), batch_size):
        sub = val_rows[start : start + batch_size]
        b = collate_state_v23([r["state"] for r in sub], device)
        v_sc, _, s_log = critic(b)
        vp = v_sc.cpu().numpy()
        sl = s_log.cpu()
        for i, r in enumerate(sub):
            by_pg[r["phase_group"]].append((float(vp[i]), float(r["ret"])))
        all_logits.append(sl)
        all_y.append(torch.tensor(np.stack([r["y_surv"] for r in sub]), dtype=torch.float32))
        all_m.append(torch.tensor(np.stack([r["m_surv"] for r in sub]), dtype=torch.float32))

    pg_names = {0: "combat", 1: "shop_pack", 2: "bs_re"}
    ph_out = {}
    for pg, rows in by_pg.items():
        if not rows:
            continue
        vp = np.array([x[0] for x in rows], dtype=np.float64)
        yt = np.array([x[1] for x in rows], dtype=np.float64)
        var_y = float(np.var(yt))
        ev = float(1.0 - np.var(yt - vp) / max(1e-9, var_y))
        corr = float(np.corrcoef(vp, yt)[0, 1]) if np.std(vp) > 1e-8 and np.std(yt) > 1e-8 else 0.0
        ph_out[pg_names[pg]] = {
            "n": len(rows),
            "pred_mean": round(float(vp.mean()), 4),
            "ret_mean": round(float(yt.mean()), 4),
            "ev": round(ev, 4),
            "corr": round(corr, 4),
        }

    L = torch.cat(all_logits, dim=0)
    Y = torch.cat(all_y, dim=0)
    M = torch.cat(all_m, dim=0)
    ms_out = {}
    for k in range(NUM_ANTE_MILESTONES):
        mk = M[:, k] > 0.5
        if mk.sum() == 0:
            continue
        yk, lk = Y[mk, k], L[mk, k]
        bce = float(F.binary_cross_entropy_with_logits(lk, yk).item())
        p_hat = float(torch.sigmoid(lk).mean().item())
        p_true = float(yk.mean().item())
        p_cl = min(1.0 - 1e-6, max(1e-6, p_true))
        base_bce = float(-(p_cl * math.log(p_cl) + (1.0 - p_cl) * math.log(1.0 - p_cl)))
        ms_out[f"A{k+1}"] = {
            "n": int(mk.sum()),
            "true_rate": round(p_true, 4),
            "pred_mean": round(p_hat, 4),
            "bce": round(bce, 4),
            "base_bce": round(base_bce, 4),
        }
    return {"by_phase": ph_out, "milestones": ms_out}


def calibrate_critic(
    actor_ckpt: Path,
    out_ckpt: Path,
    *,
    n_games: int = 5000,
    workers: int = 8,
    m_envs: int = 16,
    device_str: str = "cuda:0",
    temp_shop: float = 0.40,
    temp_combat: float = 0.25,
    temp_other: float = 0.25,
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 5e-4,
    seed: int = 17,
    seed_prefix: str = "S8V23CAL",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device(device_str)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ic = torch.load(actor_ckpt, map_location="cpu", weights_only=False)
    actor = BalatroV23Actor().to(device)
    actor.load_state_dict(ic["actor_state"], strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)

    print(f"[v23-cal] collecting {n_games} complete normal-A1 games at T=({temp_shop},{temp_combat},{temp_other})...", flush=True)
    dataset, roll_stats = _collect_complete_calibration_games(
        actor,
        n_games=n_games,
        workers=workers,
        m_envs=m_envs,
        device=device,
        seed_prefix=seed_prefix,
        temp_shop=temp_shop,
        temp_combat=temp_combat,
        temp_other=temp_other,
    )
    print(f"[v23-cal] collected: {json.dumps(roll_stats)}", flush=True)

    # Split 90/10 by game_idx so validation is strictly unseen games
    n_ep = roll_stats["n_games"]
    val_games = set(rng.permutation(n_ep)[: max(1, n_ep // 10)].tolist())
    tr_rows = [r for r in dataset if r["game_idx"] not in val_games]
    val_rows = [r for r in dataset if r["game_idx"] in val_games]

    critic = BalatroV23Critic().to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_bce = float("inf")
    best_sd = None
    best_audit: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        critic.train()
        order = rng.permutation(len(tr_rows))
        tr_bce_sum = 0.0
        n_b = 0
        for start in range(0, len(tr_rows), batch_size):
            idxs = order[start : start + batch_size]
            sub = [tr_rows[int(i)] for i in idxs]
            b = collate_state_v23([r["state"] for r in sub], device)
            ys = torch.tensor(np.stack([r["y_surv"] for r in sub]), dtype=torch.float32, device=device)
            ms = torch.tensor(np.stack([r["m_surv"] for r in sub]), dtype=torch.float32, device=device)

            _, s_probs, s_logits = critic(b)
            loss, bce = _critic_surv_loss(s_logits, s_probs, ys, ms)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            tr_bce_sum += float(bce.item())
            n_b += 1
        sched.step()

        aud = audit_critic(critic, val_rows, device, batch_size=batch_size)
        val_bce = float(np.mean([v["bce"] for v in aud["milestones"].values()]))
        print(
            f"[v23-cal] ep={ep:02d}/{epochs} tr_bce={tr_bce_sum/max(1,n_b):.4f} val_bce={val_bce:.4f} "
            f"shop_ev={aud['by_phase'].get('shop_pack',{}).get('ev')} comb_ev={aud['by_phase'].get('combat',{}).get('ev')}",
            flush=True,
        )
        if val_bce < best_bce:
            best_bce = val_bce
            best_sd = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
            best_audit = aud

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "v23_critic_init",
        "critic_state": best_sd,
        "ante_weights": list(ANTE_CLEAR_REWARDS),
        "temps": {"shop": temp_shop, "combat": temp_combat, "other": temp_other},
        "rollout_stats": roll_stats,
        "audit": best_audit,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    torch.save(payload, out_ckpt)
    print(f"[v23-cal] saved {out_ckpt} in {payload['elapsed_s']}s\n  audit={json.dumps(best_audit)}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--m-envs", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--temp-shop", type=float, default=0.40)
    ap.add_argument("--temp-combat", type=float, default=0.25)
    ap.add_argument("--temp-other", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    calibrate_critic(
        args.actor_ckpt,
        args.out,
        n_games=args.games,
        workers=args.workers,
        m_envs=args.m_envs,
        device_str=args.device,
        temp_shop=args.temp_shop,
        temp_combat=args.temp_combat,
        temp_other=args.temp_other,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
