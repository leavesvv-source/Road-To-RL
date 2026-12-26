#!/usr/bin/env python3
"""Stage 8 V2.3 Behavior Cloning Actor Pretraining + Expressibility Audit.

Key V2.3 differences from V2.2:
- Trains `BalatroV23Actor` ONLY (ZERO BC Critic! Critic is calibrated strictly on-policy in calibrate.py!).
- Folds free `SwapJokersLeft/Right` and `SwapHandLeft/Right` moves from expert tapes directly into the
  next substantive commit action `(a, p)`!
- Reports exact expressibility (must be ~100% for legal Play/Discard/Shop/BlindSelect), plus
  validation Top-1, Top-5, and NLL separately for `a` and `p`!
- `--extra-wins` is OPTIONAL so we can cleanly A/B pure Zenith-3 (500 tapes) vs Zenith-3 + S7 wins!
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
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
from jackdaw.core.game import Game

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import bc_pilot
from stage2.control import BACK, FREE_ACTION_KINDS, STAKE, is_win_state, raw_legal_actions
from stage7.combat import capture_public_joker_keys
from stage8.hand_order import public_obs
from stage8.pretrain import _logical_action
from stage8.rollout import make_fast_scorer
from stage8_v23.features import (
    build_blind_select_decision_v23,
    build_combat_decision_v23,
    build_shop_decision_v23,
)
from stage8_v23.model import BalatroV23Actor, collate_v23
from stage8_v23.rollout import _strip_feat

_W_SCORER: Any = None


def _init_extract_worker() -> None:
    global _W_SCORER
    torch.set_num_threads(1)
    _W_SCORER = make_fast_scorer()


def _fold_joker_perm(n_jokers: int, j_swaps: list[list[Any]]) -> tuple[int, ...]:
    order = list(range(n_jokers))
    for op, i in j_swaps:
        j = i - 1 if op == "SwapJokersLeft" else i + 1
        if 0 <= i < n_jokers and 0 <= j < n_jokers:
            order[i], order[j] = order[j], order[i]
    return tuple(order)


def _match_action_index(actions: list[list[Any]], chosen: list[Any]) -> int:
    if chosen in actions:
        return actions.index(chosen)
    if chosen[0] in ("PlayHand", "Discard"):
        t_sub = sorted(int(i) for i in chosen[1])
        for i, a in enumerate(actions):
            if a[0] == chosen[0] and sorted(int(x) for x in a[1]) == t_sub:
                return i
    if chosen[0] == "DirectedDeath":
        for i, a in enumerate(actions):
            if a[0] == "DirectedDeath" and a[1] == chosen[1] and a[2:4] == chosen[2:4]:
                return i
    return -1


def _extract_one_tape_v23(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seed_str = str(rec["seed"])
    tape = rec.get("tape") or []
    stats = {
        "play_tot": 0, "play_cov": 0,
        "disc_tot": 0, "disc_cov": 0,
        "ccons_tot": 0, "ccons_cov": 0,
        "shop_tot": 0, "shop_cov": 0,
        "bs_tot": 0, "bs_cov": 0,
        "p_tot": 0, "p_cov": 0, "p_non_id": 0,
    }
    if not tape:
        return [], stats

    g = Game.new(BACK, STAKE, seed_str)
    samples: list[dict[str, Any]] = []
    pre_boss_jokers: list[str] = []
    max_ante_cleared = 0
    free_in_row = 0

    # Pending free swaps folded into the NEXT substantive commit action!
    pending_j_swaps: list[list[Any]] = []
    pending_h_swaps: list[list[Any]] = []
    pre_swap_obs: dict[str, Any] | None = None
    pre_swap_raw: list[list[Any]] | None = None
    pre_swap_free: int = 0
    pre_swap_phase: str | None = None

    for mv in tape:
        phase = g.phase.value
        ante = int(g.ante)
        if phase == "game_over" or is_win_state(phase, ante, bool(g.won)):
            break

        obs = public_obs(g.player_view(11))
        raw = raw_legal_actions(g)

        if phase == "blind_select" and (obs.get("game") or {}).get("blind_on_deck") == "Boss":
            pre_boss_jokers = capture_public_joker_keys(obs)

        # Accumulate free moves before next substantive commit action in the same phase
        if mv[0] in FREE_ACTION_KINDS:
            if pre_swap_obs is None or pre_swap_phase != phase:
                pre_swap_obs = obs
                pre_swap_raw = raw
                pre_swap_free = free_in_row
                pre_swap_phase = phase
                pending_j_swaps = []
                pending_h_swaps = []
            if mv[0] in ("SwapJokersLeft", "SwapJokersRight"):
                pending_j_swaps.append(mv)
            elif mv[0] in ("SwapHandLeft", "SwapHandRight"):
                pending_h_swaps.append(mv)
            elif mv[0] == "SortHand":
                # SortHand resets physical hand permutation; track commit state fresh if no swaps
                pre_swap_obs = None
                pending_j_swaps = []
                pending_h_swaps = []
            g.step(mv)
            free_in_row += 1
            continue

        # Substantive commit action: evaluate decision at the PRE-SWAP public state (folding j_swaps & h_swaps)
        use_obs = pre_swap_obs if (pre_swap_obs is not None and pre_swap_phase == phase) else obs
        use_raw = pre_swap_raw if (pre_swap_raw is not None and pre_swap_phase == phase and pre_swap_raw is not None) else raw
        use_free = pre_swap_free if (pre_swap_obs is not None and pre_swap_phase == phase) else free_in_row
        h_swaps = pending_h_swaps if (pre_swap_obs is not None and pre_swap_phase == phase) else []
        j_swaps = pending_j_swaps if (pre_swap_obs is not None and pre_swap_phase == phase) else []

        chosen = _logical_action(use_obs, h_swaps, mv)
        target_perm = _fold_joker_perm(len(use_obs.get("jokers") or ()), j_swaps)

        # Clear pending swap buffer
        pre_swap_obs = None
        pre_swap_raw = None
        pre_swap_phase = None
        pending_j_swaps = []
        pending_h_swaps = []

        pack = None
        bucket = None
        if phase == "selecting_hand":
            _, pack = build_combat_decision_v23(
                use_obs,
                use_raw,
                _W_SCORER,
                pre_boss_jokers=pre_boss_jokers,
                max_ante_cleared=max_ante_cleared,
                free_in_row=use_free,
                allow_lethal_bypass=False,
                force_include_action=chosen if chosen[0] not in ("PlayHand", "Discard") else None,
            )
            bucket = "play" if chosen[0] == "PlayHand" else ("disc" if chosen[0] == "Discard" else "ccons")
        elif phase in ("shop", "pack_opening"):
            _, pack = build_shop_decision_v23(
                use_obs,
                use_raw,
                pre_boss_jokers=pre_boss_jokers,
                max_ante_cleared=max_ante_cleared,
                free_in_row=use_free,
                force_include_action=None,
            )
            bucket = "shop"
        elif phase in ("blind_select", "round_eval"):
            _, pack = build_blind_select_decision_v23(
                use_obs,
                use_raw,
                pre_boss_jokers=pre_boss_jokers,
                max_ante_cleared=max_ante_cleared,
                free_in_row=use_free,
                force_include_action=None,
            )
            bucket = "bs"

        if pack is not None and bucket is not None:
            stats[f"{bucket}_tot"] += 1
            a_idx = _match_action_index(pack["actions"], chosen)
            if a_idx >= 0:
                stats[f"{bucket}_cov"] += 1
                plans = pack["p_plans"][a_idx]
                p_idx = -1
                if len(plans) > 1:
                    stats["p_tot"] += 1
                    if target_perm != tuple(range(len(use_obs.get("jokers") or ()))):
                        stats["p_non_id"] += 1
                    for pi, pl in enumerate(plans):
                        if pl.perm == target_perm:
                            p_idx = pi
                            break
                    if p_idx >= 0:
                        stats["p_cov"] += 1
                else:
                    p_idx = 0

                slim = _strip_feat(pack)
                p_num = slim.pop("p_feats")[a_idx]
                samples.append({
                    "feat": slim,
                    "p_num": p_num,
                    "a_label": int(a_idx),
                    "p_label": int(p_idx),  # -1 if multi-plan target perm not in plan set (mask p loss)
                    "phase": pack["phase"],
                })

        # Step real game with exact tape move
        pre_bod = str((obs.get("game") or {}).get("blind_on_deck") or "")
        g.step(mv)
        free_in_row = 0
        post = g.phase.value
        if phase == "selecting_hand" and post == "round_eval" and pre_bod == "Boss":
            max_ante_cleared = max(max_ante_cleared, min(8, ante))
        if is_win_state(post, int(g.ante), bool(g.won)):
            max_ante_cleared = 8

    if rec.get("final_state_hash") and g.state_hash() != rec["final_state_hash"]:
        raise ValueError(f"expert tape hash mismatch on seed {seed_str}")
    return samples, stats


def pretrain_v23_actor(
    tapes_gz: Path,
    out_ckpt: Path,
    *,
    extra_wins_paths: list[Path],
    device_str: str = "cuda:0",
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 5e-4,
    workers: int = 12,
    seed: int = 17,
    max_tapes: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with gzip.open(tapes_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            records.append(json.loads(line))
            if max_tapes is not None and len(records) >= max_tapes:
                break
    n_zenith = len(records)

    seen_seeds = {str(r["seed"]) for r in records}
    n_extra = 0
    for wp in extra_wins_paths:
        if not wp.is_file():
            continue
        with open(wp, "r", encoding="utf-8") as fh:
            for line in fh:
                if n_extra >= 300:
                    break
                r = json.loads(line)
                if r.get("is_curriculum") or r.get("is_restart"):
                    continue
                sd = str(r.get("seed") or "")
                if sd and sd not in seen_seeds and r.get("tape"):
                    seen_seeds.add(sd)
                    records.append({"seed": sd, "tape": r["tape"]})
                    n_extra += 1

    print(f"[v23-bc] extracting from {n_zenith} Zenith-3 + {n_extra} extra wins...", flush=True)
    rng = np.random.default_rng(seed)
    seeds = sorted({str(r["seed"]) for r in records})
    holdout = set(rng.permutation(seeds)[: max(1, len(seeds) // 10)])

    tr_s: list[dict[str, Any]] = []
    val_s: list[dict[str, Any]] = []
    tot_stats = {
        "play_tot": 0, "play_cov": 0,
        "disc_tot": 0, "disc_cov": 0,
        "ccons_tot": 0, "ccons_cov": 0,
        "shop_tot": 0, "shop_cov": 0,
        "bs_tot": 0, "bs_cov": 0,
        "p_tot": 0, "p_cov": 0, "p_non_id": 0,
    }
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_extract_worker) as ex:
        for rec, (samps, st) in zip(records, ex.map(_extract_one_tape_v23, records, chunksize=4)):
            for k, v in st.items():
                tot_stats[k] += v
            if str(rec["seed"]) in holdout:
                val_s.extend(samps)
            else:
                tr_s.extend(samps)

    cov_summary = {
        "play_cov": round(tot_stats["play_cov"] / max(1, tot_stats["play_tot"]), 5),
        "disc_cov": round(tot_stats["disc_cov"] / max(1, tot_stats["disc_tot"]), 5),
        "ccons_cov": round(tot_stats["ccons_cov"] / max(1, tot_stats["ccons_tot"]), 5),
        "shop_cov": round(tot_stats["shop_cov"] / max(1, tot_stats["shop_tot"]), 5),
        "bs_cov": round(tot_stats["bs_cov"] / max(1, tot_stats["bs_tot"]), 5),
        "p_cov": round(tot_stats["p_cov"] / max(1, tot_stats["p_tot"]), 5),
        "counts": tot_stats,
        "n_train": len(tr_s),
        "n_val": len(val_s),
    }
    print(f"[v23-bc] extraction done in {time.perf_counter()-t0:.1f}s: {json.dumps(cov_summary)}", flush=True)

    device = torch.device(device_str)
    torch.manual_seed(seed)
    actor = BalatroV23Actor().to(device)
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val_nll = float("inf")
    best_state = None
    best_metrics: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        actor.train()
        order = rng.permutation(len(tr_s))
        tr_a_loss = tr_p_loss = 0.0
        n_batches = 0
        for start in range(0, len(tr_s), batch_size):
            idxs = order[start : start + batch_size]
            sub = [tr_s[int(i)] for i in idxs]
            batch = collate_v23([x["feat"] for x in sub], device, p_nums_list=[x["p_num"] for x in sub])
            a_y = torch.tensor([x["a_label"] for x in sub], dtype=torch.long, device=device)
            p_y = torch.tensor([x["p_label"] for x in sub], dtype=torch.long, device=device)

            a_logits, cls_out, cand_emb = actor.forward_actions(batch)
            loss_a = F.cross_entropy(a_logits, a_y)

            # Conditional plan CE only where multi-plan (>1) AND valid expert plan label (>=0)
            p_valid = (batch["p_mask"].sum(dim=-1) > 1) & (p_y >= 0)
            if p_valid.any():
                chosen_emb = cand_emb.gather(1, a_y.view(-1, 1, 1).expand(-1, 1, cand_emb.shape[-1])).squeeze(1)
                p_logits = actor.score_plans(cls_out[p_valid], chosen_emb[p_valid], batch["p_num"][p_valid], batch["p_mask"][p_valid])
                loss_p = F.cross_entropy(p_logits, p_y[p_valid])
            else:
                loss_p = torch.zeros((), device=device)

            loss = loss_a + 0.5 * loss_p
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()

            tr_a_loss += float(loss_a.item())
            tr_p_loss += float(loss_p.item())
            n_batches += 1
        sched.step()

        # Validation: separate Top-1, Top-5, NLL by phase (shop vs combat) AND plan head
        actor.eval()
        val_stats = {
            "shop_n": 0, "shop_top1": 0, "shop_top5": 0, "shop_nll": 0.0,
            "comb_n": 0, "comb_top1": 0, "comb_top5": 0, "comb_nll": 0.0,
            "p_n": 0, "p_top1": 0, "p_nll": 0.0,
            "tot_n": 0, "tot_nll": 0.0,
        }
        with torch.no_grad():
            for start in range(0, len(val_s), batch_size):
                sub = val_s[start : start + batch_size]
                batch = collate_v23([x["feat"] for x in sub], device, p_nums_list=[x["p_num"] for x in sub])
                a_y = torch.tensor([x["a_label"] for x in sub], dtype=torch.long, device=device)
                p_y = torch.tensor([x["p_label"] for x in sub], dtype=torch.long, device=device)

                a_logits, cls_out, cand_emb = actor.forward_actions(batch)
                nll_vec = F.cross_entropy(a_logits, a_y, reduction="none")
                top1 = a_logits.argmax(dim=-1) == a_y
                k5 = min(5, a_logits.shape[1])
                top5 = (a_logits.topk(k5, dim=-1).indices == a_y.unsqueeze(-1)).any(dim=-1)

                for i, x in enumerate(sub):
                    nll_i = float(nll_vec[i].item())
                    t1_i = int(top1[i].item())
                    t5_i = int(top5[i].item())
                    val_stats["tot_n"] += 1
                    val_stats["tot_nll"] += nll_i
                    if x["phase"] == "combat":
                        val_stats["comb_n"] += 1
                        val_stats["comb_top1"] += t1_i
                        val_stats["comb_top5"] += t5_i
                        val_stats["comb_nll"] += nll_i
                    else:
                        val_stats["shop_n"] += 1
                        val_stats["shop_top1"] += t1_i
                        val_stats["shop_top5"] += t5_i
                        val_stats["shop_nll"] += nll_i

                p_valid = (batch["p_mask"].sum(dim=-1) > 1) & (p_y >= 0)
                if p_valid.any():
                    chosen_emb = cand_emb.gather(1, a_y.view(-1, 1, 1).expand(-1, 1, cand_emb.shape[-1])).squeeze(1)
                    p_logits = actor.score_plans(cls_out[p_valid], chosen_emb[p_valid], batch["p_num"][p_valid], batch["p_mask"][p_valid])
                    p_nll = F.cross_entropy(p_logits, p_y[p_valid], reduction="sum")
                    val_stats["p_n"] += int(p_valid.sum().item())
                    val_stats["p_top1"] += int((p_logits.argmax(dim=-1) == p_y[p_valid]).sum().item())
                    val_stats["p_nll"] += float(p_nll.item())

        v_nll = val_stats["tot_nll"] / max(1, val_stats["tot_n"])
        metrics = {
            "epoch": ep,
            "tr_a_loss": round(tr_a_loss / max(1, n_batches), 4),
            "tr_p_loss": round(tr_p_loss / max(1, n_batches), 4),
            "val_nll": round(v_nll, 4),
            "shop_top1": round(val_stats["shop_top1"] / max(1, val_stats["shop_n"]), 4),
            "shop_top5": round(val_stats["shop_top5"] / max(1, val_stats["shop_n"]), 4),
            "comb_top1": round(val_stats["comb_top1"] / max(1, val_stats["comb_n"]), 4),
            "comb_top5": round(val_stats["comb_top5"] / max(1, val_stats["comb_n"]), 4),
            "p_top1": round(val_stats["p_top1"] / max(1, val_stats["p_n"]), 4) if val_stats["p_n"] else 1.0,
            "p_n": val_stats["p_n"],
        }
        print(f"[v23-bc] ep={ep:02d}/{epochs} {json.dumps(metrics)}", flush=True)
        if v_nll < best_val_nll:
            best_val_nll = v_nll
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            best_metrics = metrics

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "v23_actor_bc",
        "actor_state": best_state,
        "coverage": cov_summary,
        "best_val": best_metrics,
        "n_zenith": n_zenith,
        "n_extra": n_extra,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    torch.save(payload, out_ckpt)
    print(f"[v23-bc] saved {out_ckpt} in {payload['elapsed_s']}s", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", type=Path, default=Path("data/blue-8/tapes.jsonl.gz"))
    ap.add_argument("--extra-wins", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-tapes", type=int, default=None)
    args = ap.parse_args()
    pretrain_v23_actor(
        args.tapes,
        args.out,
        extra_wins_paths=list(args.extra_wins),
        device_str=args.device,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        workers=args.workers,
        seed=args.seed,
        max_tapes=args.max_tapes,
    )


if __name__ == "__main__":
    main()
