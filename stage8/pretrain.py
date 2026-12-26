#!/usr/bin/env python3
"""Stage 8 Cold-Start Pretraining + Action Coverage Audit for v2_warm ONLY.

Replays Zenith-3 500 verified tapes (data/blue-8/tapes.jsonl.gz) + optional deduplicated Stage 7 wins.jsonl,
auditing exact V2 candidate coverage (shop, pack, combat, blind_select), and trains BalatroV2Net
with unified Cross-Entropy + Multi-Stage Value BCE/Huber on GPU (~2 min on A100).

Note: v2_scratch NEVER uses this script or its output weights!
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
from stage2.control import BACK, STAKE, FREE_ACTION_KINDS, is_win_state, raw_legal_actions
from stage7.combat import capture_public_joker_keys
from stage8.features import build_blind_select_decision, build_combat_decision, build_shop_decision
from stage8.hand_order import public_obs
from stage8.mechanics import follow_selection
from stage8.model import BalatroV2Net, NUM_AUX_MILESTONES, collate_v2
from stage8.rollout import _strip_feat, make_fast_scorer

_W_SCORER: Any = None


def _init_extract_worker() -> None:
    global _W_SCORER
    torch.set_num_threads(1)
    _W_SCORER = make_fast_scorer()


def _logical_action(obs: dict, swaps: list[list[Any]], mv: list[Any]) -> list[Any]:
    """Fold raw hand moves back into original indices without changing the replay."""
    if not swaps and mv[0] not in ("UseConsumable", "PickPackCard", "BuyAndUse"):
        return mv
    order = list(range(len(obs.get("hand") or ())))
    for op, i in swaps:
        j = i - 1 if op == "SwapHandLeft" else i + 1
        order[i], order[j] = order[j], order[i]
    if mv[0] in ("PlayHand", "Discard"):
        return [mv[0], sorted(order[t] for t in mv[1])]
    if mv[0] in ("UseConsumable", "PickPackCard", "BuyAndUse") and len(mv) > 2 and mv[2]:
        card, _ = bc_pilot.resolve_card(obs, mv)
        # Death follows physical order even when the tape lists targets in reverse.
        if bc_pilot.card_key(card) == "c_death":
            left, right = sorted(mv[2])
            return ["DirectedDeath", mv[1], order[left], order[right], mv[0]]
        return [mv[0], mv[1], sorted(order[t] for t in mv[2])]
    return mv


def _teacher_path(obs, pack, chosen, free):
    """Use inference menus exactly. Never insert a private 'expert' candidate."""
    if chosen[0] in ("SwapJokersLeft", "SwapJokersRight"):
        j = chosen[1] - int(chosen[0] == "SwapJokersLeft")
        order = list(range(len(obs["jokers"])))
        order[j], order[j+1] = order[j+1], order[j]
        chosen = ["ReorderJokers",order]
    path = []
    while pack is not None:
        actions = pack["actions"]
        if chosen in actions:
            return path + [(pack,actions.index(chosen))]
        if chosen[0] == "DirectedDeath":
            kind, idx, targets = chosen[4], chosen[1], chosen[2:4]
        elif chosen[0] in ("PlayHand","Discard"):
            kind, idx, targets = chosen[0], None, chosen[1]
        elif chosen[0] in ("PickPackCard","UseConsumable","BuyAndUse"):
            kind, idx, targets = chosen
        elif chosen[0] in ("SwapHandLeft","SwapHandRight","SortHand"):
            kind, idx, targets = "ArrangeHand", None, []
        else:
            return []
        for i, a in enumerate(actions):
            if ((a[0] == "ChooseCards" and a[1][0] == kind and (idx is None or a[1][1] == idx))
                    or (a[0] == "Extend" and targets and list(a[2]) == targets[:len(a[2])])
                    or a[0] == kind == "ArrangeHand"):
                path.append((pack,i))
                pack = follow_selection(pack,obs,a,free)
                break
        else:
            return []
    return []


def _extract_one_tape(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seed_str = str(rec["seed"])
    tape = rec.get("tape") or []
    stats = {"shop_tot": 0, "shop_cov": 0, "combat_tot": 0, "combat_cov": 0, "blind_tot": 0, "blind_cov": 0, "cash_tot": 0, "cash_cov": 0, "skip_tot": 0}
    if not tape:
        return [], stats

    g = Game.new(BACK, STAKE, seed_str)
    samples: list[dict[str, Any]] = []
    blind_powers: dict[int, float] = {}
    pre_boss_jokers: list[str] = []
    blinds_beaten = 0
    shop_visit_steps = 0
    reordered_this_shop = False
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()
    reordered_this_hand = False
    cons_used_this_hand = 0

    free_in_row = 0
    for mv in tape:
        phase = g.phase.value
        ante = int(g.ante)
        if phase == "game_over" or is_win_state(phase,ante,bool(g.won)):
            break
        obs = public_obs(g.player_view(11))
        raw = raw_legal_actions(g)
        chosen = _logical_action(obs,[],mv)
        if phase in ("blind_select","round_eval"):
            bucket = "blind" if phase=="blind_select" else "cash"
            if phase == "blind_select" and obs["game"].get("blind_on_deck") == "Boss":
                pre_boss_jokers = capture_public_joker_keys(obs)
            _, pack = build_blind_select_decision(obs,raw,pre_boss_jokers=pre_boss_jokers,
                                                   free_in_row=free_in_row)
            stats["skip_tot"] += int(mv[0] == "SkipBlind")
        elif phase == "selecting_hand":
            bucket = "combat"
            _,pack = build_combat_decision(
                obs,raw,raw,_W_SCORER,reordered_this_hand=reordered_this_hand,
                cons_used_this_hand=cons_used_this_hand,pre_boss_jokers=pre_boss_jokers,
                free_in_row=free_in_row)
        else:
            bucket = "shop"
            pack = build_shop_decision(
                obs,raw,bought_keys=bought_keys,sold_keys=sold_keys,
                shop_visit_steps=shop_visit_steps,reordered_this_shop=reordered_this_shop,
                pre_boss_jokers=pre_boss_jokers,free_in_row=free_in_row)
        if pack is not None:
            path = _teacher_path(obs,pack,chosen,free_in_row)
            stats[bucket+"_tot"] += 1
            stats[bucket+"_cov"] += bool(path)
            for page,idx in path:
                samples.append({"feat":_strip_feat(page),"label":idx,"ante":ante,
                                "blinds_before":blinds_beaten,"phase":page["phase"]})
        g.step(mv)
        free_in_row = free_in_row+1 if mv[0] in FREE_ACTION_KINDS else 0
        post = g.phase.value
        if phase == "selecting_hand":
            if mv[0].startswith("SwapJokers"):
                reordered_this_hand = True
            elif mv[0] in ("PlayHand","Discard"):
                reordered_this_hand = False
                cons_used_this_hand = 0
            elif mv[0] == "UseConsumable":
                cons_used_this_hand += 1
            if post in ("round_eval","game_over"):
                blind_powers[blinds_beaten] = float(g.chips)/max(1.,float(obs["blind"]["chips"]))
                blinds_beaten += int(post == "round_eval")
        if phase in ("shop","pack_opening"):
            shop_visit_steps += 1
            reordered_this_shop |= mv[0].startswith("SwapJokers")
            if post not in ("shop","pack_opening"):
                shop_visit_steps = 0
                reordered_this_shop = False
    if rec.get("final_state_hash") and g.state_hash() != rec["final_state_hash"]:
        raise ValueError("expert tape hash mismatch")

    final_ante = int(g.ante)
    won = is_win_state(g.phase.value, final_ante, bool(g.won))
    for s in samples:
        y = np.zeros(NUM_AUX_MILESTONES, dtype=np.float32)
        m = np.ones(NUM_AUX_MILESTONES, dtype=np.float32)
        y[0] = 1.0 if blinds_beaten > s["blinds_before"] else 0.0
        y[1] = 1.0 if (final_ante > s["ante"] or won) else 0.0
        for idx_a, ta in enumerate((5, 6, 7, 8), start=2):
            if s["ante"] >= ta:
                m[idx_a] = 0.0
            else:
                y[idx_a] = 1.0 if final_ante >= ta else 0.0
        y[6] = 1.0 if won else 0.0
        s["aux_y"] = y
        s["aux_m"] = m
        if s["blinds_before"] in blind_powers:
            s["pow_y"] = float(min(2.0, math.log1p(max(0.0, blind_powers[s["blinds_before"]]))))
            s["pow_m"] = 1.0
        else:
            s["pow_y"] = 0.0
            s["pow_m"] = 0.0
        # Discounted terminal outcome proxy for initial V_scalar warm-start
        s["v_y"] = float(0.05 * max(0, blinds_beaten - s["blinds_before"]) + (1.0 if won else 0.0))
    return samples, stats


def pretrain_v2(
    tapes_gz: Path,
    out_ckpt: Path,
    *,
    extra_wins_paths: list[Path],
    device_str: str = "cuda:0",
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 5e-4,
    workers: int = 12,
    seed: int = 17,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with gzip.open(tapes_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            records.append(json.loads(line))
    n_zenith = len(records)

    # Optionally mix deduplicated normal-A1 Stage 7 winning trajectories (capped at 300 for balance)
    seen_seeds = {str(r["seed"]) for r in records}
    n_s7_wins = 0
    for wp in extra_wins_paths:
        if not wp.is_file():
            continue
        with open(wp, "r", encoding="utf-8") as fh:
            for line in fh:
                if n_s7_wins >= 300:
                    break
                r = json.loads(line)
                if r.get("is_curriculum"):
                    continue
                sd = str(r.get("seed") or "")
                if sd and sd not in seen_seeds and r.get("tape"):
                    seen_seeds.add(sd)
                    records.append({"seed": sd, "tape": r["tape"]})
                    n_s7_wins += 1

    print(f"[v2-pretrain] extracting from {n_zenith} Zenith-3 tapes + {n_s7_wins} S7 normal-A1 wins...", flush=True)
    ctx = mp.get_context("spawn")
    # Keep all branches of each game on the same side of validation.
    rng = np.random.default_rng(seed)
    seeds = sorted({r["seed"] for r in records})
    if len(seeds) < 2:
        raise ValueError("pretraining validation requires two distinct games")
    holdout = set(rng.permutation(seeds)[:max(1,len(seeds)//10)])
    tr_s, val_s = [], []
    tot_stats = {"shop_tot": 0, "shop_cov": 0, "combat_tot": 0, "combat_cov": 0, "blind_tot": 0, "blind_cov": 0, "cash_tot": 0, "cash_cov": 0, "skip_tot": 0}
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_extract_worker) as ex:
        for rec,(samps, st) in zip(records,ex.map(_extract_one_tape, records, chunksize=4)):
            (val_s if rec["seed"] in holdout else tr_s).extend(samps)
            for k in tot_stats:
                tot_stats[k] += st[k]

    cov_report = {
        "zenith_tapes": n_zenith,
        "s7_a1_wins": n_s7_wins,
        "total_samples": len(tr_s)+len(val_s),
        "validation_games": len(holdout),
        "cash_coverage": round(tot_stats["cash_cov"]/max(1,tot_stats["cash_tot"]),4),
        "shop_coverage": round(tot_stats["shop_cov"] / max(1, tot_stats["shop_tot"]), 4),
        "combat_coverage": round(tot_stats["combat_cov"] / max(1, tot_stats["combat_tot"]), 4),
        "blind_coverage": round(tot_stats["blind_cov"] / max(1, tot_stats["blind_tot"]), 4),
        "skip_rate_in_expert": round(tot_stats["skip_tot"] / max(1, tot_stats["blind_tot"]), 4),
        "raw_counts": tot_stats,
    }
    print(f"[v2-pretrain] ACTION COVERAGE AUDIT: {json.dumps(cov_report)}", flush=True)

    torch.manual_seed(seed)
    device = torch.device(device_str)
    model = BalatroV2Net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_val_acc = -1.0
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_s))
        tr_loss = tr_acc = tr_n = 0.0
        for st_i in range(0, len(tr_s), batch_size):
            idxs = order[st_i : st_i + batch_size]
            chunk = [tr_s[int(i)] for i in idxs]
            batch = collate_v2([c["feat"] for c in chunk], device)
            y_act = torch.tensor([c["label"] for c in chunk], dtype=torch.long, device=device)
            y_aux = torch.as_tensor(np.stack([c["aux_y"] for c in chunk]), device=device)
            m_aux = torch.as_tensor(np.stack([c["aux_m"] for c in chunk]), device=device)
            y_pow = torch.tensor([c["pow_y"] for c in chunk], dtype=torch.float32, device=device)
            m_pow = torch.tensor([c["pow_m"] for c in chunk], dtype=torch.float32, device=device)
            y_val = torch.tensor([c["v_y"] for c in chunk], dtype=torch.float32, device=device)

            logits, v_sc, v_ms, v_pw = model(batch)
            ce = F.cross_entropy(logits, y_act)
            bce = (F.binary_cross_entropy_with_logits(v_ms, y_aux, reduction="none") * m_aux).sum() / m_aux.sum().clamp(min=1.0)
            pwl = (F.smooth_l1_loss(v_pw, y_pow, reduction="none") * m_pow).sum() / m_pow.sum().clamp(min=1.0)
            vl = F.smooth_l1_loss(v_sc, y_val)
            loss = ce + 0.3 * bce + 0.1 * pwl + 0.2 * vl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_loss += float(ce.item()) * len(chunk)
            tr_acc += float((logits.argmax(dim=-1) == y_act).sum().item())
            tr_n += len(chunk)
        sched.step()

        model.eval()
        v_shop_ok = v_shop_n = v_comb_ok = v_comb_n = total_ok = 0
        with torch.no_grad():
            for st_i in range(0, len(val_s), batch_size):
                chunk = val_s[st_i : st_i + batch_size]
                batch = collate_v2([c["feat"] for c in chunk], device)
                y_act = torch.tensor([c["label"] for c in chunk], dtype=torch.long, device=device)
                logits, _, _, _ = model(batch)
                preds = logits.argmax(dim=-1).cpu().numpy()
                for c, pr in zip(chunk, preds):
                    ok = int(pr == c["label"])
                    total_ok += ok
                    if c["phase"] == "shop":
                        v_shop_ok += ok; v_shop_n += 1
                    elif c["phase"] == "combat":
                        v_comb_ok += ok; v_comb_n += 1
        val_all = total_ok / max(1,len(val_s))
        print(
            f"[v2-pretrain] ep={ep}/{epochs} tr_ce={tr_loss/tr_n:.3f} tr_acc={tr_acc/tr_n:.3f} "
            f"val_shop={v_shop_ok/max(1,v_shop_n):.3f} val_combat={v_comb_ok/max(1,v_comb_n):.3f}",
            flush=True,
        )
        if val_all >= best_val_acc:
            best_val_acc = val_all
            best_shop, best_combat = v_shop_ok/max(1,v_shop_n), v_comb_ok/max(1,v_comb_n)
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "coverage_audit": cov_report,
        "best_val_acc": round(best_val_acc, 4),
        "val_shop_acc": round(best_shop, 4),
        "val_combat_acc": round(best_combat, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    torch.save({"model_state": best_sd, "meta": meta}, out_ckpt)
    (out_ckpt.parent / "pretrain_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[v2-pretrain] saved {out_ckpt} ({meta['n_params']} params, {meta['elapsed_s']}s)", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 8 V2 cold-start pretraining + coverage audit")
    ap.add_argument("--tapes", type=Path, default=Path("data/blue-8/tapes.jsonl.gz"))
    ap.add_argument("--out", type=Path, default=Path("results/stage8_v22/v2_warm_init.pt"))
    ap.add_argument("--extra-wins", type=Path, nargs="*", default=[])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=12)
    ns = ap.parse_args()
    pretrain_v2(
        ns.tapes, ns.out, extra_wins_paths=list(ns.extra_wins),
        device_str=ns.device, epochs=ns.epochs, batch_size=ns.batch, lr=ns.lr, workers=ns.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
