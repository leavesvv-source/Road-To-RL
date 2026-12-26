#!/usr/bin/env python3
"""Stream-extract Balatro blue-8 PlayHand/Discard features and train TacticsNet BC."""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Ensure sibling import works whether launched as module or script
_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for _p in (str(_ROOT_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from stage2.tactics import CARD_DIM, GLOBAL_DIM, TacticsNet, extract_features
except ImportError:
    from tactics import CARD_DIM, GLOBAL_DIM, TacticsNet, extract_features


def extract_dataset(
    tapes_path: Path,
    splits_path: Path,
    out_npz: Path,
    obs_key: int = 17,
) -> dict[str, Any]:
    """Stream-replay train/val tapes locally via Jackdaw player_view and save compact NPZ."""
    from jackdaw.core.game import Game
    from jackdaw.engine.actions import decode_action

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(splits, dict) or not splits:
        raise ValueError("Invalid splits file")

    buckets: dict[str, dict[str, list[Any]]] = {}
    for sp in ("train", "val"):
        buckets[sp] = {
            "card_x": [],
            "card_ptr": [0],
            "glob_x": [],
            "joker_ids": [],
            "joker_ptr": [0],
            "boss_id": [],
            "can_disc": [],
            "act": [],
            "cnt": [],
            "sel_mask": [],
            "forced": [],
        }

    counts = {
        "train_runs": 0,
        "val_runs": 0,
        "skipped_imitation_test_runs": 0,
        "train_rows": 0,
        "val_rows": 0,
        "train_play": 0,
        "train_discard": 0,
        "val_play": 0,
        "val_discard": 0,
        "max_hand_len": 0,
    }

    t0 = time.time()
    opener = gzip.open if str(tapes_path).endswith(".gz") else open
    with opener(tapes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec.get("id")
            sp = splits.get(rid)
            if sp is None:
                raise ValueError(f"Run id {rid!r} missing from {splits_path}")
            if sp == "imitation_test":
                counts["skipped_imitation_test_runs"] += 1
                continue
            if sp not in ("train", "val"):
                raise ValueError(f"Unexpected split {sp!r}")
            if rec.get("back") != "b_blue" or rec.get("stake") != 8:
                raise ValueError(f"Expected b_blue stake 8, got {rec.get('back')}/{rec.get('stake')}")

            counts[f"{sp}_runs"] += 1
            b = buckets[sp]
            g = Game.new(rec["back"], rec["stake"], rec["seed"])

            for raw_act in rec["tape"]:
                kind = raw_act[0]
                if kind in ("PlayHand", "Discard"):
                    obs = g.player_view(obs_key)
                    if obs.get("phase") == "selecting_hand":
                        hand = obs.get("hand") or []
                        n = len(hand)
                        idxs = raw_act[1]
                        if n > 0 and isinstance(idxs, list) and 1 <= len(idxs) <= min(5, n):
                            cr = obs.get("current_round") or {}
                            can_disc = int(cr.get("discards_left") or 0) > 0
                            if kind == "Discard" and not can_disc:
                                can_disc = True  # trust recorded legal tape action
                            cf, gf, jids, bid = extract_features(obs, can_disc)

                            sel = np.zeros((n,), dtype=np.uint8)
                            for idx in idxs:
                                if 0 <= idx < n:
                                    sel[idx] = 1
                            frc = np.array([1 if c.get("forced") else 0 for c in hand], dtype=np.uint8)

                            b["card_x"].append(cf.astype(np.float16))
                            b["card_ptr"].append(b["card_ptr"][-1] + n)
                            b["glob_x"].append(gf)
                            b["joker_ids"].append(jids.astype(np.int16))
                            b["joker_ptr"].append(b["joker_ptr"][-1] + len(jids))
                            b["boss_id"].append(bid)
                            b["can_disc"].append(1 if can_disc else 0)
                            b["act"].append(0 if kind == "PlayHand" else 1)
                            b["cnt"].append(len(idxs))
                            b["sel_mask"].append(sel)
                            b["forced"].append(frc)

                            counts[f"{sp}_rows"] += 1
                            counts[f"{sp}_{'play' if kind == 'PlayHand' else 'discard'}"] += 1
                            if n > counts["max_hand_len"]:
                                counts["max_hand_len"] = n

                g.step(decode_action(raw_act))

            done_runs = counts["train_runs"] + counts["val_runs"]
            if done_runs % 100 == 0:
                print(
                    f"[extract] runs={done_runs}/450 train_rows={counts['train_rows']} "
                    f"val_rows={counts['val_rows']} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "meta_json": np.array(json.dumps({"counts": counts, "card_dim": CARD_DIM, "global_dim": GLOBAL_DIM})),
    }
    for sp, pref in (("train", "tr"), ("val", "va")):
        b = buckets[sp]
        arrays[f"{pref}_card_x"] = np.concatenate(b["card_x"], axis=0)
        arrays[f"{pref}_card_ptr"] = np.asarray(b["card_ptr"], dtype=np.int32)
        arrays[f"{pref}_glob_x"] = np.stack(b["glob_x"], axis=0).astype(np.float32)
        arrays[f"{pref}_joker_ids"] = np.concatenate(b["joker_ids"], axis=0)
        arrays[f"{pref}_joker_ptr"] = np.asarray(b["joker_ptr"], dtype=np.int32)
        arrays[f"{pref}_boss_id"] = np.asarray(b["boss_id"], dtype=np.int16)
        arrays[f"{pref}_can_disc"] = np.asarray(b["can_disc"], dtype=np.uint8)
        arrays[f"{pref}_act"] = np.asarray(b["act"], dtype=np.uint8)
        arrays[f"{pref}_cnt"] = np.asarray(b["cnt"], dtype=np.uint8)
        arrays[f"{pref}_sel_mask"] = np.concatenate(b["sel_mask"], axis=0)
        arrays[f"{pref}_forced"] = np.concatenate(b["forced"], axis=0)

    np.savez_compressed(out_npz, **arrays)
    counts["extract_seconds"] = round(time.time() - t0, 2)
    counts["npz_mb"] = round(out_npz.stat().st_size / (1024 * 1024), 2)
    print("[extract] done:", json.dumps(counts), flush=True)
    return counts


class CSRSplit:
    def __init__(self, npz: Any, pref: str) -> None:
        self.card_x = npz[f"{pref}_card_x"]        # float16 [C, CARD_DIM]
        self.card_ptr = npz[f"{pref}_card_ptr"]    # int32 [M+1]
        self.glob_x = npz[f"{pref}_glob_x"]        # float32 [M, GLOBAL_DIM]
        self.joker_ids = npz[f"{pref}_joker_ids"]  # int16 [J]
        self.joker_ptr = npz[f"{pref}_joker_ptr"]  # int32 [M+1]
        self.boss_id = npz[f"{pref}_boss_id"]      # int16 [M]
        self.can_disc = npz[f"{pref}_can_disc"]    # uint8 [M]
        self.act = npz[f"{pref}_act"]              # uint8 [M]
        self.cnt = npz[f"{pref}_cnt"]              # uint8 [M]
        self.sel_mask = npz[f"{pref}_sel_mask"]    # uint8 [C]
        self.forced = npz[f"{pref}_forced"]        # uint8 [C]
        self.n = int(len(self.act))

    def collate(self, idxs: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        bsz = len(idxs)
        c_starts = self.card_ptr[idxs]
        c_ends = self.card_ptr[idxs + 1]
        c_lens = c_ends - c_starts
        max_n = int(c_lens.max())

        j_starts = self.joker_ptr[idxs]
        j_ends = self.joker_ptr[idxs + 1]
        j_lens = j_ends - j_starts
        max_j = max(1, int(j_lens.max()))

        card_x = np.zeros((bsz, max_n, CARD_DIM), dtype=np.float32)
        card_mask = np.zeros((bsz, max_n), dtype=np.bool_)
        sel_mask = np.zeros((bsz, max_n), dtype=np.float32)
        forced = np.zeros((bsz, max_n), dtype=np.bool_)
        joker_ids = np.zeros((bsz, max_j), dtype=np.int64)

        for bi in range(bsz):
            cs, ce, cl = int(c_starts[bi]), int(c_ends[bi]), int(c_lens[bi])
            card_x[bi, :cl] = self.card_x[cs:ce]
            card_mask[bi, :cl] = True
            sel_mask[bi, :cl] = self.sel_mask[cs:ce]
            forced[bi, :cl] = self.forced[cs:ce].astype(np.bool_)

            js, je, jl = int(j_starts[bi]), int(j_ends[bi]), int(j_lens[bi])
            joker_ids[bi, :jl] = self.joker_ids[js:je]

        glob_x = self.glob_x[idxs]
        boss_id = self.boss_id[idxs].astype(np.int64)
        can_disc = self.can_disc[idxs].astype(np.bool_)
        act = self.act[idxs].astype(np.int64)
        cnt = self.cnt[idxs].astype(np.int64)

        return (
            torch.from_numpy(card_x).to(device, non_blocking=True),
            torch.from_numpy(card_mask).to(device, non_blocking=True),
            torch.from_numpy(glob_x).to(device, non_blocking=True),
            torch.from_numpy(joker_ids).to(device, non_blocking=True),
            torch.from_numpy(boss_id).to(device, non_blocking=True),
            torch.from_numpy(can_disc).to(device, non_blocking=True),
            torch.from_numpy(act).to(device, non_blocking=True),
            torch.from_numpy(cnt).to(device, non_blocking=True),
            torch.from_numpy(sel_mask).to(device, non_blocking=True),
            torch.from_numpy(forced).to(device, non_blocking=True),
        )


def compute_loss(
    act_logits: torch.Tensor,
    cnt_logits: torch.Tensor,
    card_logits: torch.Tensor,
    card_mask: torch.Tensor,
    y_act: torch.Tensor,
    y_cnt: torch.Tensor,
    y_sel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = y_act.size(0)
    ar = torch.arange(bsz, device=y_act.device)
    loss_act = F.cross_entropy(act_logits, y_act)
    cnt_sel = cnt_logits[ar, y_act]  # [B, 5]
    loss_cnt = F.cross_entropy(cnt_sel, y_cnt - 1)
    card_sel = card_logits[ar, :, y_act]  # [B, N]
    bce_per = F.binary_cross_entropy_with_logits(card_sel, y_sel, reduction="none") * card_mask.to(card_sel.dtype)
    loss_card = (bce_per.sum(dim=1) / card_mask.sum(dim=1).clamp(min=1).to(card_sel.dtype)).mean()
    total = loss_act + 0.8 * loss_cnt + 4.0 * loss_card
    return total, loss_act, loss_cnt, loss_card


@torch.no_grad()
def evaluate_split(
    model: TacticsNet,
    split: CSRSplit,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, Any]:
    model.eval()
    n = split.n
    tot_loss = tot_act_l = tot_cnt_l = tot_card_l = 0.0
    act_hit = cnt_hit = set_hit_cond = joint_hit = 0
    disc_elig = disc_elig_hit = 0
    play_n = play_set_hit = disc_n = disc_set_hit = 0
    card_tp = card_fp = card_fn = 0

    for start in range(0, n, batch_size):
        idxs = np.arange(start, min(n, start + batch_size), dtype=np.int64)
        card_x, card_m, glob_x, j_ids, b_id, can_d, y_act, y_cnt, y_sel, forced = split.collate(idxs, device)
        act_l, cnt_l, card_l = model(card_x, card_m, glob_x, j_ids, b_id, can_d)
        loss, la, lc, lcard = compute_loss(act_l, cnt_l, card_l, card_m, y_act, y_cnt, y_sel)
        bsz = len(idxs)
        tot_loss += float(loss.item()) * bsz
        tot_act_l += float(la.item()) * bsz
        tot_cnt_l += float(lc.item()) * bsz
        tot_card_l += float(lcard.item()) * bsz

        pred_act = act_l.argmax(dim=-1)  # [B]
        ar = torch.arange(bsz, device=device)

        # Predictions conditioned on TRUE action (diagnostics) and on PREDICTED action (joint)
        cnt_true_l = cnt_l[ar, y_act].cpu().numpy()
        card_true_l = card_l[ar, :, y_act].cpu().numpy()
        cnt_pred_l = cnt_l[ar, pred_act].cpu().numpy()
        card_pred_l = card_l[ar, :, pred_act].cpu().numpy()

        cm_np = card_m.cpu().numpy()
        ys_np = (y_sel.cpu().numpy() > 0.5)
        fr_np = forced.cpu().numpy()
        ya_np = y_act.cpu().numpy()
        pa_np = pred_act.cpu().numpy()
        yc_np = y_cnt.cpu().numpy()
        cd_np = can_d.cpu().numpy()

        for i in range(bsz):
            n_cards = int(cm_np[i].sum())
            f_idxs = [j for j in range(n_cards) if fr_np[i, j]]
            k_min = max(1, min(5, len(f_idxs)))
            k_max = min(5, n_cards)

            if pa_np[i] == ya_np[i]:
                act_hit += 1
            if cd_np[i]:
                disc_elig += 1
                if pa_np[i] == ya_np[i]:
                    disc_elig_hit += 1

            # Helper to pick top-k respecting forced cards
            def _pick(cl_vec: np.ndarray, sl_vec: np.ndarray) -> tuple[int, set[int]]:
                best_k = max(range(k_min, k_max + 1), key=lambda k: float(cl_vec[k - 1]))
                chosen = set(f_idxs[:best_k])
                rem = [j for j in range(n_cards) if j not in chosen]
                rem.sort(key=lambda j: float(sl_vec[j]), reverse=True)
                chosen.update(rem[: max(0, best_k - len(chosen))])
                return best_k, chosen

            true_set = {j for j in range(n_cards) if ys_np[i, j]}
            pk_true, pset_true = _pick(cnt_true_l[i], card_true_l[i])
            if pk_true == int(yc_np[i]):
                cnt_hit += 1
            exact_cond = (pset_true == true_set)
            if exact_cond:
                set_hit_cond += 1

            # F1 stats on conditional selection
            card_tp += len(pset_true & true_set)
            card_fp += len(pset_true - true_set)
            card_fn += len(true_set - pset_true)

            if ya_np[i] == 0:
                play_n += 1
                if exact_cond:
                    play_set_hit += 1
            else:
                disc_n += 1
                if exact_cond:
                    disc_set_hit += 1

            _, pset_pred = _pick(cnt_pred_l[i], card_pred_l[i])
            if pa_np[i] == ya_np[i] and pset_pred == true_set:
                joint_hit += 1

    f1 = (2.0 * card_tp) / max(1, 2 * card_tp + card_fp + card_fn)
    return {
        "n": n,
        "loss": tot_loss / max(1, n),
        "loss_act": tot_act_l / max(1, n),
        "loss_cnt": tot_cnt_l / max(1, n),
        "loss_card": tot_card_l / max(1, n),
        "act_acc": act_hit / max(1, n),
        "act_acc_when_can_discard": disc_elig_hit / max(1, disc_elig),
        "can_discard_n": disc_elig,
        "cnt_acc_given_act": cnt_hit / max(1, n),
        "set_acc_given_act": set_hit_cond / max(1, n),
        "play_set_acc": play_set_hit / max(1, play_n),
        "play_n": play_n,
        "discard_set_acc": disc_set_hit / max(1, disc_n),
        "discard_n": disc_n,
        "joint_exact_acc": joint_hit / max(1, n),
        "card_f1_given_act": f1,
    }


def train_model(
    npz_path: Path,
    out_ckpt: Path,
    out_metrics: Path,
    device_str: str = "cuda:0",
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-2,
    seed: int = 17,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    dropout: float = 0.15,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    npz = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    train_sp = CSRSplit(npz, "tr")
    val_sp = CSRSplit(npz, "va")

    model_cfg = {"d_model": d_model, "n_layers": n_layers, "n_heads": n_heads}
    model = TacticsNet(**model_cfg, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_ep = 0
    best_val: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.time()

    print(
        f"[train] device={device} params={n_params} train={train_sp.n} val={val_sp.n} "
        f"epochs={epochs} bs={batch_size} lr={lr} seed={seed}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = np.random.default_rng(seed + ep * 97).permutation(train_sp.n)
        tr_loss_sum = 0.0
        for start in range(0, train_sp.n, batch_size):
            idxs = order[start : start + batch_size]
            card_x, card_m, glob_x, j_ids, b_id, can_d, y_act, y_cnt, y_sel, _ = train_sp.collate(idxs, device)
            act_l, cnt_l, card_l = model(card_x, card_m, glob_x, j_ids, b_id, can_d)
            loss, _, _, _ = compute_loss(act_l, cnt_l, card_l, card_m, y_act, y_cnt, y_sel)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(idxs)
        sched.step()

        vm = evaluate_split(model, val_sp, device, batch_size=512)
        ep_sec = time.time() - ep_t0
        rec = {
            "epoch": ep,
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "train_loss": round(tr_loss_sum / max(1, train_sp.n), 5),
            "val_loss": round(vm["loss"], 5),
            "val_act_acc": round(vm["act_acc"], 4),
            "val_act_acc_can_disc": round(vm["act_acc_when_can_discard"], 4),
            "val_cnt_acc": round(vm["cnt_acc_given_act"], 4),
            "val_set_acc": round(vm["set_acc_given_act"], 4),
            "val_joint_acc": round(vm["joint_exact_acc"], 4),
            "val_card_f1": round(vm["card_f1_given_act"], 4),
            "sec": round(ep_sec, 2),
        }
        history.append(rec)
        print(f"[ep {ep:02d}] {json.dumps(rec)}", flush=True)

        if vm["loss"] < best_val_loss:
            best_val_loss = vm["loss"]
            best_ep = ep
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": best_ep,
                    "val_loss": best_val_loss,
                    "model_config": model_cfg,
                    "card_dim": CARD_DIM,
                    "global_dim": GLOBAL_DIM,
                    "model_state": best_state,
                    "seed": seed,
                },
                out_ckpt,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    best_train = evaluate_split(model, train_sp, device, batch_size=512)
    report = {
        "config": {
            "device": str(device),
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "model_config": model_cfg,
            "n_params": n_params,
            "train_seconds": round(time.time() - t0, 2),
        },
        "data_meta": meta,
        "checkpoint": str(out_ckpt),
        "best_epoch": best_ep,
        "best_train": best_train,
        "best_val": best_val,
        "history": history,
    }
    out_metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[train] best summary:", json.dumps({"best_epoch": best_ep, "best_val": best_val}, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--tapes", type=Path, default=Path("data/blue-8/tapes.jsonl.gz"))
    ap.add_argument("--splits", type=Path, default=Path("results/groups.json"))
    ap.add_argument("--npz", type=Path, default=Path("results/stage2/tactics_features.npz"))
    ap.add_argument("--ckpt", type=Path, default=Path("results/stage2/tactics.pt"))
    ap.add_argument("--metrics", type=Path, default=Path("results/stage2/tactics_metrics.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    if not args.extract and not args.train:
        args.extract = True
        args.train = True

    if args.extract:
        extract_dataset(args.tapes, args.splits, args.npz)
    if args.train:
        train_model(
            args.npz,
            args.ckpt,
            args.metrics,
            device_str=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
