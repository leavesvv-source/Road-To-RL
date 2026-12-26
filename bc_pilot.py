#!/usr/bin/env python3
"""Offline behavior cloning pilot for Balatro Blue Deck Gold Stake shop/pack."""
from __future__ import annotations

import argparse, gzip, hashlib, json, random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

KIND_BUCKETS, KEY_BUCKETS, PACK_BUCKETS = 64, 512, 16
STATE_DIM, CAND_DIM = 20, 17
VALID_SPLITS, VALID_PHASES = {"train", "val", "imitation_test"}, {"shop", "pack_opening"}
ABSTRACT_TRUNC = {"PickPackCard", "BuyAndUse", "UseConsumable"}
SHOP_AREA = {"BuyCard": "jokers", "BuyAndUse": "jokers", "RedeemVoucher": "vouchers", "OpenBooster": "boosters"}
OWNED_AREA = {"UseConsumable": "consumables", "SwapJokersLeft": "jokers", "SwapJokersRight": "jokers", "SwapHandLeft": "hand", "SwapHandRight": "hand"}

def hbucket(tag: str, val: str, mod: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{tag}:{val}".encode(), digest_size=8).digest(), "little") % mod

def canon_action(act: list[Any]) -> tuple[Any, ...]:
    if act and act[0] in ABSTRACT_TRUNC and len(act) >= 2:
        return (act[0], act[1])
    return tuple(tuple(x) if isinstance(x, list) else x for x in act)

def dedup_legal(legal: list[Any], label: int) -> tuple[list[list[Any]], int, int]:
    if not isinstance(legal, list) or not legal:
        raise ValueError("legal must be a non-empty list")
    if isinstance(label, bool) or not isinstance(label, int) or not (0 <= label < len(legal)):
        raise ValueError(f"invalid label {label!r} for len(legal)={len(legal)}")
    target_key = canon_action(legal[label])
    seen: dict[tuple[Any, ...], int] = {}
    out: list[list[Any]] = []
    for act in legal:
        k = canon_action(act)
        if k not in seen:
            seen[k] = len(out); out.append(list(k))
    return out, seen[target_key], len(legal) - len(out)

def _at(seq: Any, idx: Any) -> dict[str, Any] | None:
    return seq[idx] if isinstance(seq, list) and isinstance(idx, int) and 0 <= idx < len(seq) else None

def resolve_card(obs: dict[str, Any], act: list[Any]) -> tuple[dict[str, Any] | None, float]:
    kind, idx = act[0], (act[1] if len(act) > 1 else None)
    if kind in SHOP_AREA:
        c = _at((obs.get("shop") or {}).get(SHOP_AREA[kind]), idx)
        return c, float(c.get("cost", 0)) if c else 0.0
    if kind == "PickPackCard":
        return _at((obs.get("pack") or {}).get("cards"), idx), 0.0
    if kind == "SellCard" and len(act) >= 3 and act[1] in ("jokers", "consumables"):
        return _at(obs.get(act[1]), act[2]), 0.0
    if kind in OWNED_AREA:
        return _at(obs.get(OWNED_AREA[kind]), idx), 0.0
    if kind == "Reroll":
        cr = obs.get("current_round") or {}
        return None, 0.0 if (cr.get("free_rerolls") or 0) > 0 else float(cr.get("reroll_cost", 5))
    return None, 0.0

def card_key(c: dict[str, Any] | None) -> str:
    if not c: return "__none__"
    if c.get("face_down"): return "__face_down__"
    k = str(c.get("key") or "__unknown__")
    return f"{k}:{c['front']}" if c.get("front") else k

def featurize(row: dict[str, Any]) -> tuple[tuple[Any, ...], int]:
    phase, obs = row.get("phase"), row["observation"]
    if phase not in VALID_PHASES:
        raise ValueError(f"invalid phase: {phase!r}")
    run = obs.get("run") or {}
    if run.get("back") != "b_blue" or run.get("stake") != 8:
        raise ValueError(f"Blue Deck Gold Stake ONLY, got back={run.get('back')!r} stake={run.get('stake')!r}")
    legal, label, dropped = dedup_legal(row["legal"], row["label"])
    g, cr, shop, pack = obs.get("game") or {}, obs.get("current_round") or {}, obs.get("shop") or {}, obs.get("pack") or {}
    jokers, cons = obs.get("jokers") or [], obs.get("consumables") or []
    dollars, j_slots, c_slots = float(g.get("dollars", 0)), float(g.get("joker_slots", 5)), float(g.get("consumable_slots", 2))
    st_cnt = lambda k: sum(1 for j in jokers if (j.get("stickers") or {}).get(k))
    s_num = np.array([
        float(phase == "pack_opening"), dollars / 20.0, float(g.get("ante", 1)) / 8.0, float(g.get("round", 1)) / 24.0,
        len(jokers) / 5.0, j_slots / 5.0, (j_slots - len(jokers)) / 5.0, len(cons) / 2.0, c_slots / 2.0,
        float(cr.get("reroll_cost", 5)) / 10.0, float((cr.get("free_rerolls") or 0) > 0), len(shop.get("jokers") or []) / 4.0,
        len(shop.get("boosters") or []) / 2.0, len(shop.get("vouchers") or []) / 2.0, float(pack.get("choices_remaining", 0)) / 2.0,
        st_cnt("eternal") / 5.0, st_cnt("perishable") / 5.0, st_cnt("rental") / 5.0,
        sum(1 for j in jokers if j.get("edition")) / 5.0, sum(float(j.get("sell_cost", 0)) for j in jokers) / 20.0,
    ], dtype=np.float32)
    pack_id = hbucket("pack", str(pack.get("kind") or "none"), PACK_BUCKETS)
    owned = np.array([1 + hbucket("key", card_key(j), KEY_BUCKETS) for j in jokers] or [0], dtype=np.int64)
    c_num = np.zeros((len(legal), CAND_DIM), dtype=np.float32)
    c_kind, c_key, kinds = np.zeros(len(legal), dtype=np.int64), np.zeros(len(legal), dtype=np.int64), []
    for i, act in enumerate(legal):
        kstr = str(act[0]); kinds.append(kstr); c_kind[i] = hbucket("kind", kstr, KIND_BUCKETS)
        c, price = resolve_card(obs, act)
        ck = card_key(c)
        c_key[i] = 0 if ck == "__none__" else 1 + hbucket("key", ck, KEY_BUCKETS)
        st, ed = ((c.get("stickers") or {}) if c else {}), (str(c.get("edition") or "").lower() if c else "")
        pt = st.get("perish_tally")
        idx = float(act[-1]) / 10.0 if len(act) > 1 and isinstance(act[-1], int) else -0.1
        c_num[i] = [
            price / 10.0, (float(c.get("sell_cost", 0)) if c else 0.0) / 10.0, float(price <= dollars), (dollars - price) / 20.0,
            idx, float(c is not None), float(bool(st.get("eternal"))), float(bool(st.get("perishable"))),
            float(pt) / 5.0 if isinstance(pt, (int, float)) else 0.0, float(bool(st.get("rental"))), float(bool(st.get("pinned"))),
            float(bool(c and c.get("debuff"))), float(ed == "foil"), float(ed == "holo"), float(ed == "polychrome"),
            float(ed == "negative"), float(bool(c and c.get("seal"))),
        ]
    return (s_num, pack_id, owned, c_num, c_kind, c_key, label, phase, kinds), dropped

def load_data(data_path: Path, splits_path: Path) -> tuple[list[Any], list[Any], dict[str, int]]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(splits, dict) or not splits or not set(splits.values()) <= VALID_SPLITS:
        raise ValueError("splits must be a non-empty JSON dict mapping run_id to train/val/imitation_test")
    train, val, seen_runs, skipped_test, dropped_total = [], [], {"train": set(), "val": set()}, 0, 0
    opener = gzip.open if str(data_path).endswith(".gz") else open
    with opener(data_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip(): continue
            row = json.loads(line)
            rid = row.get("run_id"); sp = splits.get(rid)
            if sp is None: raise ValueError(f"run_id {rid!r} missing from splits")
            if sp == "imitation_test": skipped_test += 1; continue
            ex, dropped = featurize(row)
            dropped_total += dropped; seen_runs[sp].add(rid)
            (train if sp == "train" else val).append(ex)
    if not train or not val:
        raise ValueError(f"empty split after filtering: train={len(train)}, val={len(val)}")
    return train, val, {
        "train_rows": len(train), "val_rows": len(val), "skipped_imitation_test_rows": skipped_test,
        "train_runs": len(seen_runs["train"]), "val_runs": len(seen_runs["val"]),
        "imitation_test_runs_in_splits": sum(1 for v in splits.values() if v == "imitation_test"),
        "dedup_options_dropped": dropped_total,
    }

class CandidateScorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kind_emb, self.pack_emb = nn.Embedding(KIND_BUCKETS, 16), nn.Embedding(PACK_BUCKETS, 8)
        self.key_emb = nn.Embedding(KEY_BUCKETS + 1, 32, padding_idx=0)
        in_dim = STATE_DIM + 8 + 32 + CAND_DIM + 16 + 32
        self.mlp = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, s_num, p_id, o_ids, c_num, c_kind, c_key, mask):
        o_cnt = (o_ids != 0).sum(dim=1, keepdim=True).clamp(min=1)
        s = torch.cat([s_num, self.pack_emb(p_id), self.key_emb(o_ids).sum(dim=1) / o_cnt], dim=-1)
        c = torch.cat([c_num, self.kind_emb(c_kind), self.key_emb(c_key)], dim=-1)
        return self.mlp(torch.cat([s.unsqueeze(1).expand(-1, c.size(1), -1), c], dim=-1)).squeeze(-1).masked_fill(~mask, -1e9)

def collate(batch: list[Any], device: torch.device):
    bsz, max_o, max_l = len(batch), max(len(x[2]) for x in batch), max(len(x[4]) for x in batch)
    o_ids, mask = np.zeros((bsz, max_o), np.int64), np.zeros((bsz, max_l), np.bool_)
    c_num, c_kind, c_key = np.zeros((bsz, max_l, CAND_DIM), np.float32), np.zeros((bsz, max_l), np.int64), np.zeros((bsz, max_l), np.int64)
    for i, x in enumerate(batch):
        n = len(x[4])
        o_ids[i, :len(x[2])], c_num[i, :n], c_kind[i, :n], c_key[i, :n], mask[i, :n] = x[2], x[3], x[4], x[5], True
    arrs = (np.stack([x[0] for x in batch]), np.array([x[1] for x in batch], np.int64), o_ids, c_num, c_kind, c_key, mask, np.array([x[6] for x in batch], np.int64))
    return tuple(torch.as_tensor(a, device=device) for a in arrs)

def summarize(rows: list[Any], preds: list[int], nll_sum: float | None = None) -> dict[str, Any]:
    hits = [int(p == r[6]) for r, p in zip(rows, preds)]
    acc = lambda hs: (sum(hs) / len(hs)) if hs else None
    per_phase = {ph: {"n": len(h := [x for r, x in zip(rows, hits) if r[7] == ph]), "top1": acc(h)} for ph in ("shop", "pack_opening")}
    nnr = [x for r, x in zip(rows, hits) if r[8][r[6]] != "NextRound"]
    out: dict[str, Any] = {"n": len(rows), "top1": acc(hits), "per_phase": per_phase, "non_next_round": {"n": len(nnr), "top1": acc(nnr)}}
    if nll_sum is not None: out["nll"] = (nll_sum / len(rows)) if rows else None
    return out

@torch.no_grad()
def evaluate_bc(model: nn.Module, rows: list[Any], device: torch.device, bsz: int) -> dict[str, Any]:
    model.eval()
    preds, nll_sum = [], 0.0
    for i in range(0, len(rows), bsz):
        *inp, y = collate(rows[i:i + bsz], device)
        logits = model(*inp)
        nll_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
        preds.extend(logits.argmax(dim=-1).tolist())
    return summarize(rows, preds, nll_sum)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--batch-size", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    if args.epochs < 1: raise ValueError("--epochs must be >= 1")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device); args.out.mkdir(parents=True, exist_ok=True)
    train, val, counts = load_data(args.data, args.splits)
    kind_freq = Counter(r[8][r[6]] for r in train)
    freq_pred = lambda rows: [max(range(len(r[8])), key=lambda i: kind_freq.get(r[8][i], 0)) for r in rows]
    base = {"train_kind_counts": dict(kind_freq), "train": summarize(train, freq_pred(train)), "val": summarize(val, freq_pred(val))}
    model = CandidateScorer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_nll, best_ep, best_val, best_state, history = float("inf"), 0, {}, None, []
    ckpt_path, metrics_path = args.out / f"bc_pilot_seed{args.seed}_best.pt", args.out / "metrics.json"
    for ep in range(1, args.epochs + 1):
        model.train(); order = np.random.default_rng(args.seed + ep).permutation(len(train)); tr_loss = 0.0
        for i in range(0, len(order), args.batch_size):
            batch = [train[j] for j in order[i:i + args.batch_size]]
            *inp, y = collate(batch, device)
            loss = F.cross_entropy(model(*inp), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += float(loss.item()) * len(batch)
        vm = evaluate_bc(model, val, device, args.batch_size)
        history.append({"epoch": ep, "train_nll": tr_loss / len(train), "val_nll": vm["nll"], "val_top1": vm["top1"], "val_non_next_round_top1": vm["non_next_round"]["top1"]})
        if vm["nll"] < best_nll:
            best_nll, best_ep, best_val = vm["nll"], ep, vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"epoch": ep, "val_nll": best_nll, "model_state": best_state, "args": {k: str(v) for k, v in vars(args).items()}}, ckpt_path)
    model.load_state_dict(best_state)
    best_train = evaluate_bc(model, train, device, args.batch_size)
    report = {"config": {k: str(v) for k, v in vars(args).items()}, "checkpoint": str(ckpt_path), "counts": counts, "baseline_freq": base, "bc_best": {"epoch": best_ep, "train": best_train, "val": best_val}, "history": history}
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(ckpt_path), "metrics": str(metrics_path), "counts": counts, "val_baseline": base["val"], "val_bc_best": best_val}, indent=2))

if __name__ == "__main__":
    main()
