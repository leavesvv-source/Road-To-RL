#!/usr/bin/env python3
"""Stage 7 Unified Clipped PPO Trainer (2x2 Ablation: S7-A/B/C/D):
- S7-A (s7a_base): Normal A1 start, frozen combat, shop continued from S6-C@2M
- S7-B (s7b_curr): Midgame StateBank curriculum (40/10/15/15/10/10), frozen combat
- S7-C (s7c_full): StateBank curriculum + A6+ Residual Combat Enhancement (frozen TacticsNet + zero-init 128->64->1 head)
- S7-D (s7d_combat): Normal A1 start + A6+ Residual Combat Enhancement

Unattended overnight resilience:
- Isolates illegal-action single games (dumps repro JSON to out/errors/, never poisons PPO batch)
- Auto-respawns crashed rollout workers
- Auto-rolls back once on NaN/Inf loss or grad
- Saves winning trajectories to Success Replay Buffer (out/wins.jsonl)
- Atomic 50k checkpoints with full optimizer, RNG, seed_cursor, bank_cursor
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
import pickle
import random
import secrets
import sys
import time
import traceback
from typing import Any, Sequence
import uuid

import numpy as np
import torch
import torch.nn.functional as F
from jackdaw.core.game import Game

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import bc_pilot
from stage2.control import (
    BACK,
    DEFAULT_MAX_FREE_MOVES,
    DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    DEFAULT_MAX_STEPS,
    ENGINE_VERSION,
    FREE_ACTION_KINDS,
    STAKE,
    TAPE_FORMAT,
    TRACK,
    _ACTION_VERSION,
    _validate_hand_move,
    enumerate_hand_legal,
    filter_shop_legal,
    is_win_state,
    raw_legal_actions,
    verify_tape,
)
from stage2.ppo import WIN_REWARD, compute_episode_gae, masked_categorical_stats
from stage3.rollout import _partition_jobs, _plan_wave_games
from stage3.train import (
    _atomic_torch_save,
    _to_cpu_clone,
    capture_rng_state,
    resolve_resume_path,
    restore_rng_state,
    set_deterministic,
)
from stage5.actions import (
    expand_stage5_shop_actions,
    extract_extra_action_features,
    featurize_stage5_shop,
    perm_to_swaps,
)
from stage5.env import make_frozen_tactics
from stage6.model import collate_s6
from stage6.train import progressive_blind_reward
from stage7 import ARM_SPECS, VALID_ARMS, make_disjoint_seeds
from stage7.combat import build_stage7_combat_candidates, capture_public_joker_keys
from stage7.model import Stage7Agent, collate_combat_s7

DEFAULT_S6_CKPT = Path("results/stage6/s6c_prog/policy_2000000.pt")
DEFAULT_STATEBANK = Path("results/stage7/statebank/train_bank.json.gz")

TARGET_CURR_WEIGHTS: dict[str, float] = {
    "A1": 0.40,
    "A4": 0.10,
    "A5": 0.15,
    "A6": 0.15,
    "A7": 0.10,
    "A8": 0.10,
}


@dataclass
class S7ShopTr:
    feature: dict[str, Any]
    action: int
    old_logp: float
    old_value: float
    reward: float = 0.0


@dataclass
class S7CombatTr:
    feature: dict[str, Any]
    action: int
    old_logp: float
    old_value: float
    reward: float = 0.0


@dataclass
class S7TrainConfig:
    arm: str
    out: Path
    device: str = "cpu"
    workers: int = 6
    steps: int = 2_000_000
    batch: int = 4096
    checkpoint_every: int = 50_000
    resume: Path | None = None
    seed: int = 17
    seed_prefix: str = "S7T17"
    s6_ckpt: Path = DEFAULT_S6_CKPT
    statebank: Path = DEFAULT_STATEBANK
    clip_eps: float = 0.2
    gamma_shop: float = 0.99
    gamma_combat: float = 0.998
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    combat_ent_coef: float = 0.005
    combat_kl_beta: float = 0.02
    vf_coef: float = 0.5
    epochs: int = 4
    minibatch: int = 256
    max_grad_norm: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def cosine_lr(lr_max: float, lr_min: float, cur_step: int, total_steps: int) -> float:
    prog = min(1.0, max(0.0, float(cur_step) / float(max(1, total_steps))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def load_statebank_groups(bank_path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    """Load StateBank grouped into A4/A5/A6/A7/A8 and compute actual sampling weights."""
    with gzip.open(bank_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    b = raw["buckets"]
    groups: dict[str, list[dict[str, Any]]] = {
        "A4": list(b.get("A4_shop") or []),
        "A5": list(b.get("A5_shop") or []),
        "A6": list(b.get("A6_shop") or []),
        "A7": list(b.get("A7_shop") or []),
        "A8": list(b.get("A8_shop") or []) + list(b.get("A8_blind") or []) + list(b.get("boss") or []),
    }
    weights = dict(TARGET_CURR_WEIGHTS)
    # If A8 has few/zero snapshots, redistribute shortfall cleanly to A6 & A7 (per Astra High spec)
    if len(groups["A8"]) == 0:
        w8 = weights["A8"]
        weights["A8"] = 0.0
        weights["A6"] += 0.5 * w8
        weights["A7"] += 0.5 * w8
    elif len(groups["A8"]) < 30:
        w8_new = 0.05
        diff = weights["A8"] - w8_new
        weights["A8"] = w8_new
        weights["A6"] += 0.5 * diff
        weights["A7"] += 0.5 * diff
    for k in ("A4", "A5", "A6", "A7"):
        if len(groups[k]) == 0:
            weights["A1"] += weights[k]
            weights[k] = 0.0
    tot = sum(weights.values())
    weights = {k: v / tot for k, v in weights.items()}
    return groups, weights


def run_game_s7(
    seed: str,
    model: Stage7Agent,
    tactics: Any,
    *,
    sample: bool,
    combat_enhance: bool,
    start_snapshot: dict[str, Any] | None = None,
    device: torch.device = torch.device("cpu"),
    run_id: str | None = None,
    view_key: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
    max_shop_actions_per_visit: int = DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    verify: bool = False,
) -> tuple[dict[str, Any], list[S7ShopTr], list[S7CombatTr]]:
    t0 = time.perf_counter()
    seed_str = str(start_snapshot["seed"]) if start_snapshot is not None else str(seed)
    rid = str(run_id) if run_id is not None else str(uuid.uuid4())
    vkey = secrets.randbits(64) if view_key is None else int(view_key)

    g = Game.new(BACK, STAKE, seed_str)
    prefix_tape: list[list[Any]] = []
    cleared_milestones: set[tuple[int, str]] = set()
    pre_boss_jokers: list[str] = []
    blinds_beaten = 0
    start_ante = 1

    if start_snapshot is not None:
        prefix_tape = [list(m) for m in start_snapshot["prefix_tape"]]
        for mv in prefix_tape:
            g.step(mv)
        if g.state_hash() != start_snapshot["state_hash"]:
            raise RuntimeError(f"Snapshot restore hash mismatch seed={seed_str}")
        cleared_milestones = {(int(a), str(b)) for a, b in start_snapshot["cleared_milestones"]}
        pre_boss_jokers = list(start_snapshot.get("pre_boss_jokers") or [])
        blinds_beaten = int(start_snapshot.get("blinds_beaten", 0))
        start_ante = int(start_snapshot.get("ante", int(g.ante)))

    suffix_tape: list[list[Any]] = []
    shop_trs: list[S7ShopTr] = []
    combat_trs: list[S7CombatTr] = []
    attempted: list[Any] | None = None
    end_reason = "truncated"
    error_msg: str | None = None

    shop_decisions = 0
    pack_decisions = 0
    combat_decisions = 0
    shop_reorders = 0
    tarot_targets = 0
    combat_cons_used = 0
    combat_reorders = 0
    a6_shop_steps = 0
    a8_shop_steps = 0
    boss8_steps = 0
    boss8_reached = False
    boss8_key = ""
    unused_cons_at_end = 0
    free_in_row = 0

    shop_visit_steps = 0
    reordered_this_shop = False
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()
    reordered_this_hand = False
    cons_used_this_hand = 0

    model.eval()
    try:
        while True:
            pre_phase = g.phase.value
            if pre_phase == "game_over":
                end_reason = "lost"
                break
            if is_win_state(pre_phase, int(g.ante), bool(g.won)):
                end_reason = "won"
                break
            if len(suffix_tape) >= max_steps:
                end_reason = "truncated"
                break

            pre_ante = int(g.ante)
            pre_bod = ""
            obs_step: dict[str, Any] | None = None
            moves_to_exec: list[list[Any]] = []

            if pre_phase == "blind_select":
                obs_bs = g.player_view(vkey)
                bod_bs = str((obs_bs.get("game") or {}).get("blind_on_deck") or "")
                if bod_bs == "Boss":
                    pre_boss_jokers = capture_public_joker_keys(obs_bs)
                moves_to_exec = [["SelectBlind"]]
            elif pre_phase == "round_eval":
                moves_to_exec = [["CashOut"]]
            elif pre_phase == "selecting_hand":
                obs_step = g.player_view(vkey)
                pre_bod = str((obs_step.get("game") or {}).get("blind_on_deck") or "")
                if pre_ante >= 8 and pre_bod == "Boss":
                    boss8_reached = True
                    boss8_key = str((obs_step.get("blind") or {}).get("key") or "")
                    boss8_steps += 1
                raw_legal = raw_legal_actions(g)
                hand_legal = enumerate_hand_legal(obs_step, raw_legal)
                if not hand_legal:
                    raise RuntimeError("No legal PlayHand/Discard actions in selecting_hand")

                if combat_enhance and pre_ante >= 6:
                    lethal_mv, cpack = build_stage7_combat_candidates(
                        obs_step,
                        raw_legal,
                        hand_legal,
                        tactics.model,
                        tactics,
                        reordered_this_hand=reordered_this_hand,
                        cons_used_this_hand=cons_used_this_hand,
                        pre_boss_jokers=pre_boss_jokers,
                    )
                    if lethal_mv is not None:
                        moves_to_exec = [_validate_hand_move(lethal_mv, hand_legal)]
                        reordered_this_hand = False
                        cons_used_this_hand = 0
                    else:
                        assert cpack is not None
                        cfeat = {
                            "base_logits": cpack["base_logits"],
                            "cand_feats": cpack["cand_feats"],
                            "cand_kinds": cpack["cand_kinds"],
                            "state_vec": cpack["state_vec"],
                            "build_vec": cpack["build_vec"],
                            "tactics_ctx": cpack["tactics_ctx"],
                            "pre_boss_joker_ids": cpack["pre_boss_joker_ids"],
                        }
                        cbatch = collate_combat_s7([cfeat], device)
                        with torch.no_grad():
                            clogits, cval = model.forward_combat(cbatch)
                            cprobs, clogp, _, _ = masked_categorical_stats(clogits, cbatch["mask"])
                            if sample:
                                ca_idx = int(torch.multinomial(cprobs[0], num_samples=1).item())
                                combat_trs.append(
                                    S7CombatTr(
                                        feature=cfeat,
                                        action=ca_idx,
                                        old_logp=float(clogp[0, ca_idx].item()),
                                        old_value=float(cval[0].item()),
                                    )
                                )
                            else:
                                ca_idx = int(clogits[0, : len(cpack["actions"])].argmax().item())
                        combat_decisions += 1
                        chosen_c = cpack["actions"][ca_idx]
                        if chosen_c[0] == "ReorderJokers":
                            reordered_this_hand = True
                            combat_reorders += 1
                            moves_to_exec = perm_to_swaps(tuple(chosen_c[1]))
                        elif chosen_c[0] == "UseConsumable":
                            cons_used_this_hand += 1
                            combat_cons_used += 1
                            moves_to_exec = [chosen_c]
                        else:
                            reordered_this_hand = False
                            cons_used_this_hand = 0
                            moves_to_exec = [_validate_hand_move(chosen_c, hand_legal)]
                else:
                    chosen = tactics.choose(obs_step, hand_legal)
                    moves_to_exec = [_validate_hand_move(chosen, hand_legal)]
            elif pre_phase in ("shop", "pack_opening"):
                obs_step = g.player_view(vkey)
                if pre_ante >= 6:
                    a6_shop_steps += 1
                if pre_ante >= 8:
                    a8_shop_steps += 1
                raw_legal = raw_legal_actions(g)
                allowed = filter_shop_legal(
                    obs_step, raw_legal, bought_keys, sold_keys, shop_visit_steps,
                    max_shop_actions_per_visit=max_shop_actions_per_visit,
                )
                actions, rmeta = expand_stage5_shop_actions(
                    obs_step, allowed, allow_reorder=True, allow_tarot_targets=True, reordered_this_shop=reordered_this_shop,
                )
                feat = featurize_stage5_shop(obs_step, actions, rmeta, use_blocks=False)
                feat["extra_cand"] = extract_extra_action_features(obs_step, actions, rmeta)
                batch = collate_s6([feat], device)
                with torch.no_grad():
                    logits, val_t = model.forward_shop(batch)
                    probs, log_probs, _, _ = masked_categorical_stats(logits, batch["mask"])
                    if sample:
                        a_idx = int(torch.multinomial(probs[0], num_samples=1).item())
                        shop_trs.append(
                            S7ShopTr(
                                feature=feat,
                                action=a_idx,
                                old_logp=float(log_probs[0, a_idx].item()),
                                old_value=float(val_t[0].item()),
                            )
                        )
                    else:
                        a_idx = int(logits[0, : len(actions)].argmax().item())
                chosen_act = actions[a_idx]
                if chosen_act[0] == "ReorderJokers":
                    reordered_this_shop = True
                    shop_reorders += 1
                    moves_to_exec = perm_to_swaps(tuple(chosen_act[1]))
                else:
                    if chosen_act[0] in ("PickPackCard", "UseConsumable") and len(chosen_act) >= 3 and isinstance(chosen_act[2], list):
                        tarot_targets += 1
                    moves_to_exec = [chosen_act]
            else:
                raise RuntimeError(f"Unexpected game phase: {pre_phase!r}")

            last_mv = None
            for mv in moves_to_exec:
                if len(suffix_tape) >= max_steps:
                    end_reason = "truncated"
                    break
                if mv[0] in FREE_ACTION_KINDS:
                    if free_in_row >= max_free_moves:
                        end_reason = "truncated"
                        break
                    free_in_row += 1
                else:
                    free_in_row = 0
                attempted = mv
                g.step(mv)
                suffix_tape.append(mv)
                attempted = None
                last_mv = mv
            if end_reason == "truncated" and len(suffix_tape) >= max_steps:
                break

            post_phase = g.phase.value
            post_ante = int(g.ante)

            if pre_phase == "selecting_hand" and post_phase == "round_eval":
                blinds_beaten += 1
                reordered_this_hand = False
                cons_used_this_hand = 0
                mkey = (pre_ante, pre_bod or f"r{g.round}")
                if mkey not in cleared_milestones:
                    cleared_milestones.add(mkey)
                    r_b = progressive_blind_reward(pre_ante)
                    if shop_trs:
                        shop_trs[-1].reward += r_b
                    if combat_trs:
                        combat_trs[-1].reward += r_b

            if pre_phase == "shop":
                shop_decisions += 1
            elif pre_phase == "pack_opening":
                pack_decisions += 1

            if pre_phase in ("shop", "pack_opening") and last_mv is not None:
                shop_visit_steps += 1
                if obs_step is not None:
                    if last_mv[0] == "BuyCard":
                        c, _ = bc_pilot.resolve_card(obs_step, last_mv)
                        ck = bc_pilot.card_key(c)
                        if ck != "__none__":
                            bought_keys.add(ck)
                    elif last_mv[0] == "SellCard":
                        c, _ = bc_pilot.resolve_card(obs_step, last_mv)
                        ck = bc_pilot.card_key(c)
                        if ck != "__none__":
                            sold_keys.add(ck)
                if last_mv[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
                    shop_visit_steps = 0
                    reordered_this_shop = False
                    bought_keys.clear()
                    sold_keys.clear()

            if post_phase == "game_over":
                end_reason = "lost"
                break
            if is_win_state(post_phase, post_ante, bool(g.won)):
                end_reason = "won"
                break
    except Exception as exc:
        end_reason = "error"
        error_msg = f"{type(exc).__name__}: {exc}"

    if end_reason == "won":
        if shop_trs:
            shop_trs[-1].reward += WIN_REWARD
        if combat_trs:
            combat_trs[-1].reward += WIN_REWARD

    try:
        end_obs = g.player_view(vkey)
        unused_cons_at_end = len(end_obs.get("consumables") or [])
    except Exception:
        unused_cons_at_end = 0

    full_tape = prefix_tape + suffix_tape
    final_hash = g.state_hash()
    verified = verify_tape(seed_str, full_tape, final_hash, back=BACK, stake=STAKE) if (verify and end_reason != "error") else False

    record = {
        "format": TAPE_FORMAT,
        "id": rid,
        "engine_version": ENGINE_VERSION,
        "action_version": int(_ACTION_VERSION),
        "track": TRACK,
        "back": BACK,
        "stake": STAKE,
        "seed": seed_str,
        "start_ante": int(start_ante),
        "is_curriculum": start_snapshot is not None,
        "tape": full_tape,
        "attempted": attempted,
        "final_state_hash": final_hash,
        "verified": bool(verified),
        "end_reason": end_reason,
        "blinds": int(blinds_beaten),
        "ante": int(g.ante),
        "round": int(g.round),
        "steps": len(full_tape),
        "shop_decisions": int(shop_decisions),
        "pack_decisions": int(pack_decisions),
        "combat_decisions": int(combat_decisions),
        "reorder_count": int(shop_reorders),
        "tarot_target_count": int(tarot_targets),
        "combat_cons_used": int(combat_cons_used),
        "combat_reorders": int(combat_reorders),
        "a6_shop_steps": int(a6_shop_steps),
        "a8_shop_steps": int(a8_shop_steps),
        "boss8_steps": int(boss8_steps),
        "boss8_reached": bool(boss8_reached),
        "boss8_key": boss8_key,
        "unused_cons_at_end": int(unused_cons_at_end),
        "final_phase": g.phase.value,
        "g_won": bool(g.won),
        "error": error_msg,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    return record, shop_trs, combat_trs


def _episode_seeds(seed_base: int, tag: str) -> tuple[int, int]:
    digest = hashlib.blake2b(f"{int(seed_base)}:{tag}".encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF, int.from_bytes(digest[8:], "little")


def _serialize_sd(state_dict: dict[str, torch.Tensor]) -> bytes:
    return pickle.dumps({k: v.detach().cpu().contiguous().numpy() for k, v in state_dict.items()}, protocol=pickle.HIGHEST_PROTOCOL)


def _worker_main(worker_id: int, conn: Connection, combat_enhance: bool, bank_path_str: str | None) -> None:
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tactics = make_frozen_tactics()
        model = Stage7Agent(combat_enhance=combat_enhance)
        model.eval()
        bank_groups = None
        if bank_path_str:
            bank_groups, _ = load_statebank_groups(Path(bank_path_str))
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
            try:
                if weights_bytes is not None:
                    raw = pickle.loads(weights_bytes)
                    model.load_state_dict({k: torch.from_numpy(a) for k, a in raw.items()}, strict=True)
                    model.eval()
                results = []
                for ep_idx, game_seed, b_key, b_idx in jobs:
                    snap = bank_groups[b_key][b_idx] if (b_key is not None and bank_groups is not None) else None
                    rng_seed, view_key = _episode_seeds(seed_base, f"{ep_idx}:{game_seed}:{b_key}:{b_idx}")
                    random.seed(rng_seed)
                    np.random.seed(rng_seed & 0xFFFF_FFFF)
                    torch.manual_seed(rng_seed)
                    rec, s_trs, c_trs = run_game_s7(
                        game_seed,
                        model,
                        tactics,
                        sample=True,
                        combat_enhance=combat_enhance,
                        start_snapshot=snap,
                        device=torch.device("cpu"),
                        run_id=f"s7-{seed_base}-{ep_idx}",
                        view_key=view_key,
                        verify=False,
                    )
                    ep_out = {
                        "shop_trs": s_trs if rec["end_reason"] != "error" else [],
                        "combat_trs": c_trs if rec["end_reason"] != "error" else [],
                        "end_reason": rec["end_reason"],
                        "error": rec["error"],
                        "seed": rec["seed"],
                        "is_curriculum": rec["is_curriculum"],
                        "start_ante": rec["start_ante"],
                        "blinds": rec["blinds"],
                        "ante": rec["ante"],
                        "a6_shop_steps": rec["a6_shop_steps"],
                        "a8_shop_steps": rec["a8_shop_steps"],
                        "boss8_steps": rec["boss8_steps"],
                        "boss8_reached": rec["boss8_reached"],
                        "combat_cons_used": rec["combat_cons_used"],
                        "combat_reorders": rec["combat_reorders"],
                        "tape": rec["tape"] if rec["end_reason"] in ("won", "error") else None,
                        "attempted": rec["attempted"] if rec["end_reason"] == "error" else None,
                    }
                    results.append((ep_idx, ep_out))
                conn.send(("ok", results))
            except BaseException:
                conn.send(("error", None, traceback.format_exc()))
    finally:
        conn.close()


class S7RolloutPool:
    def __init__(self, workers: int, combat_enhance: bool, bank_path: Path | None) -> None:
        self.workers = int(workers)
        self.combat_enhance = bool(combat_enhance)
        self.bank_path_str = str(bank_path) if bank_path is not None else None
        self._closed = False
        self._batch_id = 0
        self._synced = [0] * self.workers
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        self._spawn_all()

    def _spawn_one(self, wid: int) -> tuple[Connection, mp.Process]:
        ctx = mp.get_context("spawn")
        pconn, cconn = ctx.Pipe(duplex=True)
        proc = ctx.Process(
            target=_worker_main,
            args=(wid, cconn, self.combat_enhance, self.bank_path_str),
            name=f"s7-worker-{wid}",
        )
        proc.start()
        cconn.close()
        status, info = pconn.recv()
        if status != "ready":
            pconn.close()
            proc.terminate()
            raise RuntimeError(f"Worker {wid} init failed:\n{info}")
        return pconn, proc

    def _spawn_all(self) -> None:
        try:
            for wid in range(self.workers):
                c, p = self._spawn_one(wid)
                self._conns.append(c)
                self._procs.append(p)
        except BaseException:
            self.close()
            raise

    def respawn(self) -> None:
        self.close()
        self._closed = False
        self._synced = [0] * self.workers
        self._spawn_all()

    def collect(
        self,
        state_dict: dict[str, torch.Tensor],
        seeds: Sequence[str],
        seed_base: int,
        target: int,
        *,
        curr_weights: dict[str, float] | None,
        bank_sizes: dict[str, int] | None,
        curr_rng: np.random.Generator,
    ) -> tuple[list[dict[str, Any]], int]:
        weights_bytes = _serialize_sd(state_dict)
        self._batch_id += 1
        bid = self._batch_id
        episodes: list[dict[str, Any]] = []
        collected = 0
        consumed = 0
        total_seeds = len(seeds)

        c_keys = list(curr_weights.keys()) if curr_weights else None
        c_probs = np.array([curr_weights[k] for k in c_keys], dtype=np.float64) if curr_weights and c_keys else None

        while collected < target:
            rem = total_seeds - consumed
            if rem <= 0:
                raise RuntimeError(f"Exhausted seeds at collected={collected}/{target}")
            wave_n = _plan_wave_games(target - collected, collected, consumed, self.workers, rem)
            wave_jobs = []
            for i in range(wave_n):
                ep_i = consumed + i
                s_str = str(seeds[ep_i])
                b_key, b_idx = None, 0
                if c_keys is not None and c_probs is not None and bank_sizes is not None:
                    pick = str(c_keys[int(curr_rng.choice(len(c_keys), p=c_probs))])
                    if pick != "A1" and bank_sizes.get(pick, 0) > 0:
                        b_key = pick
                        b_idx = int(curr_rng.integers(0, bank_sizes[pick]))
                wave_jobs.append((ep_i, s_str, b_key, b_idx))

            chunks = _partition_jobs(wave_jobs, self.workers)
            try:
                for wid, chunk in enumerate(chunks):
                    wb = weights_bytes if self._synced[wid] != bid else None
                    self._synced[wid] = bid
                    self._conns[wid].send(("run_batch", (wb, chunk, seed_base)))
                wave_res = []
                for wid in range(len(chunks)):
                    msg = self._conns[wid].recv()
                    if msg[0] != "ok":
                        raise RuntimeError(f"Worker {wid} failed:\n{msg[2]}")
                    wave_res.extend(msg[1])
            except Exception:
                # Auto-respawn workers once and retry this wave cleanly
                self.respawn()
                for wid, chunk in enumerate(chunks):
                    self._synced[wid] = bid
                    self._conns[wid].send(("run_batch", (weights_bytes, chunk, seed_base)))
                wave_res = []
                for wid in range(len(chunks)):
                    msg = self._conns[wid].recv()
                    if msg[0] != "ok":
                        raise RuntimeError(f"Worker {wid} failed after respawn:\n{msg[2]}")
                    wave_res.extend(msg[1])

            wave_res.sort(key=lambda x: x[0])
            for _, ep in wave_res:
                episodes.append(ep)
                collected += len(ep["shop_trs"])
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


def ppo_update_s7(
    model: Stage7Agent,
    optimizer: torch.optim.Optimizer,
    shop_trs: Sequence[S7ShopTr],
    shop_adv: np.ndarray,
    shop_ret: np.ndarray,
    combat_trs: Sequence[S7CombatTr],
    combat_adv: np.ndarray | None,
    combat_ret: np.ndarray | None,
    config: S7TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(shop_trs)
    adv = np.asarray(shop_adv, dtype=np.float32).copy()
    ret = np.asarray(shop_ret, dtype=np.float32).copy()
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std(ddof=0) + 1e-8)
    old_lps = np.array([t.old_logp for t in shop_trs], dtype=np.float32)
    acts = np.array([t.action for t in shop_trs], dtype=np.int64)

    model.train()
    stats = {
        "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "grad_norm": 0.0,
        "combat_loss": 0.0, "combat_ent": 0.0, "shared_kl": 0.0,
    }
    s_updates = 0
    for _ in range(config.epochs):
        order = rng.permutation(n)
        for start in range(0, n, config.minibatch):
            idxs = order[start : start + config.minibatch]
            batch = collate_s6([shop_trs[int(i)].feature for i in idxs], device)
            mb_a = torch.as_tensor(acts[idxs], dtype=torch.long, device=device)
            mb_olp = torch.as_tensor(old_lps[idxs], dtype=torch.float32, device=device)
            mb_adv = torch.as_tensor(adv[idxs], dtype=torch.float32, device=device)
            mb_ret = torch.as_tensor(ret[idxs], dtype=torch.float32, device=device)

            logits, values = model.forward_shop(batch)
            _, _, ent, new_lp = masked_categorical_stats(logits, batch["mask"], mb_a)
            assert new_lp is not None
            lr_t = new_lp - mb_olp
            ratio = torch.exp(lr_t)
            pl = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv).mean()
            vl = 0.5 * F.mse_loss(values, mb_ret)
            em = ent.mean()
            loss = pl + config.vf_coef * vl - config.ent_coef * em
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite shop loss: {loss.item()}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.shop_parameters(), config.max_grad_norm))
            if not math.isfinite(gn):
                raise FloatingPointError(f"Non-finite shop grad_norm: {gn}")
            optimizer.step()

            stats["policy_loss"] += float(pl.item())
            stats["value_loss"] += float(vl.item())
            stats["entropy"] += float(em.item())
            stats["approx_kl"] += float(((ratio - 1.0) - lr_t).mean().item())
            stats["grad_norm"] += gn
            s_updates += 1

    # Combat residual PPO update (with shared-subspace KL strictly on Play/Discard actions!)
    c_updates = 0
    if model.combat_enhance and len(combat_trs) >= 8 and combat_adv is not None and combat_ret is not None:
        nc = len(combat_trs)
        cadv = np.asarray(combat_adv, dtype=np.float32).copy()
        cret = np.asarray(combat_ret, dtype=np.float32).copy()
        if nc > 1:
            cadv = (cadv - cadv.mean()) / (cadv.std(ddof=0) + 1e-8)
        c_olp = np.array([t.old_logp for t in combat_trs], dtype=np.float32)
        c_act = np.array([t.action for t in combat_trs], dtype=np.int64)

        for _ in range(config.epochs):
            order = rng.permutation(nc)
            for start in range(0, nc, config.minibatch):
                idxs = order[start : start + config.minibatch]
                cbatch = collate_combat_s7([combat_trs[int(i)].feature for i in idxs], device)
                mb_a = torch.as_tensor(c_act[idxs], dtype=torch.long, device=device)
                mb_olp = torch.as_tensor(c_olp[idxs], dtype=torch.float32, device=device)
                mb_adv = torch.as_tensor(cadv[idxs], dtype=torch.float32, device=device)
                mb_ret = torch.as_tensor(cret[idxs], dtype=torch.float32, device=device)

                clogits, cvals = model.forward_combat(cbatch)
                _, _, cent, cnew_lp = masked_categorical_stats(clogits, cbatch["mask"], mb_a)
                assert cnew_lp is not None
                clr = cnew_lp - mb_olp
                cratio = torch.exp(clr)
                cpl = -torch.min(cratio * mb_adv, torch.clamp(cratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv).mean()
                cvl = 0.5 * F.mse_loss(cvals, mb_ret)
                cem = cent.mean()

                # KL strictly over shared action subspace (cand_kinds <= 1: PlayHand & Discard)
                shared_mask = cbatch["mask"] & (cbatch["cand_kinds"] <= 1)
                valid_rows = shared_mask.sum(dim=-1) >= 2
                if valid_rows.any():
                    s_cur = clogits[valid_rows].masked_fill(~shared_mask[valid_rows], -1e9)
                    s_ref = cbatch["base_logits"][valid_rows].masked_fill(~shared_mask[valid_rows], -1e9)
                    lp_cur = F.log_softmax(s_cur, dim=-1)
                    lp_ref = F.log_softmax(s_ref, dim=-1)
                    p_cur = lp_cur.exp()
                    # Zero out masked positions cleanly before multiplying
                    sm_f = shared_mask[valid_rows].to(lp_cur.dtype)
                    kl_row = (p_cur * (lp_cur - lp_ref) * sm_f).sum(dim=-1)
                    shared_kl = kl_row.clamp(min=0.0).mean()
                else:
                    shared_kl = torch.tensor(0.0, device=device)

                closs = cpl + config.vf_coef * cvl - config.combat_ent_coef * cem + config.combat_kl_beta * shared_kl
                if not torch.isfinite(closs):
                    raise FloatingPointError(f"Non-finite combat loss: {closs.item()}")

                optimizer.zero_grad(set_to_none=True)
                closs.backward()
                cgn = float(torch.nn.utils.clip_grad_norm_(model.combat_parameters(), config.max_grad_norm))
                if not math.isfinite(cgn):
                    raise FloatingPointError(f"Non-finite combat grad_norm: {cgn}")
                optimizer.step()

                stats["combat_loss"] += float(cpl.item())
                stats["combat_ent"] += float(cem.item())
                stats["shared_kl"] += float(shared_kl.item())
                c_updates += 1

    out = {k: stats[k] / max(1, s_updates) for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm")}
    out["combat_loss"] = stats["combat_loss"] / max(1, c_updates)
    out["combat_ent"] = stats["combat_ent"] / max(1, c_updates)
    out["shared_kl"] = stats["shared_kl"] / max(1, c_updates)
    return out


def save_s7_checkpoints(
    out_dir: Path,
    step: int,
    *,
    model: Stage7Agent,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    update_rng: np.random.Generator,
    curr_rng: np.random.Generator,
    counters: dict[str, Any],
    seed_cursor: int,
    config: S7TrainConfig,
) -> tuple[Path, Path]:
    pol_path = out_dir / f"policy_{step:07d}.pt"
    res_path = out_dir / f"resume_{step:07d}.pt"
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _atomic_torch_save({"arm": config.arm, "combat_enhance": model.combat_enhance, "step": int(step), "model_state": sd}, pol_path)
    _atomic_torch_save({
        "version": 1,
        "arm": config.arm,
        "combat_enhance": model.combat_enhance,
        "step": int(step),
        "model_state": sd,
        "optimizer_state": _to_cpu_clone(optimizer.state_dict()),
        "rng_state": capture_rng_state(device, update_rng),
        "curr_rng_state": curr_rng.bit_generator.state,
        "counters": dict(counters),
        "seed_cursor": int(seed_cursor),
        "config": config.to_dict(),
    }, res_path)
    return pol_path, res_path


def _make_optimizer(model: Stage7Agent, shop_lr: float, combat_lr: float) -> torch.optim.Optimizer:
    groups = [{"params": list(model.shop_parameters()), "lr": shop_lr}]
    if model.combat_enhance:
        groups.append({"params": list(model.combat_parameters()), "lr": combat_lr})
    return torch.optim.Adam(groups)


def train_s7(config: S7TrainConfig) -> dict[str, Any]:
    if config.arm not in VALID_ARMS:
        raise ValueError(f"Invalid arm {config.arm!r}")
    spec = ARM_SPECS[config.arm]
    use_curr = spec["curriculum"]
    combat_enh = spec["combat_enhance"]
    device = torch.device(config.device)

    seeds = make_disjoint_seeds(config.seed_prefix, 150_000)
    config.out.mkdir(parents=True, exist_ok=True)
    err_dir = config.out / "errors"
    wins_path = config.out / "wins.jsonl"

    curr_weights: dict[str, float] | None = None
    bank_sizes: dict[str, int] | None = None
    bank_path_for_pool: Path | None = None
    if use_curr:
        bank_groups, curr_weights = load_statebank_groups(config.statebank)
        bank_sizes = {k: len(v) for k, v in bank_groups.items()}
        bank_path_for_pool = config.statebank
        print(f"[{config.arm}] curriculum weights={curr_weights} bank_sizes={bank_sizes}", flush=True)

    resume_ckpt = None
    set_deterministic(config.seed, device)
    model = Stage7Agent(combat_enhance=combat_enh)

    if config.resume is not None:
        rpath = resolve_resume_path(config.resume)
        resume_ckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        if resume_ckpt.get("arm") != config.arm:
            raise ValueError(f"Resume arm {resume_ckpt.get('arm')!r} != {config.arm!r}")
        model.load_state_dict(resume_ckpt["model_state"], strict=True)
        model = model.to(device)
        optimizer = _make_optimizer(model, 5e-5, 1e-5)
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        update_rng = np.random.default_rng(config.seed)
        curr_rng = np.random.default_rng(config.seed + 1009)
        counters = dict(resume_ckpt["counters"])
        seed_cursor = int(resume_ckpt["seed_cursor"])
    else:
        model.load_s6_warm_start(config.s6_ckpt, torch.device("cpu"))
        model = model.to(device)
        optimizer = _make_optimizer(model, 5e-5, 1e-5)
        update_rng = np.random.default_rng(config.seed)
        curr_rng = np.random.default_rng(config.seed + 1009)
        counters = {
            "training_steps": 0,
            "collected_steps": 0,
            "combat_steps": 0,
            "updates": 0,
            "episodes": 0,
            "errors": 0,
            "wins": 0,
            "normal_a1_episodes": 0,
            "normal_a1_wins": 0,
            "curr_episodes": 0,
            "curr_wins": 0,
            "blinds": 0,
            "a6_shop_steps": 0,
            "a8_shop_steps": 0,
            "boss8_steps": 0,
            "boss8_reached": 0,
            "combat_cons": 0,
            "combat_reorders": 0,
            "rollbacks": 0,
            "elapsed_sec": 0.0,
            "last_checkpoint_step": 0,
        }
        seed_cursor = 0

    pool = S7RolloutPool(config.workers, combat_enhance=combat_enh, bank_path=bank_path_for_pool)
    if resume_ckpt is not None:
        restore_rng_state(resume_ckpt["rng_state"], device, update_rng)
        if "curr_rng_state" in resume_ckpt:
            curr_rng.bit_generator.state = resume_ckpt["curr_rng_state"]

    log_path = config.out / "train.jsonl"
    log_mode = "a" if resume_ckpt is not None and log_path.exists() else "w"
    elapsed_offset = float(counters.get("elapsed_sec", 0.0))
    t0 = time.perf_counter()
    rolled_back_once = False

    try:
        with open(log_path, log_mode, encoding="utf-8") as log_fh, open(wins_path, "a", encoding="utf-8") as wins_fh:
            while int(counters["training_steps"]) < config.steps:
                cur_steps = int(counters["training_steps"])
                s_lr = cosine_lr(5e-5, 5e-6, cur_steps, config.steps)
                c_lr = cosine_lr(1e-5, 1e-6, cur_steps, config.steps)
                optimizer.param_groups[0]["lr"] = s_lr
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = c_lr

                next_ckpt = ((cur_steps // config.checkpoint_every) + 1) * config.checkpoint_every
                next_boundary = min(config.steps, next_ckpt)
                rem_to_boundary = next_boundary - cur_steps
                target = min(config.batch, rem_to_boundary)

                bt0 = time.perf_counter()
                cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                episodes, consumed = pool.collect(
                    cpu_sd,
                    seeds[seed_cursor:],
                    config.seed + seed_cursor,
                    target,
                    curr_weights=curr_weights,
                    bank_sizes=bank_sizes,
                    curr_rng=curr_rng,
                )
                seed_cursor += consumed

                all_s_trs: list[S7ShopTr] = []
                s_adv_parts, s_ret_parts = [], []
                all_c_trs: list[S7CombatTr] = []
                c_adv_parts, c_ret_parts = [], []

                for ep in episodes:
                    if ep["end_reason"] == "error":
                        counters["errors"] = int(counters["errors"]) + 1
                        err_dir.mkdir(parents=True, exist_ok=True)
                        ep_err = err_dir / f"err_{counters['errors']:04d}_{ep['seed']}.json"
                        ep_err.write_text(json.dumps({
                            "seed": ep["seed"], "error": ep["error"], "attempted": ep["attempted"], "tape": ep["tape"],
                        }), encoding="utf-8")
                        continue
                    if ep["end_reason"] == "won" and ep["tape"]:
                        wins_fh.write(json.dumps({
                            "step": cur_steps, "seed": ep["seed"], "is_curriculum": ep["is_curriculum"],
                            "start_ante": ep["start_ante"], "blinds": ep["blinds"], "tape": ep["tape"],
                        }, separators=(",", ":")) + "\n")
                        wins_fh.flush()

                    s_trs = ep["shop_trs"]
                    if s_trs:
                        ea, er = compute_episode_gae([t.reward for t in s_trs], [t.old_value for t in s_trs], gamma=config.gamma_shop, gae_lambda=config.gae_lambda)
                        all_s_trs.extend(s_trs)
                        s_adv_parts.append(ea)
                        s_ret_parts.append(er)

                    c_trs = ep["combat_trs"]
                    if c_trs:
                        ca, cr = compute_episode_gae([t.reward for t in c_trs], [t.old_value for t in c_trs], gamma=config.gamma_combat, gae_lambda=config.gae_lambda)
                        all_c_trs.extend(c_trs)
                        c_adv_parts.append(ca)
                        c_ret_parts.append(cr)

                if not all_s_trs:
                    continue

                collected = len(all_s_trs)
                used = min(collected, rem_to_boundary)
                used_s_trs = all_s_trs[:used]
                used_s_adv = np.concatenate(s_adv_parts, axis=0)[:used]
                used_s_ret = np.concatenate(s_ret_parts, axis=0)[:used]
                used_c_adv = np.concatenate(c_adv_parts, axis=0) if c_adv_parts else None
                used_c_ret = np.concatenate(c_ret_parts, axis=0) if c_ret_parts else None

                rollout_sec = time.perf_counter() - bt0
                ut0 = time.perf_counter()
                try:
                    ppo_stats = ppo_update_s7(
                        model, optimizer, used_s_trs, used_s_adv, used_s_ret,
                        all_c_trs, used_c_adv, used_c_ret, config, device, update_rng,
                    )
                    rolled_back_once = False
                except FloatingPointError as exc:
                    if rolled_back_once or int(counters["last_checkpoint_step"]) == 0:
                        raise
                    rolled_back_once = True
                    counters["rollbacks"] = int(counters["rollbacks"]) + 1
                    rb_path = config.out / f"resume_{int(counters['last_checkpoint_step']):07d}.pt"
                    rb = torch.load(rb_path, map_location="cpu", weights_only=False)
                    model.load_state_dict(rb["model_state"], strict=True)
                    model = model.to(device)
                    optimizer.load_state_dict(rb["optimizer_state"])
                    print(f"[WARN] {config.arm} NaN/Inf ({exc}); rolled back to {rb_path.name}", flush=True)
                    continue

                update_sec = time.perf_counter() - ut0
                elapsed_sec = elapsed_offset + (time.perf_counter() - t0)

                valid_eps = [e for e in episodes if e["end_reason"] != "error"]
                counters["training_steps"] = cur_steps + used
                counters["collected_steps"] = int(counters["collected_steps"]) + collected
                counters["combat_steps"] = int(counters["combat_steps"]) + len(all_c_trs)
                counters["updates"] = int(counters["updates"]) + 1
                counters["episodes"] = int(counters["episodes"]) + len(valid_eps)
                counters["wins"] = int(counters["wins"]) + sum(1 for e in valid_eps if e["end_reason"] == "won")
                counters["normal_a1_episodes"] = int(counters["normal_a1_episodes"]) + sum(1 for e in valid_eps if not e["is_curriculum"])
                counters["normal_a1_wins"] = int(counters["normal_a1_wins"]) + sum(1 for e in valid_eps if (not e["is_curriculum"]) and e["end_reason"] == "won")
                counters["curr_episodes"] = int(counters["curr_episodes"]) + sum(1 for e in valid_eps if e["is_curriculum"])
                counters["curr_wins"] = int(counters["curr_wins"]) + sum(1 for e in valid_eps if e["is_curriculum"] and e["end_reason"] == "won")
                counters["blinds"] = int(counters["blinds"]) + sum(e["blinds"] for e in valid_eps)
                counters["a6_shop_steps"] = int(counters["a6_shop_steps"]) + sum(e["a6_shop_steps"] for e in valid_eps)
                counters["a8_shop_steps"] = int(counters["a8_shop_steps"]) + sum(e["a8_shop_steps"] for e in valid_eps)
                counters["boss8_steps"] = int(counters["boss8_steps"]) + sum(e["boss8_steps"] for e in valid_eps)
                counters["boss8_reached"] = int(counters["boss8_reached"]) + sum(1 for e in valid_eps if e["boss8_reached"])
                counters["combat_cons"] = int(counters["combat_cons"]) + sum(e["combat_cons_used"] for e in valid_eps)
                counters["combat_reorders"] = int(counters["combat_reorders"]) + sum(e["combat_reorders"] for e in valid_eps)
                counters["elapsed_sec"] = elapsed_sec

                new_steps = int(counters["training_steps"])
                ckpt_name = None
                if new_steps == next_boundary:
                    counters["last_checkpoint_step"] = new_steps
                    pp, _ = save_s7_checkpoints(
                        config.out, new_steps, model=model, optimizer=optimizer, device=device,
                        update_rng=update_rng, curr_rng=curr_rng, counters=counters, seed_cursor=seed_cursor, config=config,
                    )
                    ckpt_name = pp.name

                ep_tot = max(1, int(counters["episodes"]))
                sps = new_steps / elapsed_sec if elapsed_sec > 0 else 0.0
                scale_10k = 10_000.0 / max(1, int(counters["collected_steps"]))
                row = {
                    "arm": config.arm,
                    "seed": config.seed,
                    "update": int(counters["updates"]),
                    "training_steps": new_steps,
                    "combat_steps": int(counters["combat_steps"]),
                    "lr_shop": round(s_lr, 8),
                    "lr_combat": round(c_lr, 8),
                    "episodes": int(counters["episodes"]),
                    "wins": int(counters["wins"]),
                    "normal_a1_wins": int(counters["normal_a1_wins"]),
                    "curr_wins": int(counters["curr_wins"]),
                    "errors": int(counters["errors"]),
                    "mean_blinds": round(counters["blinds"] / ep_tot, 4),
                    "a6_per_10k": round(counters["a6_shop_steps"] * scale_10k, 1),
                    "a8_per_10k": round(counters["a8_shop_steps"] * scale_10k, 1),
                    "boss8_per_10k": round(counters["boss8_reached"] * scale_10k, 2),
                    "combat_cons": int(counters["combat_cons"]),
                    "combat_reorders": int(counters["combat_reorders"]),
                    "approx_kl": round(ppo_stats["approx_kl"], 6),
                    "shared_kl": round(ppo_stats["shared_kl"], 6),
                    "entropy": round(ppo_stats["entropy"], 5),
                    "combat_ent": round(ppo_stats["combat_ent"], 5),
                    "throughput": round(sps, 1),
                    "elapsed": round(elapsed_sec, 1),
                    "rollout_sec": round(rollout_sec, 2),
                    "update_sec": round(update_sec, 2),
                    "checkpoint": ckpt_name,
                }
                log_fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                log_fh.flush()
                print(
                    f"{config.out.name} step={new_steps}/{config.steps} csteps={counters['combat_steps']} "
                    f"wins={counters['wins']}(a1={counters['normal_a1_wins']}/c={counters['curr_wins']}) "
                    f"a8/10k={row['a8_per_10k']:.0f} ccons={counters['combat_cons']} skl={row['shared_kl']:.4f} sps={sps:.0f}",
                    flush=True,
                )
    finally:
        pool.close()

    return {"arm": config.arm, "out": str(config.out), "seed_cursor": seed_cursor, "counters": dict(counters)}


def parse_args(argv: Sequence[str] | None = None) -> S7TrainConfig:
    ap = argparse.ArgumentParser(description="Stage 7 PPO trainer")
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--checkpoint-every", type=int, default=50_000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seed-prefix", default="S7T17")
    ap.add_argument("--s6-ckpt", type=Path, default=DEFAULT_S6_CKPT)
    ap.add_argument("--statebank", type=Path, default=DEFAULT_STATEBANK)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ns = ap.parse_args(argv)
    return S7TrainConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> int:
    summary = train_s7(parse_args(argv))
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
