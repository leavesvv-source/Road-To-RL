#!/usr/bin/env python3
"""Stage 6 parallel clipped PPO trainer (S6-A fixed, S6-B cosine, S6-C cosine + progressive blind rewards).

Pure build + Top-K joker reorder + legal tarot hand targets (no economy branch), frozen tactics,
warm-started with zero degradation from Stage 4 build@1000000.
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
from stage2.ppo import BLIND_REWARD, WIN_REWARD, compute_episode_gae, load_seeds, masked_categorical_stats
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
from stage6 import VALID_ARMS
from stage6.model import Stage6ActorCritic, collate_s6

DEFAULT_SEEDS = Path("results/stage3/rl_seeds.json")
DEFAULT_BUILD_CKPT = Path("results/stage4/build/resume_1000000.pt")
DEFAULT_SEED_OFFSET = 38_000  # 82,000 completely unseen seeds after build@1M's 36,823


@dataclass
class S6Transition:
    feature: dict[str, Any]
    action: int
    old_logp: float
    old_value: float
    reward: float = 0.0
    blind_reward: float = 0.0
    win_reward: float = 0.0


@dataclass
class S6TrainConfig:
    arm: str
    out: Path
    device: str = "cpu"
    workers: int = 6
    steps: int = 2_000_000
    batch: int = 4096
    checkpoint_every: int = 50_000
    resume: Path | None = None
    seed: int = 17
    seed_offset: int = DEFAULT_SEED_OFFSET
    seeds: Path = DEFAULT_SEEDS
    build_ckpt: Path = DEFAULT_BUILD_CKPT
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    epochs: int = 4
    minibatch: int = 256
    max_grad_norm: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def lr_for_step(arm: str, cur_step: int, total_steps: int) -> float:
    """Learning rate schedule per arm: S6-A fixed 3e-4; S6-B/C cosine 1e-4 -> 1e-5."""
    if arm == "s6a_fixed":
        return 3e-4
    lr_max, lr_min = 1e-4, 1e-5
    prog = min(1.0, max(0.0, float(cur_step) / float(max(1, total_steps))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def progressive_blind_reward(pre_ante: int) -> float:
    """Equal-total progressive blind reward: A1-A4=0.02, A5-A6=0.06, A7-A8=0.10 (24 blinds = 1.20)."""
    if pre_ante <= 4:
        return 0.02
    if pre_ante <= 6:
        return 0.06
    return 0.10


def run_game_s6(
    seed: str,
    model: Stage6ActorCritic,
    tactics: Any,
    *,
    sample: bool,
    progressive_reward: bool = False,
    device: torch.device = torch.device("cpu"),
    run_id: str | None = None,
    view_key: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
    max_shop_actions_per_visit: int = DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    verify: bool = False,
) -> tuple[dict[str, Any], list[S6Transition]]:
    """Run one Blue Deck Gold Stake episode under Stage 6 pure-build + reorder/tarot policy."""
    t0 = time.perf_counter()
    seed_str = str(seed)
    rid = str(run_id) if run_id is not None else str(uuid.uuid4())
    vkey = secrets.randbits(64) if view_key is None else int(view_key)

    g = Game.new(BACK, STAKE, seed_str)
    tape: list[list[Any]] = []
    transitions: list[S6Transition] = []
    cleared_milestones: set[tuple[int, str]] = set()
    attempted: list[Any] | None = None
    end_reason = "truncated"
    error_msg: str | None = None

    blinds_beaten = 0
    first_shop = False
    shop_decisions = 0
    pack_decisions = 0
    reorder_count = 0
    tarot_target_count = 0
    play_count = 0
    discard_count = 0
    free_actions = 0
    free_in_row = 0

    shop_visit_steps = 0
    reordered_this_shop = False
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()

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
            if len(tape) >= max_steps:
                end_reason = "truncated"
                break

            pre_ante = int(g.ante)
            pre_bod = ""
            obs_for_step: dict[str, Any] | None = None
            moves_to_exec: list[list[Any]] = []

            if pre_phase == "blind_select":
                moves_to_exec = [["SelectBlind"]]
            elif pre_phase == "round_eval":
                moves_to_exec = [["CashOut"]]
            elif pre_phase == "selecting_hand":
                obs_for_step = g.player_view(vkey)
                pre_bod = str((obs_for_step.get("game") or {}).get("blind_on_deck") or "")
                raw_legal = raw_legal_actions(g)
                hand_legal = enumerate_hand_legal(obs_for_step, raw_legal)
                if not hand_legal:
                    raise RuntimeError("No legal PlayHand/Discard actions in selecting_hand")
                chosen = tactics.choose(obs_for_step, hand_legal)
                moves_to_exec = [_validate_hand_move(chosen, hand_legal)]
            elif pre_phase in ("shop", "pack_opening"):
                if pre_phase == "shop":
                    first_shop = True
                obs_for_step = g.player_view(vkey)
                raw_legal = raw_legal_actions(g)
                allowed = filter_shop_legal(
                    obs_for_step,
                    raw_legal,
                    bought_keys,
                    sold_keys,
                    shop_visit_steps,
                    max_shop_actions_per_visit=max_shop_actions_per_visit,
                )
                actions, reorder_meta = expand_stage5_shop_actions(
                    obs_for_step,
                    allowed,
                    allow_reorder=True,
                    allow_tarot_targets=True,
                    reordered_this_shop=reordered_this_shop,
                )
                feat = featurize_stage5_shop(obs_for_step, actions, reorder_meta, use_blocks=False)
                feat["extra_cand"] = extract_extra_action_features(obs_for_step, actions, reorder_meta)
                batch = collate_s6([feat], device)
                with torch.no_grad():
                    logits, val_t = model(batch)
                    probs, log_probs, _, _ = masked_categorical_stats(logits, batch["mask"])
                    if sample:
                        a_idx = int(torch.multinomial(probs[0], num_samples=1).item())
                        transitions.append(
                            S6Transition(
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
                    reorder_count += 1
                    moves_to_exec = perm_to_swaps(tuple(chosen_act[1]))
                else:
                    if chosen_act[0] in ("PickPackCard", "UseConsumable") and len(chosen_act) >= 3 and isinstance(chosen_act[2], list):
                        tarot_target_count += 1
                    moves_to_exec = [chosen_act]
            else:
                raise RuntimeError(f"Unexpected game phase: {pre_phase!r}")

            last_move = None
            for mv in moves_to_exec:
                if len(tape) >= max_steps:
                    end_reason = "truncated"
                    break
                if mv[0] in FREE_ACTION_KINDS:
                    if free_in_row >= max_free_moves:
                        end_reason = "truncated"
                        break
                    free_in_row += 1
                    free_actions += 1
                else:
                    free_in_row = 0
                attempted = mv
                g.step(mv)
                tape.append(mv)
                attempted = None
                last_move = mv
            if end_reason == "truncated" and len(tape) >= max_steps:
                break

            post_phase = g.phase.value
            post_ante = int(g.ante)

            if pre_phase == "selecting_hand" and post_phase == "round_eval":
                blinds_beaten += 1
                if transitions:
                    if progressive_reward:
                        # First-time milestone gating prevents voucher ante-drop farming
                        mkey = (pre_ante, pre_bod or f"r{g.round}")
                        if mkey not in cleared_milestones:
                            cleared_milestones.add(mkey)
                            r_b = progressive_blind_reward(pre_ante)
                            transitions[-1].reward += r_b
                            transitions[-1].blind_reward += r_b
                    else:
                        transitions[-1].reward += BLIND_REWARD
                        transitions[-1].blind_reward += BLIND_REWARD

            if last_move is not None:
                if last_move[0] == "PlayHand":
                    play_count += 1
                elif last_move[0] == "Discard":
                    discard_count += 1

            if pre_phase == "shop":
                shop_decisions += 1
            elif pre_phase == "pack_opening":
                pack_decisions += 1

            if pre_phase in ("shop", "pack_opening") and last_move is not None:
                shop_visit_steps += 1
                if obs_for_step is not None:
                    if last_move[0] == "BuyCard":
                        card, _ = bc_pilot.resolve_card(obs_for_step, last_move)
                        ck = bc_pilot.card_key(card)
                        if ck != "__none__":
                            bought_keys.add(ck)
                    elif last_move[0] == "SellCard":
                        card, _ = bc_pilot.resolve_card(obs_for_step, last_move)
                        ck = bc_pilot.card_key(card)
                        if ck != "__none__":
                            sold_keys.add(ck)
                if last_move[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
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

    if end_reason == "won" and transitions:
        transitions[-1].reward += WIN_REWARD
        transitions[-1].win_reward += WIN_REWARD

    final_hash = g.state_hash()
    verified = verify_tape(seed_str, tape, final_hash, back=BACK, stake=STAKE) if (verify and end_reason != "error") else False

    record = {
        "format": TAPE_FORMAT,
        "id": rid,
        "engine_version": ENGINE_VERSION,
        "action_version": int(_ACTION_VERSION),
        "track": TRACK,
        "back": BACK,
        "stake": STAKE,
        "seed": seed_str,
        "max_steps": int(max_steps),
        "end_on_win": True,
        "max_free_moves": int(max_free_moves),
        "tape": tape,
        "attempted": attempted,
        "final_state_hash": final_hash,
        "verified": bool(verified),
        "end_reason": end_reason,
        "blinds": int(blinds_beaten),
        "ante": int(g.ante),
        "round": int(g.round),
        "steps": len(tape),
        "first_shop": bool(first_shop),
        "shop_decisions": int(shop_decisions),
        "pack_decisions": int(pack_decisions),
        "reorder_count": int(reorder_count),
        "tarot_target_count": int(tarot_target_count),
        "play_count": int(play_count),
        "discard_count": int(discard_count),
        "free_actions": int(free_actions),
        "final_phase": g.phase.value,
        "g_won": bool(g.won),
        "error": error_msg,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    return record, transitions


def _episode_seeds(seed_base: int, game_seed: str) -> tuple[int, int]:
    digest = hashlib.blake2b(f"{int(seed_base)}:{game_seed}".encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF, int.from_bytes(digest[8:], "little")


def _serialize_sd(state_dict: dict[str, torch.Tensor]) -> bytes:
    return pickle.dumps({k: v.detach().cpu().contiguous().numpy() for k, v in state_dict.items()}, protocol=pickle.HIGHEST_PROTOCOL)


def _worker_main(worker_id: int, conn: Connection, progressive_reward: bool) -> None:
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tactics = make_frozen_tactics()
        model = Stage6ActorCritic()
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
                    rec, trs = run_game_s6(
                        game_seed, model, tactics, sample=True,
                        progressive_reward=progressive_reward,
                        device=torch.device("cpu"), run_id=f"s6-{seed_base}-{game_seed}",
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


class S6RolloutPool:
    def __init__(self, workers: int, progressive_reward: bool) -> None:
        self.workers = int(workers)
        self._closed = False
        self._batch_id = 0
        self._synced = [0] * self.workers
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        ctx = mp.get_context("spawn")
        try:
            for wid in range(self.workers):
                pconn, cconn = ctx.Pipe(duplex=True)
                proc = ctx.Process(target=_worker_main, args=(wid, cconn, progressive_reward), name=f"s6-worker-{wid}")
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

    def collect(self, state_dict: dict[str, torch.Tensor], seeds: Sequence[str], seed_base: int, target: int) -> tuple[list[dict[str, Any]], int]:
        weights_bytes = _serialize_sd(state_dict)
        self._batch_id += 1
        bid = self._batch_id
        episodes, collected, consumed, total_seeds = [], 0, 0, len(seeds)
        while collected < target:
            rem = total_seeds - consumed
            if rem <= 0:
                raise RuntimeError(f"Exhausted seeds at collected={collected}/{target}")
            wave_n = _plan_wave_games(target - collected, collected, consumed, self.workers, rem)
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
                collected += len(ep["transitions"])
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


def ppo_update_s6(
    model: Stage6ActorCritic,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[S6Transition],
    advantages: np.ndarray,
    returns: np.ndarray,
    config: S6TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(transitions)
    adv = np.asarray(advantages, dtype=np.float32).copy()
    ret = np.asarray(returns, dtype=np.float32).copy()
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std(ddof=0) + 1e-8)
    old_lps = np.array([t.old_logp for t in transitions], dtype=np.float32)
    acts = np.array([t.action for t in transitions], dtype=np.int64)

    model.train()
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "grad_norm": 0.0}
    updates = 0
    for _ in range(config.epochs):
        order = rng.permutation(n)
        for start in range(0, n, config.minibatch):
            idxs = order[start : start + config.minibatch]
            batch = collate_s6([transitions[int(i)].feature for i in idxs], device)
            mb_a = torch.as_tensor(acts[idxs], dtype=torch.long, device=device)
            mb_olp = torch.as_tensor(old_lps[idxs], dtype=torch.float32, device=device)
            mb_adv = torch.as_tensor(adv[idxs], dtype=torch.float32, device=device)
            mb_ret = torch.as_tensor(ret[idxs], dtype=torch.float32, device=device)

            logits, values = model(batch)
            _, _, ent, new_lp = masked_categorical_stats(logits, batch["mask"], mb_a)
            assert new_lp is not None
            lr_t = new_lp - mb_olp
            ratio = torch.exp(lr_t)
            pl = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv).mean()
            vl = 0.5 * F.mse_loss(values, mb_ret)
            em = ent.mean()
            loss = pl + config.vf_coef * vl - config.ent_coef * em

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
            optimizer.step()

            stats["policy_loss"] += float(pl.item())
            stats["value_loss"] += float(vl.item())
            stats["entropy"] += float(em.item())
            stats["approx_kl"] += float(((ratio - 1.0) - lr_t).mean().item())
            stats["grad_norm"] += gn
            updates += 1
    return {k: v / max(1, updates) for k, v in stats.items()}


def save_s6_checkpoints(
    out_dir: Path,
    step: int,
    *,
    model: Stage6ActorCritic,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    update_rng: np.random.Generator,
    counters: dict[str, Any],
    seed_cursor: int,
    config: S6TrainConfig,
) -> tuple[Path, Path]:
    pol_path = out_dir / f"policy_{step:07d}.pt"
    res_path = out_dir / f"resume_{step:07d}.pt"
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _atomic_torch_save({"arm": config.arm, "step": int(step), "model_state": sd}, pol_path)
    _atomic_torch_save({
        "version": 1,
        "arm": config.arm,
        "step": int(step),
        "model_state": sd,
        "optimizer_state": _to_cpu_clone(optimizer.state_dict()),
        "rng_state": capture_rng_state(device, update_rng),
        "counters": dict(counters),
        "seed_cursor": int(seed_cursor),
        "config": config.to_dict(),
    }, res_path)
    return pol_path, res_path


def train_s6(config: S6TrainConfig) -> dict[str, Any]:
    if config.arm not in VALID_ARMS:
        raise ValueError(f"Invalid arm {config.arm!r}")
    device = torch.device(config.device)
    progressive_reward = config.arm == "s6c_prog"
    all_seeds = [str(s) for s in load_seeds(config.seeds)]
    seeds = all_seeds[config.seed_offset :]
    config.out.mkdir(parents=True, exist_ok=True)

    resume_ckpt = None
    set_deterministic(config.seed, device)
    model = Stage6ActorCritic()

    if config.resume is not None:
        rpath = resolve_resume_path(config.resume)
        resume_ckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        if resume_ckpt.get("arm") != config.arm:
            raise ValueError(f"Resume arm {resume_ckpt.get('arm')!r} != {config.arm!r}")
        model.load_state_dict(resume_ckpt["model_state"], strict=True)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_for_step(config.arm, 0, config.steps))
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        update_rng = np.random.default_rng(config.seed)
        counters = dict(resume_ckpt["counters"])
        seed_cursor = int(resume_ckpt["seed_cursor"])
    else:
        model.load_warm_start(config.build_ckpt, torch.device("cpu"))
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_for_step(config.arm, 0, config.steps))
        update_rng = np.random.default_rng(config.seed)
        counters = {
            "training_steps": 0,
            "collected_steps": 0,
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

    pool = S6RolloutPool(config.workers, progressive_reward=progressive_reward)
    if resume_ckpt is not None:
        restore_rng_state(resume_ckpt["rng_state"], device, update_rng)

    log_path = config.out / "train.jsonl"
    log_mode = "a" if resume_ckpt is not None and log_path.exists() else "w"
    elapsed_offset = float(counters.get("elapsed_sec", 0.0))
    t0 = time.perf_counter()

    try:
        with open(log_path, log_mode, encoding="utf-8") as log_fh:
            while int(counters["training_steps"]) < config.steps:
                cur_steps = int(counters["training_steps"])
                cur_lr = lr_for_step(config.arm, cur_steps, config.steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                next_ckpt = ((cur_steps // config.checkpoint_every) + 1) * config.checkpoint_every
                next_boundary = min(config.steps, next_ckpt)
                rem_to_boundary = next_boundary - cur_steps
                target = min(config.batch, rem_to_boundary)

                bt0 = time.perf_counter()
                cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                episodes, consumed = pool.collect(cpu_sd, seeds[seed_cursor:], config.seed + seed_cursor, target)
                seed_cursor += consumed

                all_trs: list[S6Transition] = []
                adv_parts, ret_parts = [], []
                for ep in episodes:
                    trs = ep["transitions"]
                    if not trs:
                        continue
                    e_adv, e_ret = compute_episode_gae(
                        [t.reward for t in trs], [t.old_value for t in trs],
                        gamma=config.gamma, gae_lambda=config.gae_lambda,
                    )
                    all_trs.extend(trs)
                    adv_parts.append(e_adv)
                    ret_parts.append(e_ret)

                collected = len(all_trs)
                used = min(collected, rem_to_boundary)
                used_trs = all_trs[:used]
                used_adv = np.concatenate(adv_parts, axis=0)[:used]
                used_ret = np.concatenate(ret_parts, axis=0)[:used]

                rollout_sec = time.perf_counter() - bt0
                ut0 = time.perf_counter()
                ppo_stats = ppo_update_s6(model, optimizer, used_trs, used_adv, used_ret, config, device, update_rng)
                update_sec = time.perf_counter() - ut0
                elapsed_sec = elapsed_offset + (time.perf_counter() - t0)

                counters["training_steps"] = cur_steps + used
                counters["collected_steps"] = int(counters["collected_steps"]) + collected
                counters["updates"] = int(counters["updates"]) + 1
                counters["episodes"] = int(counters["episodes"]) + len(episodes)
                counters["wins"] = int(counters["wins"]) + sum(1 for e in episodes if e["end_reason"] == "won")
                counters["losses"] = int(counters["losses"]) + sum(1 for e in episodes if e["end_reason"] == "lost")
                counters["truncated"] = int(counters["truncated"]) + sum(1 for e in episodes if e["end_reason"] == "truncated")
                counters["blinds"] = int(counters["blinds"]) + sum(e["blinds"] for e in episodes)
                counters["reorders"] = int(counters["reorders"]) + sum(e["reorders"] for e in episodes)
                counters["tarot_targets"] = int(counters["tarot_targets"]) + sum(e["tarot_targets"] for e in episodes)
                counters["elapsed_sec"] = elapsed_sec

                new_steps = int(counters["training_steps"])
                ckpt_name = None
                if new_steps == next_boundary:
                    counters["last_checkpoint_step"] = new_steps
                    pp, _ = save_s6_checkpoints(
                        config.out, new_steps, model=model, optimizer=optimizer, device=device,
                        update_rng=update_rng, counters=counters, seed_cursor=seed_cursor, config=config,
                    )
                    ckpt_name = pp.name

                ep_tot = int(counters["episodes"])
                sps = new_steps / elapsed_sec if elapsed_sec > 0 else 0.0
                row = {
                    "arm": config.arm,
                    "update": int(counters["updates"]),
                    "training_steps": new_steps,
                    "batch_used_steps": used,
                    "lr": round(cur_lr, 8),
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
                    "entropy": round(ppo_stats["entropy"], 6),
                    "checkpoint": ckpt_name,
                }
                log_fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                log_fh.flush()
                print(
                    f"{config.arm} step={new_steps}/{config.steps} lr={cur_lr:.2e} ep={ep_tot} "
                    f"wins={counters['wins']} blinds={row['mean_blinds']:.2f} reord={counters['reorders']} "
                    f"kl={row['approx_kl']:.4f} sps={sps:.1f}",
                    flush=True,
                )
    finally:
        pool.close()

    return {"arm": config.arm, "out": str(config.out), "seed_cursor": seed_cursor, "counters": dict(counters)}


def parse_args(argv: Sequence[str] | None = None) -> S6TrainConfig:
    ap = argparse.ArgumentParser(description="Stage 6 PPO trainer")
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--checkpoint-every", type=int, default=50_000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seed-offset", type=int, default=DEFAULT_SEED_OFFSET)
    ap.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    ap.add_argument("--build-ckpt", type=Path, default=DEFAULT_BUILD_CKPT)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ns = ap.parse_args(argv)
    return S6TrainConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> int:
    summary = train_s6(parse_args(argv))
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
