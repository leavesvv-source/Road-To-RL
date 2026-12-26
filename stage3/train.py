#!/usr/bin/env python3
"""Parallel synchronous clipped PPO trainer for Stage 3 Blue Deck Gold Stake."""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.ppo import (
    ActorCritic,
    DEFAULT_BC_CKPT,
    DEFAULT_INIT_DATA,
    DEFAULT_INIT_SPLITS,
    EXPLORE_COEF,
    EXPLORE_RUN_CAP,
    IGNORED_JOKER_KEYS,
    MAX_CONSECUTIVE_ZERO_CHOICE_GAMES,
    PPOConfig,
    Transition,
    VALID_ARMS,
    VALID_END_REASONS,
    compute_episode_gae,
    init_novelty_counts_from_train_split,
    load_seeds,
    novelty_decay_factor,
    ppo_update,
)

DEFAULT_SEEDS = Path("results/stage3/rl_seeds.json")
VALID_BUCKETS = frozenset({"1-2", "3-5", "6-8"})
RESUME_VERSION = 1


@dataclass
class TrainConfig:
    arm: str
    out: Path
    device: str = "cpu"
    workers: int = 6
    steps: int = 1_000_000
    batch: int = 4096
    checkpoint_every: int = 50_000
    resume: Path | None = None
    seed: int = 17
    seeds: Path = DEFAULT_SEEDS
    bc_ckpt: Path = DEFAULT_BC_CKPT
    init_data: Path = DEFAULT_INIT_DATA
    init_splits: Path = DEFAULT_INIT_SPLITS
    zero_init_novelty: bool = False
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 256
    max_grad_norm: float = 0.5

    def to_ppo_config(self) -> PPOConfig:
        return PPOConfig(
            arm=self.arm,
            seeds=self.seeds,
            out=self.out,
            steps=self.steps,
            batch=self.batch,
            seed=self.seed,
            bc_ckpt=self.bc_ckpt,
            init_data=self.init_data,
            init_splits=self.init_splits,
            zero_init_novelty=self.zero_init_novelty,
            clip_eps=self.clip_eps,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            ent_coef=self.ent_coef,
            vf_coef=self.vf_coef,
            lr=self.lr,
            epochs=self.epochs,
            minibatch=self.minibatch,
            max_grad_norm=self.max_grad_norm,
        )

    def validate(self) -> None:
        self.to_ppo_config().validate()
        if isinstance(self.workers, bool) or self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers!r}")
        if isinstance(self.checkpoint_every, bool) or self.checkpoint_every < 1:
            raise ValueError(f"checkpoint_every must be >= 1, got {self.checkpoint_every!r}")
        dev = torch.device(self.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {self.device!r} but CUDA is unavailable")

    def to_dict(self) -> dict[str, Any]:
        return {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(self).items()
        }


def set_deterministic(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, CPU and CUDA RNGs without strict CUDA-crashing flags."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_actor_critic(
    config: TrainConfig, device: torch.device
) -> tuple[ActorCritic, torch.optim.Adam]:
    """Initialize ActorCritic on CPU for cross-device/arm parity, then move to device."""
    set_deterministic(config.seed, device)
    model = ActorCritic()
    model.load_bc_checkpoint(config.bc_ckpt, torch.device("cpu"))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    return model, optimizer


def normalize_bucket_pair(bucket: Any, pair: Any) -> tuple[str, tuple[str, str]]:
    """Validate and canonicalize an (ante_bucket, unordered_joker_pair) key."""
    if not isinstance(bucket, str) or bucket not in VALID_BUCKETS:
        raise ValueError(f"Invalid ante bucket {bucket!r}; expected one of {sorted(VALID_BUCKETS)}")
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"Invalid joker pair {pair!r}; expected 2-sequence of strings")
    raw_a, raw_b = pair[0], pair[1]
    if not isinstance(raw_a, str) or not isinstance(raw_b, str):
        raise ValueError(f"Joker pair elements must be str, got {pair!r}")
    a, b = raw_a.strip(), raw_b.strip()
    if a in IGNORED_JOKER_KEYS or b in IGNORED_JOKER_KEYS:
        raise ValueError(f"Joker pair contains ignored/empty key: {pair!r}")
    norm_pair = (a, b) if a <= b else (b, a)
    return bucket, norm_pair


def normalize_novelty_counts(raw: Any) -> dict[tuple[str, tuple[str, str]], int]:
    """Normalize novelty count keys, types, and deterministic sorted insertion order."""
    items: list[tuple[tuple[str, tuple[str, str]], int]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if not isinstance(k, (tuple, list)) or len(k) != 2:
                raise ValueError(f"Invalid novelty key {k!r}")
            bp = normalize_bucket_pair(k[0], k[1])
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"Invalid novelty count {v!r} for key {k!r}")
            items.append((bp, int(v)))
    elif isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise ValueError(f"Invalid serialized novelty entry {entry!r}")
            bp = normalize_bucket_pair(entry[0], entry[1])
            v = entry[2]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"Invalid novelty count {v!r} in entry {entry!r}")
            items.append((bp, int(v)))
    else:
        raise TypeError(f"Unsupported novelty counts container: {type(raw).__name__}")

    merged: dict[tuple[str, tuple[str, str]], int] = {}
    for bp, count in items:
        merged[bp] = merged.get(bp, 0) + count
    return {bp: merged[bp] for bp in sorted(merged)}


def serialize_novelty_counts(
    counts: dict[tuple[str, tuple[str, str]], int]
) -> list[tuple[str, tuple[str, str], int]]:
    return [(bp[0], bp[1], int(counts[bp])) for bp in sorted(counts)]


def apply_episode_exploration(
    ep: dict[str, Any],
    *,
    arm: str,
    ep_step_base: int,
    total_steps: int,
    novelty_counts: dict[tuple[str, tuple[str, str]], int],
) -> tuple[list[Transition], dict[str, Any]]:
    """Validate an episode, apply explore bonus in transition order, update prior counts."""
    if not isinstance(ep, dict):
        raise TypeError(f"Rollout episode must be a dict, got {type(ep).__name__}")

    end_reason = ep.get("end_reason")
    if end_reason not in VALID_END_REASONS:
        raise RuntimeError(f"Unexpected end_reason from rollout: {end_reason!r}")

    raw_transitions = ep.get("transitions")
    if not isinstance(raw_transitions, list):
        raise TypeError(f"Episode 'transitions' must be a list, got {type(raw_transitions).__name__}")

    transitions: list[Transition] = []
    for idx, tr in enumerate(raw_transitions):
        if not isinstance(tr, Transition):
            raise TypeError(f"transitions[{idx}] must be stage2.ppo.Transition, got {type(tr).__name__}")
        if float(tr.explore_bonus) != 0.0:
            raise ValueError(
                f"Rollout transition[{idx}] must not include explore_bonus, got {tr.explore_bonus}"
            )
        r = float(tr.reward)
        br = float(tr.blind_reward)
        wr = float(tr.win_reward)
        lp = float(tr.old_logp)
        val = float(tr.old_value)
        if not (
            math.isfinite(r)
            and math.isfinite(br)
            and math.isfinite(wr)
            and math.isfinite(lp)
            and math.isfinite(val)
        ):
            raise FloatingPointError(f"Non-finite rollout transition fields at index {idx}")
        transitions.append(
            Transition(
                feature=tr.feature,
                action=int(tr.action),
                old_logp=lp,
                old_value=val,
                reward=r,
                blind_reward=br,
                win_reward=wr,
                explore_bonus=0.0,
            )
        )

    blinds = int(ep.get("blinds", 0))
    ante = int(ep.get("ante", 1))
    ep_blind_reward = sum(tr.blind_reward for tr in transitions)
    ep_win_reward = sum(tr.win_reward for tr in transitions)
    ep_env_reward = sum(tr.reward for tr in transitions)
    ep_explore_bonus = 0.0
    ep_seen_bucket_pairs: set[tuple[str, tuple[str, str]]] = set()

    if arm == "explore":
        raw_pairs = ep.get("pairs", [])
        if not isinstance(raw_pairs, (list, tuple)):
            raise TypeError(f"Episode 'pairs' must be a sequence, got {type(raw_pairs).__name__}")

        norm_entries: list[tuple[int, str, tuple[str, str]]] = []
        n_tr = len(transitions)
        for entry in raw_pairs:
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise ValueError(f"Invalid pair entry {entry!r}; expected (transition_index, bucket, pair)")
            t_idx, raw_bucket, raw_pair = entry
            if isinstance(t_idx, bool) or not isinstance(t_idx, int):
                raise ValueError(f"transition_index must be int, got {t_idx!r}")
            if t_idx < -1 or t_idx >= n_tr:
                raise ValueError(
                    f"transition_index {t_idx} out of range for episode with {n_tr} transitions"
                )
            bucket, norm_pair = normalize_bucket_pair(raw_bucket, raw_pair)
            norm_entries.append((t_idx, bucket, norm_pair))

        norm_entries.sort()
        for t_idx, group_iter in itertools.groupby(norm_entries, key=lambda x: x[0]):
            new_bps: list[tuple[str, tuple[str, str]]] = []
            for _, bucket, norm_pair in group_iter:
                bp = (bucket, norm_pair)
                if bp not in ep_seen_bucket_pairs:
                    ep_seen_bucket_pairs.add(bp)
                    new_bps.append(bp)
            if t_idx < 0 or not new_bps:
                continue

            inv_sqrt_mean = sum(
                1.0 / math.sqrt(1.0 + float(novelty_counts.get(bp, 0)))
                for bp in new_bps
            ) / float(len(new_bps))
            raw_bonus = EXPLORE_COEF * inv_sqrt_mean
            step_idx = ep_step_base + t_idx
            decay = novelty_decay_factor(step_idx, total_steps)
            remaining_cap = max(0.0, EXPLORE_RUN_CAP - ep_explore_bonus)
            applied = min(raw_bonus * decay, remaining_cap)
            if not math.isfinite(applied) or applied < 0.0:
                raise FloatingPointError(f"Invalid explore bonus: {applied}")

            transitions[t_idx].reward += applied
            transitions[t_idx].explore_bonus += applied
            ep_explore_bonus += applied

        # Prior episodes only: increment novelty counts after finishing this episode.
        for bp in sorted(ep_seen_bucket_pairs):
            novelty_counts[bp] = novelty_counts.get(bp, 0) + 1

    ep_total_reward = sum(tr.reward for tr in transitions)
    ep_stat = {
        "end_reason": str(end_reason),
        "choices": len(transitions),
        "blinds": blinds,
        "ante": ante,
        "total_reward": float(ep_total_reward),
        "env_reward": float(ep_env_reward),
        "blind_reward": float(ep_blind_reward),
        "win_reward": float(ep_win_reward),
        "explore_bonus": float(ep_explore_bonus),
        "novel_bucket_pairs_seen": len(ep_seen_bucket_pairs),
    }
    return transitions, ep_stat


def _to_cpu_clone(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_clone(v) for v in obj)
    return obj


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def capture_rng_state(
    device: torch.device, update_rng: np.random.Generator
) -> dict[str, Any]:
    cuda_state = None
    cuda_all = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state(device).cpu().clone()
        cuda_all = [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu().clone(),
        "torch_cuda": cuda_state,
        "torch_cuda_all": cuda_all,
        "update_rng": update_rng.bit_generator.state,
    }


def restore_rng_state(
    rng_state: dict[str, Any],
    device: torch.device,
    update_rng: np.random.Generator,
) -> None:
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"].cpu().to(torch.uint8))
    if device.type == "cuda" and torch.cuda.is_available():
        if rng_state.get("torch_cuda") is not None:
            torch.cuda.set_rng_state(
                rng_state["torch_cuda"].cpu().to(torch.uint8), device=device
            )
        elif rng_state.get("torch_cuda_all") is not None:
            states = [s.cpu().to(torch.uint8) for s in rng_state["torch_cuda_all"]]
            if len(states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(states)
    update_rng.bit_generator.state = rng_state["update_rng"]


def save_checkpoints(
    out_dir: Path,
    step: int,
    *,
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    update_rng: np.random.Generator,
    novelty_counts: dict[tuple[str, tuple[str, str]], int],
    novelty_init_meta: dict[str, Any],
    counters: dict[str, Any],
    seed_cursor: int,
    config: TrainConfig,
) -> tuple[Path, Path]:
    policy_path = out_dir / f"policy_{step:07d}.pt"
    resume_path = out_dir / f"resume_{step:07d}.pt"

    scorer_state = {
        k: v.detach().cpu().clone() for k, v in model.scorer.state_dict().items()
    }
    _atomic_torch_save({"model_state": scorer_state}, policy_path)

    full_model_state = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    resume_payload = {
        "version": RESUME_VERSION,
        "step": int(step),
        "model_state": full_model_state,
        "optimizer_state": _to_cpu_clone(optimizer.state_dict()),
        "rng_state": capture_rng_state(device, update_rng),
        "novelty_counts": serialize_novelty_counts(novelty_counts),
        "novelty_init_meta": dict(novelty_init_meta),
        "counters": dict(counters),
        "seed_cursor": int(seed_cursor),
        "config": config.to_dict(),
    }
    _atomic_torch_save(resume_payload, resume_path)
    return policy_path, resume_path


def resolve_resume_path(resume: Path) -> Path:
    if resume.is_file():
        return resume
    if resume.is_dir():
        candidates = sorted(resume.glob("resume_*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No resume_*.pt checkpoints found in directory: {resume}")
        return candidates[-1]
    raise FileNotFoundError(f"Resume checkpoint not found: {resume}")


def load_resume_checkpoint(resume_path: Path) -> dict[str, Any]:
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid resume checkpoint format: {resume_path}")
    required = {
        "model_state",
        "optimizer_state",
        "rng_state",
        "novelty_counts",
        "counters",
        "seed_cursor",
        "config",
    }
    missing = required - set(ckpt.keys())
    if missing:
        raise ValueError(f"Resume checkpoint {resume_path} missing keys: {sorted(missing)}")
    return ckpt


def _load_unique_seed_strings(seeds_path: Path) -> list[str]:
    raw = load_seeds(seeds_path)
    seeds = [str(s) for s in raw]
    if any(not s for s in seeds):
        raise ValueError(f"Empty seed entry in {seeds_path}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seed entries detected in {seeds_path}")
    return seeds


def _default_pool_factory(workers: int) -> Any:
    from stage3.rollout import RolloutPool

    return RolloutPool(workers)


def train(
    config: TrainConfig,
    *,
    pool: Any | None = None,
    pool_factory: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    config.validate()
    device = torch.device(config.device)
    ppo_config = config.to_ppo_config()
    seeds = _load_unique_seed_strings(config.seeds)
    config.out.mkdir(parents=True, exist_ok=True)

    resume_ckpt: dict[str, Any] | None = None
    novelty_counts: dict[tuple[str, tuple[str, str]], int] = {}
    novelty_init_meta: dict[str, Any]
    counters: dict[str, Any]

    if config.resume is not None:
        resume_path = resolve_resume_path(config.resume)
        resume_ckpt = load_resume_checkpoint(resume_path)
        ckpt_arm = (resume_ckpt.get("config") or {}).get("arm")
        if ckpt_arm is not None and ckpt_arm != config.arm:
            raise ValueError(
                f"Resume checkpoint arm {ckpt_arm!r} does not match requested arm {config.arm!r}"
            )
        set_deterministic(config.seed, device)
        model = ActorCritic().to(device)
        model.load_state_dict(resume_ckpt["model_state"], strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        update_rng = np.random.default_rng(config.seed)
        novelty_counts = normalize_novelty_counts(resume_ckpt["novelty_counts"])
        novelty_init_meta = dict(
            resume_ckpt.get("novelty_init_meta") or {"mode": "resumed"}
        )
        counters = dict(resume_ckpt["counters"])
        seed_cursor = int(resume_ckpt["seed_cursor"])
        if int(counters["training_steps"]) > config.steps:
            raise ValueError(
                f"Resume checkpoint training_steps={counters['training_steps']} exceeds target steps={config.steps}"
            )
    else:
        model, optimizer = build_actor_critic(config, device)
        update_rng = np.random.default_rng(config.seed)
        if config.arm == "explore":
            if config.zero_init_novelty:
                novelty_init_meta = {
                    "mode": "zero",
                    "train_runs": 0,
                    "unique_bucket_pairs": 0,
                }
            else:
                raw_counts, novelty_init_meta = init_novelty_counts_from_train_split(
                    config.init_data, config.init_splits
                )
                novelty_counts = normalize_novelty_counts(raw_counts)
        else:
            novelty_init_meta = {
                "mode": "disabled",
                "train_runs": 0,
                "unique_bucket_pairs": 0,
            }
        counters = {
            "training_steps": 0,
            "collected_steps": 0,
            "updates": 0,
            "episodes": 0,
            "wins": 0,
            "losses": 0,
            "truncated": 0,
            "blinds": 0,
            "ante_sum": 0,
            "reward": 0.0,
            "env_reward": 0.0,
            "blind_reward": 0.0,
            "win_reward": 0.0,
            "explore_bonus": 0.0,
            "elapsed_sec": 0.0,
            "last_checkpoint_step": 0,
        }
        seed_cursor = 0

    log_path = config.out / "train.jsonl"
    log_mode = "a" if resume_ckpt is not None and log_path.exists() else "w"
    checkpoints_written: list[str] = []

    if pool is None:
        factory = pool_factory if pool_factory is not None else _default_pool_factory
        active_pool = factory(config.workers)
    else:
        active_pool = pool

    # Restore exact RNG state AFTER pool creation so worker spawn cannot perturb RNG.
    if resume_ckpt is not None:
        restore_rng_state(resume_ckpt["rng_state"], device, update_rng)

    elapsed_offset = float(counters.get("elapsed_sec", 0.0))
    t0 = time.perf_counter()

    try:
        with open(log_path, log_mode, encoding="utf-8") as log_fh:
            while int(counters["training_steps"]) < config.steps:
                training_steps = int(counters["training_steps"])
                next_ckpt = (
                    (training_steps // config.checkpoint_every) + 1
                ) * config.checkpoint_every
                next_boundary = min(config.steps, next_ckpt)
                remaining_to_boundary = next_boundary - training_steps
                target = min(config.batch, remaining_to_boundary)

                batch_t0 = time.perf_counter()
                cpu_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

                batch_transitions: list[Transition] = []
                batch_adv_parts: list[np.ndarray] = []
                batch_ret_parts: list[np.ndarray] = []
                batch_ep_stats: list[dict[str, Any]] = []
                consecutive_zero_choice = 0

                while len(batch_transitions) == 0:
                    if seed_cursor >= len(seeds):
                        raise RuntimeError(
                            f"Exhausted seed pool ({len(seeds)} seeds) at "
                            f"training_steps={training_steps}/{config.steps}; cycling is disabled"
                        )
                    remaining_seeds = seeds[seed_cursor:]
                    seed_base = config.seed + seed_cursor
                    episodes, consumed_game_count = active_pool.collect(
                        cpu_state, remaining_seeds, seed_base, target
                    )
                    if (
                        isinstance(consumed_game_count, bool)
                        or not isinstance(consumed_game_count, int)
                        or consumed_game_count < 0
                        or consumed_game_count > len(remaining_seeds)
                    ):
                        raise RuntimeError(
                            f"Invalid consumed_game_count={consumed_game_count!r} "
                            f"for len(remaining_seeds)={len(remaining_seeds)}"
                        )
                    if consumed_game_count == 0 and not episodes:
                        raise RuntimeError(
                            "RolloutPool.collect made no progress (0 games, 0 episodes)"
                        )
                    seed_cursor += consumed_game_count

                    for ep in episodes:
                        ep_step_base = training_steps + len(batch_transitions)
                        ep_trs, ep_stat = apply_episode_exploration(
                            ep,
                            arm=config.arm,
                            ep_step_base=ep_step_base,
                            total_steps=config.steps,
                            novelty_counts=novelty_counts,
                        )
                        batch_ep_stats.append(ep_stat)
                        if ep_trs:
                            consecutive_zero_choice = 0
                            ep_adv, ep_ret = compute_episode_gae(
                                [tr.reward for tr in ep_trs],
                                [tr.old_value for tr in ep_trs],
                                gamma=config.gamma,
                                gae_lambda=config.gae_lambda,
                            )
                            batch_transitions.extend(ep_trs)
                            batch_adv_parts.append(ep_adv)
                            batch_ret_parts.append(ep_ret)
                        else:
                            consecutive_zero_choice += 1
                            if consecutive_zero_choice >= MAX_CONSECUTIVE_ZERO_CHOICE_GAMES:
                                raise RuntimeError(
                                    f"Collected 0 shop/pack choices across {consecutive_zero_choice} consecutive games"
                                )

                rollout_sec = time.perf_counter() - batch_t0
                collected_steps = len(batch_transitions)
                used_steps = min(collected_steps, remaining_to_boundary)

                all_adv = np.concatenate(batch_adv_parts, axis=0)
                all_ret = np.concatenate(batch_ret_parts, axis=0)
                used_transitions = batch_transitions[:used_steps]
                used_adv = all_adv[:used_steps]
                used_ret = all_ret[:used_steps]

                upd_t0 = time.perf_counter()
                ppo_stats = ppo_update(
                    model=model,
                    optimizer=optimizer,
                    transitions=used_transitions,
                    advantages=used_adv,
                    returns=used_ret,
                    config=ppo_config,
                    device=device,
                    rng=update_rng,
                )
                update_sec = time.perf_counter() - upd_t0
                batch_sec = time.perf_counter() - batch_t0
                elapsed_sec = elapsed_offset + (time.perf_counter() - t0)

                b_episodes = len(batch_ep_stats)
                b_wins = sum(1 for e in batch_ep_stats if e["end_reason"] == "won")
                b_losses = sum(1 for e in batch_ep_stats if e["end_reason"] == "lost")
                b_trunc = sum(1 for e in batch_ep_stats if e["end_reason"] == "truncated")
                b_blinds = sum(e["blinds"] for e in batch_ep_stats)
                b_ante = sum(e["ante"] for e in batch_ep_stats)
                b_reward = sum(e["total_reward"] for e in batch_ep_stats)
                b_env_reward = sum(e["env_reward"] for e in batch_ep_stats)
                b_blind_reward = sum(e["blind_reward"] for e in batch_ep_stats)
                b_win_reward = sum(e["win_reward"] for e in batch_ep_stats)
                b_bonus = sum(e["explore_bonus"] for e in batch_ep_stats)

                counters["training_steps"] = training_steps + used_steps
                counters["collected_steps"] = int(counters["collected_steps"]) + collected_steps
                counters["updates"] = int(counters["updates"]) + 1
                counters["episodes"] = int(counters["episodes"]) + b_episodes
                counters["wins"] = int(counters["wins"]) + b_wins
                counters["losses"] = int(counters["losses"]) + b_losses
                counters["truncated"] = int(counters["truncated"]) + b_trunc
                counters["blinds"] = int(counters["blinds"]) + b_blinds
                counters["ante_sum"] = int(counters["ante_sum"]) + b_ante
                counters["reward"] = float(counters["reward"]) + b_reward
                counters["env_reward"] = float(counters["env_reward"]) + b_env_reward
                counters["blind_reward"] = float(counters["blind_reward"]) + b_blind_reward
                counters["win_reward"] = float(counters["win_reward"]) + b_win_reward
                counters["explore_bonus"] = float(counters["explore_bonus"]) + b_bonus
                counters["elapsed_sec"] = elapsed_sec

                cur_steps = int(counters["training_steps"])
                checkpoint_name: str | None = None
                if cur_steps == next_boundary:
                    counters["last_checkpoint_step"] = cur_steps
                    policy_path, _ = save_checkpoints(
                        config.out,
                        cur_steps,
                        model=model,
                        optimizer=optimizer,
                        device=device,
                        update_rng=update_rng,
                        novelty_counts=novelty_counts,
                        novelty_init_meta=novelty_init_meta,
                        counters=counters,
                        seed_cursor=seed_cursor,
                        config=config,
                    )
                    checkpoint_name = policy_path.name
                    checkpoints_written.append(str(policy_path))

                ep_total = int(counters["episodes"])
                mean_blinds = counters["blinds"] / ep_total if ep_total else 0.0
                mean_reward = counters["reward"] / ep_total if ep_total else 0.0
                throughput = cur_steps / elapsed_sec if elapsed_sec > 0.0 else 0.0

                log_row = {
                    "arm": config.arm,
                    "update": int(counters["updates"]),
                    "training_steps": cur_steps,
                    "target_steps": config.steps,
                    "collected_steps": int(counters["collected_steps"]),
                    "batch_used_steps": used_steps,
                    "batch_collected_steps": collected_steps,
                    "episodes": ep_total,
                    "rollouts": ep_total,
                    "batch_episodes": b_episodes,
                    "seed_cursor": seed_cursor,
                    "wins": int(counters["wins"]),
                    "losses": int(counters["losses"]),
                    "truncated": int(counters["truncated"]),
                    "win_rate": round(counters["wins"] / ep_total, 6) if ep_total else 0.0,
                    "blinds": int(counters["blinds"]),
                    "mean_blinds": round(mean_blinds, 6),
                    "batch_mean_blinds": round(b_blinds / b_episodes, 6) if b_episodes else 0.0,
                    "reward": round(float(counters["reward"]), 6),
                    "mean_reward": round(mean_reward, 6),
                    "batch_mean_reward": round(b_reward / b_episodes, 6) if b_episodes else 0.0,
                    "env_reward": round(float(counters["env_reward"]), 6),
                    "explore_bonus": round(float(counters["explore_bonus"]), 6),
                    "batch_explore_bonus": round(b_bonus, 6),
                    "novelty_pairs": len(novelty_counts),
                    "throughput": round(throughput, 4),
                    "batch_steps_per_sec": round(used_steps / batch_sec, 4) if batch_sec > 0.0 else 0.0,
                    "elapsed": round(elapsed_sec, 4),
                    "rollout_sec": round(rollout_sec, 4),
                    "update_sec": round(update_sec, 4),
                    "approx_kl": round(float(ppo_stats["approx_kl"]), 6),
                    "policy_loss": round(float(ppo_stats["policy_loss"]), 6),
                    "value_loss": round(float(ppo_stats["value_loss"]), 6),
                    "entropy": round(float(ppo_stats["entropy"]), 6),
                    "clip_frac": round(float(ppo_stats["clip_frac"]), 6),
                    "grad_norm": round(float(ppo_stats["grad_norm"]), 6),
                    "checkpoint": checkpoint_name,
                    "timestamp": round(time.time(), 3),
                }
                log_fh.write(json.dumps(log_row, separators=(",", ":"), allow_nan=False) + "\n")
                log_fh.flush()

                print(
                    f"{config.arm} step={cur_steps}/{config.steps} ep={ep_total} "
                    f"wins={counters['wins']} blinds={mean_blinds:.2f} rew={mean_reward:.3f} "
                    f"kl={ppo_stats['approx_kl']:.4f} sps={throughput:.1f} elapsed={elapsed_sec:.1f}s",
                    flush=True,
                )
    finally:
        active_pool.close()

    return {
        "arm": config.arm,
        "out": str(config.out),
        "log_path": str(log_path),
        "seed_cursor": seed_cursor,
        "novelty_init_meta": novelty_init_meta,
        "novelty_pairs": len(novelty_counts),
        "checkpoints": checkpoints_written,
        "counters": dict(counters),
    }


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    ap = argparse.ArgumentParser(
        description="Stage 3 parallel clipped PPO trainer for Blue Deck Gold Stake."
    )
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--checkpoint-every", type=int, default=50_000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    ap.add_argument("--bc-ckpt", type=Path, default=DEFAULT_BC_CKPT)
    ap.add_argument("--init-data", type=Path, default=DEFAULT_INIT_DATA)
    ap.add_argument("--init-splits", type=Path, default=DEFAULT_INIT_SPLITS)
    ap.add_argument("--zero-init-novelty", action="store_true")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ns = ap.parse_args(argv)
    return TrainConfig(
        arm=ns.arm,
        device=ns.device,
        workers=ns.workers,
        steps=ns.steps,
        batch=ns.batch,
        checkpoint_every=ns.checkpoint_every,
        out=ns.out,
        resume=ns.resume,
        seed=ns.seed,
        seeds=ns.seeds,
        bc_ckpt=ns.bc_ckpt,
        init_data=ns.init_data,
        init_splits=ns.init_splits,
        zero_init_novelty=ns.zero_init_novelty,
        clip_eps=ns.clip_eps,
        gamma=ns.gamma,
        gae_lambda=ns.gae_lambda,
        ent_coef=ns.ent_coef,
        vf_coef=ns.vf_coef,
        lr=ns.lr,
        epochs=ns.epochs,
        minibatch=ns.minibatch,
        max_grad_norm=ns.max_grad_norm,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    summary = train(cfg)
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
