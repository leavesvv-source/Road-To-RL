#!/usr/bin/env python3
"""Clipped PPO fine-tuning for Blue Deck Gold Stake shop/pack policy."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gzip
import itertools
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from bc_pilot import CAND_DIM, CandidateScorer, STATE_DIM, VALID_SPLITS, collate

BLIND_REWARD = 0.05
WIN_REWARD = 1.0
EXPLORE_COEF = 0.02
EXPLORE_RUN_CAP = 0.10
EXPLORE_DECAY_START_FRAC = 0.70
VALID_ARMS = ("plain", "explore")
VALID_END_REASONS = ("won", "lost", "truncated")
IGNORED_JOKER_KEYS = frozenset({"", "__none__", "__face_down__", "__unknown__"})
DEFAULT_BC_CKPT = Path("results/pilot17/bc_pilot_seed17_best.pt")
DEFAULT_INIT_DATA = Path("data/blue-8/shop_pack.jsonl.gz")
DEFAULT_INIT_SPLITS = Path("results/groups.json")
MAX_CONSECUTIVE_ZERO_CHOICE_GAMES = 200


@dataclass
class Transition:
    feature: tuple[Any, ...]
    action: int
    old_logp: float
    old_value: float
    reward: float = 0.0
    blind_reward: float = 0.0
    win_reward: float = 0.0
    explore_bonus: float = 0.0


@dataclass
class PPOConfig:
    arm: str
    seeds: Path
    out: Path
    steps: int = 8192
    batch: int = 1024
    seed: int = 17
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
    minibatch: int = 128
    max_grad_norm: float = 0.5

    def validate(self) -> None:
        if self.arm not in VALID_ARMS:
            raise ValueError(f"arm must be one of {VALID_ARMS}, got {self.arm!r}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.batch < 1:
            raise ValueError(f"batch must be >= 1, got {self.batch}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.minibatch < 1:
            raise ValueError(f"minibatch must be >= 1, got {self.minibatch}")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not (0.0 <= self.gae_lambda <= 1.0):
            raise ValueError(f"gae_lambda must be in [0, 1], got {self.gae_lambda}")
        if self.clip_eps <= 0.0:
            raise ValueError(f"clip_eps must be > 0, got {self.clip_eps}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")


def set_deterministic_cpu(seed: int) -> None:
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ante_bucket(ante: int) -> str:
    if isinstance(ante, bool) or not isinstance(ante, int):
        raise ValueError(f"ante must be an int, got {ante!r}")
    if ante <= 2:
        return "1-2"
    if ante <= 5:
        return "3-5"
    return "6-8"


def extract_joker_pairs(joker_keys: Sequence[Any] | None) -> set[tuple[str, str]]:
    if not joker_keys:
        return set()
    valid = sorted(
        k.strip()
        for k in joker_keys
        if isinstance(k, str) and k.strip() not in IGNORED_JOKER_KEYS
    )
    if len(valid) < 2:
        return set()
    return set(itertools.combinations(valid, 2))


def novelty_decay_factor(step_idx: int, total_steps: int) -> float:
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    decay_start = EXPLORE_DECAY_START_FRAC * float(total_steps)
    if step_idx <= decay_start:
        return 1.0
    if step_idx >= total_steps:
        return 0.0
    denom = float(total_steps) - decay_start
    if denom <= 0.0:
        return 0.0
    return max(0.0, min(1.0, (float(total_steps) - float(step_idx)) / denom))


def init_novelty_counts_from_train_split(
    data_path: Path, splits_path: Path
) -> tuple[dict[tuple[str, tuple[str, str]], int], dict[str, Any]]:
    """Initialize per-(ante_bucket, joker_pair) run counts from train split only.

    Uses only the first shop observation per (run_id, round) in the training split,
    counting each (ante_bucket, joker_pair) at most once per training run.
    Never reads val or imitation_test observations into novelty counts.
    """
    if not splits_path.exists():
        raise FileNotFoundError(f"splits file not found: {splits_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"data file not found: {data_path}")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(splits, dict) or not splits or not set(splits.values()) <= VALID_SPLITS:
        raise ValueError("splits must be a non-empty JSON dict mapping run_id to train/val/imitation_test")

    seen_run_rounds: set[tuple[str, int]] = set()
    run_bucket_pairs: dict[str, set[tuple[str, tuple[str, str]]]] = {}
    train_runs_seen: set[str] = set()
    skipped_non_train = 0

    opener = gzip.open if str(data_path).endswith(".gz") else open
    with opener(data_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = row.get("run_id")
            sp = splits.get(rid)
            if sp is None:
                raise ValueError(f"run_id {rid!r} missing from splits")
            if sp != "train":
                skipped_non_train += 1
                continue
            train_runs_seen.add(str(rid))
            if row.get("phase") != "shop":
                continue
            obs = row.get("observation")
            if not isinstance(obs, dict):
                raise ValueError(f"invalid observation in train row for run_id={rid!r}")
            game = obs.get("game") or {}
            round_num = int(game.get("round", 0))
            rr_key = (str(rid), round_num)
            if rr_key in seen_run_rounds:
                continue
            seen_run_rounds.add(rr_key)

            bucket = ante_bucket(int(game.get("ante", 1)))
            jokers = obs.get("jokers") or []
            visible_keys = [
                str(j.get("key"))
                for j in jokers
                if isinstance(j, dict) and not j.get("face_down") and j.get("key")
            ]
            pairs = extract_joker_pairs(visible_keys)
            if pairs:
                acc = run_bucket_pairs.setdefault(str(rid), set())
                for pair in pairs:
                    acc.add((bucket, pair))

    counts: dict[tuple[str, tuple[str, str]], int] = {}
    for bp_set in run_bucket_pairs.values():
        for bp in bp_set:
            counts[bp] = counts.get(bp, 0) + 1

    meta = {
        "mode": "train_split",
        "data_path": str(data_path),
        "splits_path": str(splits_path),
        "train_runs": len(train_runs_seen),
        "train_first_shop_rounds": len(seen_run_rounds),
        "unique_bucket_pairs": len(counts),
        "total_pair_run_occurrences": sum(counts.values()),
        "skipped_non_train_rows": skipped_non_train,
    }
    return counts, meta


def load_seeds(seeds_path: Path) -> list[Any]:
    if not seeds_path.exists():
        raise FileNotFoundError(f"seeds file not found: {seeds_path}")
    raw = json.loads(seeds_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("seeds", "rl_seeds", "train_seeds"):
            if key in raw:
                raw = raw[key]
                break
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"seeds JSON must contain a non-empty list, got {type(raw).__name__}")
    for s in raw:
        if isinstance(s, bool) or not isinstance(s, (int, str)):
            raise ValueError(f"invalid seed entry {s!r}; expected int or str")
    return raw


class ActorCritic(nn.Module):
    """Wraps bc_pilot.CandidateScorer with a value head on pooled state/context."""

    def __init__(self) -> None:
        super().__init__()
        self.scorer = CandidateScorer()
        state_dim = STATE_DIM + 8 + 32
        cand_dim = CAND_DIM + 16 + 32
        self.value_head = nn.Sequential(
            nn.Linear(state_dim + cand_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.value_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.value_head[0].bias)
        nn.init.orthogonal_(self.value_head[2].weight, gain=0.01)
        nn.init.zeros_(self.value_head[2].bias)

    def load_bc_checkpoint(self, ckpt_path: Path, device: torch.device) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"BC checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(f"BC checkpoint missing 'model_state': {ckpt_path}")
        self.scorer.load_state_dict(ckpt["model_state"], strict=True)

    def forward(
        self,
        s_num: torch.Tensor,
        p_id: torch.Tensor,
        o_ids: torch.Tensor,
        c_num: torch.Tensor,
        c_kind: torch.Tensor,
        c_key: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o_cnt = (o_ids != 0).sum(dim=1, keepdim=True).clamp(min=1)
        s = torch.cat(
            [s_num, self.scorer.pack_emb(p_id), self.scorer.key_emb(o_ids).sum(dim=1) / o_cnt],
            dim=-1,
        )
        c = torch.cat(
            [c_num, self.scorer.kind_emb(c_kind), self.scorer.key_emb(c_key)],
            dim=-1,
        )
        logits = (
            self.scorer.mlp(torch.cat([s.unsqueeze(1).expand(-1, c.size(1), -1), c], dim=-1))
            .squeeze(-1)
            .masked_fill(~mask, -1e9)
        )
        m = mask.unsqueeze(-1).to(c.dtype)
        c_cnt = m.sum(dim=1).clamp(min=1.0)
        c_pooled = (c * m).sum(dim=1) / c_cnt
        values = self.value_head(torch.cat([s, c_pooled], dim=-1)).squeeze(-1)
        return logits, values


def _check_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite values detected in {name}")


def masked_categorical_stats(
    logits: torch.Tensor,
    mask: torch.Tensor,
    actions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Numerically stable masked categorical distribution statistics."""
    if logits.ndim != 2 or mask.shape != logits.shape:
        raise ValueError(f"shape mismatch: logits={tuple(logits.shape)} mask={tuple(mask.shape)}")
    mask_bool = mask.to(torch.bool)
    if not torch.all(mask_bool.any(dim=-1)):
        raise ValueError("Encountered decision row with zero valid actions")
    valid_logits = logits[mask_bool]
    _check_finite(valid_logits, "valid_logits")

    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
    masked_logits = torch.where(mask_bool, logits, neg_inf)
    max_logits = masked_logits.max(dim=-1, keepdim=True).values
    shifted = torch.where(mask_bool, logits - max_logits, neg_inf)
    log_probs = F.log_softmax(shifted, dim=-1)
    probs = torch.where(mask_bool, log_probs.exp(), torch.zeros_like(log_probs))
    prob_sum = probs.sum(dim=-1, keepdim=True)
    if not torch.all(prob_sum > 0.0) or not torch.isfinite(probs).all():
        raise FloatingPointError("Invalid probabilities in masked categorical")
    probs = probs / prob_sum

    safe_log_probs = torch.where(mask_bool, log_probs, torch.zeros_like(log_probs))
    entropy = -(probs * safe_log_probs).sum(dim=-1)
    _check_finite(entropy, "entropy")

    action_log_probs = None
    if actions is not None:
        if actions.ndim != 1 or actions.shape[0] != logits.shape[0]:
            raise ValueError(f"invalid actions shape {tuple(actions.shape)}")
        if (actions < 0).any() or (actions >= logits.shape[1]).any():
            raise ValueError("action index out of bounds")
        if not torch.all(mask_bool.gather(1, actions.unsqueeze(1)).squeeze(1)):
            raise ValueError("selected action is masked out")
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        _check_finite(action_log_probs, "action_log_probs")

    return probs, log_probs, entropy, action_log_probs


def compute_episode_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-episode GAE advantages and returns for a completed episode."""
    n = len(rewards)
    if n != len(values):
        raise ValueError(f"rewards/values length mismatch: {n} vs {len(values)}")
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        r_t = float(rewards[t])
        v_t = float(values[t])
        if not (math.isfinite(r_t) and math.isfinite(v_t)):
            raise FloatingPointError(f"Non-finite reward/value at step {t}: r={r_t}, v={v_t}")
        next_v = 0.0 if t == n - 1 else float(values[t + 1])
        delta = r_t + gamma * next_v - v_t
        gae = delta + gamma * gae_lambda * gae
        adv[t] = gae
        ret[t] = gae + v_t
    if not (np.isfinite(adv).all() and np.isfinite(ret).all()):
        raise FloatingPointError("Non-finite GAE advantages or returns")
    return adv, ret


class PPOShop:
    """Shop/pack policy adapter for stage2.control.run_game during PPO rollouts."""

    def __init__(
        self,
        model: ActorCritic,
        feature_row_fn: Callable[[dict[str, Any], list[Any]], tuple[tuple[Any, ...], list[int]]],
        arm: str,
        total_steps: int,
        novelty_counts: dict[tuple[str, tuple[str, str]], int] | None = None,
        device: torch.device | None = None,
    ) -> None:
        if arm not in VALID_ARMS:
            raise ValueError(f"invalid arm: {arm!r}")
        self.model = model
        self.feature_row_fn = feature_row_fn
        self.arm = arm
        self.total_steps = total_steps
        self.novelty_counts = novelty_counts if novelty_counts is not None else {}
        self.device = device or torch.device("cpu")
        self.reset_episode(0)

    def reset_episode(self, global_steps_base: int) -> None:
        self.global_steps_base = int(global_steps_base)
        self.ep_transitions: list[Transition] = []
        self.ep_seen_bucket_pairs: set[tuple[str, tuple[str, str]]] = set()
        self.ep_blinds_passed_observed = 0
        self.ep_blind_reward = 0.0
        self.ep_win_reward = 0.0
        self.ep_explore_bonus = 0.0
        self.ep_discarded_pre_choice_reward = 0.0
        self.ep_finish_end_reason: str | None = None
        self.ep_finalized = False

    @torch.no_grad()
    def choose(self, obs: dict[str, Any], allowed: list[Any]) -> int:
        if not isinstance(allowed, list) or not allowed:
            raise ValueError("allowed must be a non-empty list")
        feat, raw_indices = self.feature_row_fn(obs, allowed)
        if not isinstance(raw_indices, (list, tuple)) or not raw_indices:
            raise ValueError("feature_row must return non-empty raw_indices")
        n_cands = len(feat[4])
        if len(raw_indices) != n_cands:
            raise ValueError(
                f"feature_row candidate count mismatch: len(raw_indices)={len(raw_indices)} vs feat={n_cands}"
            )
        for idx in raw_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(allowed)):
                raise ValueError(f"invalid raw index {idx!r} for len(allowed)={len(allowed)}")

        *inp, _ = collate([feat], self.device)
        self.model.eval()
        logits, value = self.model(*inp)
        _check_finite(value, "rollout_value")
        mask = inp[6]
        probs, log_probs, _, _ = masked_categorical_stats(logits, mask)
        cand_idx = int(torch.multinomial(probs[0], num_samples=1).item())
        if not bool(mask[0, cand_idx].item()):
            raise RuntimeError(f"Sampled masked action index {cand_idx}")
        logp = float(log_probs[0, cand_idx].item())
        val = float(value[0].item())
        if not (math.isfinite(logp) and math.isfinite(val)):
            raise FloatingPointError(f"Non-finite rollout stats: logp={logp}, val={val}")

        self.ep_transitions.append(
            Transition(feature=feat, action=cand_idx, old_logp=logp, old_value=val)
        )
        return int(raw_indices[cand_idx])

    def on_step(
        self,
        move: Any,
        pre_phase: str,
        post_phase: str,
        post_ante: int,
        joker_keys: Sequence[Any] | None = None,
    ) -> None:
        move_kind = move[0] if isinstance(move, (list, tuple)) and move else None

        if pre_phase != "round_eval" and post_phase == "round_eval" and move_kind != "SkipBlind":
            self.ep_blinds_passed_observed += 1
            if self.ep_transitions:
                tr = self.ep_transitions[-1]
                tr.reward += BLIND_REWARD
                tr.blind_reward += BLIND_REWARD
                self.ep_blind_reward += BLIND_REWARD
            else:
                self.ep_discarded_pre_choice_reward += BLIND_REWARD

        if self.arm == "explore" and move_kind == "SelectBlind":
            pairs = extract_joker_pairs(joker_keys)
            if pairs:
                bucket = ante_bucket(int(post_ante))
                new_pairs = [
                    p for p in sorted(pairs) if (bucket, p) not in self.ep_seen_bucket_pairs
                ]
                for p in pairs:
                    self.ep_seen_bucket_pairs.add((bucket, p))
                if new_pairs:
                    if self.ep_transitions:
                        inv_sqrt_mean = sum(
                            1.0 / math.sqrt(1.0 + float(self.novelty_counts.get((bucket, p), 0)))
                            for p in new_pairs
                        ) / float(len(new_pairs))
                        raw_bonus = EXPLORE_COEF * inv_sqrt_mean
                        step_idx = self.global_steps_base + len(self.ep_transitions) - 1
                        decay = novelty_decay_factor(step_idx, self.total_steps)
                        remaining_cap = max(0.0, EXPLORE_RUN_CAP - self.ep_explore_bonus)
                        applied = min(raw_bonus * decay, remaining_cap)
                        if not math.isfinite(applied) or applied < 0.0:
                            raise FloatingPointError(f"Invalid explore bonus: {applied}")
                        tr = self.ep_transitions[-1]
                        tr.reward += applied
                        tr.explore_bonus += applied
                        self.ep_explore_bonus += applied
                    else:
                        self.ep_discarded_pre_choice_reward += 0.0

    def finish(self, end_reason: str) -> None:
        """Optional controller callback; terminal rewards are finalized from run_game record."""
        self.ep_finish_end_reason = str(end_reason)

    def finalize_episode(self, record: dict[str, Any]) -> dict[str, Any]:
        """Compute terminal win reward from run_game record and update novelty counts."""
        if self.ep_finalized:
            raise RuntimeError("finalize_episode called twice for the same episode")
        if not isinstance(record, dict):
            raise RuntimeError(f"run_game must return a dict, got {type(record).__name__}")
        end_reason = record.get("end_reason")
        if end_reason == "error":
            raise RuntimeError(f"Controller reported game error: {record}")
        if end_reason not in VALID_END_REASONS:
            raise RuntimeError(f"Unexpected end_reason from controller: {end_reason!r}")
        if self.ep_finish_end_reason is not None and self.ep_finish_end_reason != end_reason:
            raise RuntimeError(
                f"Mismatched end_reason: finish()={self.ep_finish_end_reason!r} vs record={end_reason!r}"
            )

        if end_reason == "won":
            if self.ep_transitions:
                tr = self.ep_transitions[-1]
                tr.reward += WIN_REWARD
                tr.win_reward += WIN_REWARD
                self.ep_win_reward += WIN_REWARD
            else:
                self.ep_discarded_pre_choice_reward += WIN_REWARD

        if self.arm == "explore":
            for bp in self.ep_seen_bucket_pairs:
                self.novelty_counts[bp] = self.novelty_counts.get(bp, 0) + 1

        self.ep_finalized = True
        total_reward = sum(t.reward for t in self.ep_transitions)
        return {
            "end_reason": end_reason,
            "choices": len(self.ep_transitions),
            "total_reward": float(total_reward),
            "env_reward": float(self.ep_blind_reward + self.ep_win_reward),
            "blind_reward": float(self.ep_blind_reward),
            "win_reward": float(self.ep_win_reward),
            "explore_bonus": float(self.ep_explore_bonus),
            "discarded_pre_choice_reward": float(self.ep_discarded_pre_choice_reward),
            "blinds": int(record.get("blinds", self.ep_blinds_passed_observed)),
            "blinds_observed": int(self.ep_blinds_passed_observed),
            "ante": int(record.get("ante", 1)),
            "novel_bucket_pairs_seen": len(self.ep_seen_bucket_pairs),
        }


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[Transition],
    advantages: np.ndarray,
    returns: np.ndarray,
    config: PPOConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(transitions)
    if n == 0:
        raise ValueError("Cannot run PPO update on empty transition batch")
    if len(advantages) != n or len(returns) != n:
        raise ValueError("advantages/returns length mismatch with transitions")

    adv = np.asarray(advantages, dtype=np.float32).copy()
    ret = np.asarray(returns, dtype=np.float32).copy()
    if not (np.isfinite(adv).all() and np.isfinite(ret).all()):
        raise FloatingPointError("Non-finite advantages or returns entering ppo_update")
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std(ddof=0) + 1e-8)

    old_logps = np.array([t.old_logp for t in transitions], dtype=np.float32)
    actions_all = np.array([t.action for t in transitions], dtype=np.int64)
    if not np.isfinite(old_logps).all():
        raise FloatingPointError("Non-finite old_logp entering ppo_update")

    model.train()
    mb_stats = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
        "grad_norm": 0.0,
    }
    updates = 0

    for _ in range(config.epochs):
        order = rng.permutation(n)
        for start in range(0, n, config.minibatch):
            idxs = order[start : start + config.minibatch]
            mb_feats = [transitions[int(i)].feature for i in idxs]
            *inp, _ = collate(mb_feats, device)
            mask = inp[6]
            mb_actions = torch.as_tensor(actions_all[idxs], dtype=torch.long, device=device)
            mb_old_logp = torch.as_tensor(old_logps[idxs], dtype=torch.float32, device=device)
            mb_adv = torch.as_tensor(adv[idxs], dtype=torch.float32, device=device)
            mb_ret = torch.as_tensor(ret[idxs], dtype=torch.float32, device=device)

            logits, values = model(*inp)
            _check_finite(values, "update_values")
            _, _, entropy, new_logp = masked_categorical_stats(logits, mask, mb_actions)
            assert new_logp is not None

            log_ratio = new_logp - mb_old_logp
            _check_finite(log_ratio, "log_ratio")
            ratio = torch.exp(log_ratio)
            _check_finite(ratio, "ratio")

            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * F.mse_loss(values, mb_ret)
            entropy_mean = entropy.mean()
            loss = policy_loss + config.vf_coef * value_loss - config.ent_coef * entropy_mean
            _check_finite(loss, "ppo_loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            if not math.isfinite(float(grad_norm)):
                raise FloatingPointError(f"Non-finite gradient norm: {grad_norm}")
            optimizer.step()

            for name, param in model.named_parameters():
                if not torch.isfinite(param).all():
                    raise FloatingPointError(f"Non-finite parameter after step: {name}")

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_frac = ((ratio - 1.0).abs() > config.clip_eps).to(torch.float32).mean()

            mb_stats["policy_loss"] += float(policy_loss.item())
            mb_stats["value_loss"] += float(value_loss.item())
            mb_stats["entropy"] += float(entropy_mean.item())
            mb_stats["approx_kl"] += float(approx_kl.item())
            mb_stats["clip_frac"] += float(clip_frac.item())
            mb_stats["grad_norm"] += float(grad_norm)
            updates += 1

    if updates == 0:
        raise RuntimeError("No minibatch updates executed")
    return {k: v / float(updates) for k, v in mb_stats.items()}


def _resolve_runtime_components(
    run_game_fn: Callable[..., dict[str, Any]] | None,
    feature_row_fn: Callable[[dict[str, Any], list[Any]], tuple[tuple[Any, ...], list[int]]] | None,
    tactics: Any | None,
) -> tuple[Callable[..., dict[str, Any]], Callable[[dict[str, Any], list[Any]], tuple[tuple[Any, ...], list[int]]], Any]:
    if run_game_fn is None or feature_row_fn is None:
        from stage2.control import feature_row as ctrl_feature_row
        from stage2.control import run_game as ctrl_run_game

        if run_game_fn is None:
            run_game_fn = ctrl_run_game
        if feature_row_fn is None:
            feature_row_fn = ctrl_feature_row
    if tactics is None:
        from stage2.tactics import Tactics

        tactics = Tactics()
    return run_game_fn, feature_row_fn, tactics


def build_actor_critic(config: PPOConfig, device: torch.device) -> tuple[ActorCritic, torch.optim.Adam]:
    """Initialize ActorCritic and Adam deterministically identically across arms."""
    set_deterministic_cpu(config.seed)
    model = ActorCritic().to(device)
    model.load_bc_checkpoint(config.bc_ckpt, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    return model, optimizer


def train_ppo(
    config: PPOConfig,
    *,
    run_game_fn: Callable[..., dict[str, Any]] | None = None,
    feature_row_fn: Callable[[dict[str, Any], list[Any]], tuple[tuple[Any, ...], list[int]]] | None = None,
    tactics: Any | None = None,
) -> dict[str, Any]:
    config.validate()
    device = torch.device("cpu")
    seeds = load_seeds(config.seeds)
    config.out.mkdir(parents=True, exist_ok=True)

    # Identical initialization & RNG state for plain and explore before arm-specific setup.
    model, optimizer = build_actor_critic(config, device)
    update_rng = np.random.default_rng(config.seed)

    novelty_counts: dict[tuple[str, tuple[str, str]], int] = {}
    if config.arm == "explore":
        if config.zero_init_novelty:
            novelty_init_meta: dict[str, Any] = {
                "mode": "zero",
                "train_runs": 0,
                "unique_bucket_pairs": 0,
            }
        else:
            novelty_counts, novelty_init_meta = init_novelty_counts_from_train_split(
                config.init_data, config.init_splits
            )
    else:
        novelty_init_meta = {"mode": "disabled", "train_runs": 0, "unique_bucket_pairs": 0}

    run_game_fn, feature_row_fn, tactics = _resolve_runtime_components(
        run_game_fn, feature_row_fn, tactics
    )
    shop = PPOShop(
        model=model,
        feature_row_fn=feature_row_fn,
        arm=config.arm,
        total_steps=config.steps,
        novelty_counts=novelty_counts,
        device=device,
    )

    t0 = time.perf_counter()
    total_used_steps = 0
    total_collected_steps = 0
    total_games = 0
    total_wins = 0
    total_losses = 0
    total_truncated = 0
    total_errors = 0
    total_reward = 0.0
    total_env_reward = 0.0
    total_blind_reward = 0.0
    total_win_reward = 0.0
    total_bonus = 0.0
    total_blinds = 0
    seed_cursor = 0
    batch_reports: list[dict[str, Any]] = []

    while total_used_steps < config.steps:
        batch_idx = len(batch_reports)
        remaining_budget = config.steps - total_used_steps
        target_steps = min(config.batch, remaining_budget)
        batch_t0 = time.perf_counter()

        batch_transitions: list[Transition] = []
        batch_adv_parts: list[np.ndarray] = []
        batch_ret_parts: list[np.ndarray] = []
        batch_episodes: list[dict[str, Any]] = []
        consecutive_zero_choice = 0
        decay_start_val = novelty_decay_factor(total_used_steps, config.steps)

        while len(batch_transitions) < target_steps:
            game_seed = seeds[seed_cursor % len(seeds)]
            seed_cursor += 1
            shop.reset_episode(total_used_steps + len(batch_transitions))
            record = run_game_fn(game_seed, tactics, shop)
            ep_stat = shop.finalize_episode(record)
            batch_episodes.append(ep_stat)

            ep_trs = shop.ep_transitions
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
        used_steps = min(collected_steps, remaining_budget)
        all_adv = np.concatenate(batch_adv_parts, axis=0)
        all_ret = np.concatenate(batch_ret_parts, axis=0)

        # Slice ONLY after computing per-episode GAE on completed games so GAE stays sound.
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
            config=config,
            device=device,
            rng=update_rng,
        )
        update_sec = time.perf_counter() - upd_t0
        batch_sec = time.perf_counter() - batch_t0

        total_collected_steps += collected_steps
        total_used_steps += used_steps

        b_n = len(batch_episodes)
        b_wins = sum(1 for e in batch_episodes if e["end_reason"] == "won")
        b_losses = sum(1 for e in batch_episodes if e["end_reason"] == "lost")
        b_trunc = sum(1 for e in batch_episodes if e["end_reason"] == "truncated")
        b_errors = 0
        b_reward = sum(e["total_reward"] for e in batch_episodes)
        b_env_reward = sum(e["env_reward"] for e in batch_episodes)
        b_blind_reward = sum(e["blind_reward"] for e in batch_episodes)
        b_win_reward = sum(e["win_reward"] for e in batch_episodes)
        b_bonus = sum(e["explore_bonus"] for e in batch_episodes)
        b_blinds = sum(e["blinds"] for e in batch_episodes)
        b_ante = sum(e["ante"] for e in batch_episodes)
        decay_end_val = novelty_decay_factor(max(0, total_used_steps - 1), config.steps)

        total_games += b_n
        total_wins += b_wins
        total_losses += b_losses
        total_truncated += b_trunc
        total_errors += b_errors
        total_reward += b_reward
        total_env_reward += b_env_reward
        total_blind_reward += b_blind_reward
        total_win_reward += b_win_reward
        total_bonus += b_bonus
        total_blinds += b_blinds

        batch_reports.append(
            {
                "batch_index": batch_idx,
                "seed": config.seed,
                "n": b_n,
                "choices_collected": collected_steps,
                "choices_used": used_steps,
                "sliced": used_steps < collected_steps,
                "cumulative_choices_collected": total_collected_steps,
                "cumulative_choices_used": total_used_steps,
                "rewards_total": b_reward,
                "rewards_mean_per_ep": b_reward / b_n if b_n else 0.0,
                "env_rewards_total": b_env_reward,
                "blind_rewards_total": b_blind_reward,
                "win_rewards_total": b_win_reward,
                "bonus_total": b_bonus,
                "bonus_mean_per_ep": b_bonus / b_n if b_n else 0.0,
                "bonus_decay_start": decay_start_val,
                "bonus_decay_end": decay_end_val,
                "wins": b_wins,
                "losses": b_losses,
                "truncated": b_trunc,
                "errors": b_errors,
                "blinds_mean": b_blinds / b_n if b_n else 0.0,
                "ante_mean": b_ante / b_n if b_n else 0.0,
                "rollout_sec": rollout_sec,
                "update_sec": update_sec,
                "batch_sec": batch_sec,
                "steps_per_sec": collected_steps / batch_sec if batch_sec > 0.0 else 0.0,
                "games_per_sec": b_n / batch_sec if batch_sec > 0.0 else 0.0,
                "ppo": ppo_stats,
            }
        )

        print(f"{config.arm} steps={total_used_steps}/{config.steps} games={total_games} wins={total_wins} batch_blinds={b_blinds / b_n:.2f} bonus={b_bonus:.3f}", flush=True)
        if len(batch_reports) % 20 == 0:
            torch.save({"model_state": model.scorer.state_dict()}, config.out / "intermediate.pt")
    elapsed_sec = time.perf_counter() - t0
    policy_path = config.out / "policy.pt"
    metrics_path = config.out / "metrics.json"

    scorer_state = {k: v.detach().cpu().clone() for k, v in model.scorer.state_dict().items()}
    torch.save({"model_state": scorer_state}, policy_path)

    cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
    report = {
        "arm": config.arm,
        "seed": config.seed,
        "config": cfg_dict,
        "policy_path": str(policy_path),
        "seed_pool_size": len(seeds),
        "novelty_init": novelty_init_meta,
        "novelty_final_unique_bucket_pairs": len(novelty_counts),
        "totals": {
            "training_n": total_games,
            "choices_collected": total_collected_steps,
            "choices_used": total_used_steps,
            "total_reward": total_reward,
            "total_env_reward": total_env_reward,
            "total_blind_reward": total_blind_reward,
            "total_win_reward": total_win_reward,
            "total_bonus": total_bonus,
            "mean_episode_reward": total_reward / total_games if total_games else 0.0,
            "mean_episode_bonus": total_bonus / total_games if total_games else 0.0,
            "mean_blinds": total_blinds / total_games if total_games else 0.0,
            "wins": total_wins,
            "losses": total_losses,
            "truncated": total_truncated,
            "errors": total_errors,
            "win_rate": total_wins / total_games if total_games else 0.0,
            "elapsed_sec": elapsed_sec,
            "steps_per_sec": total_collected_steps / elapsed_sec if elapsed_sec > 0.0 else 0.0,
            "games_per_sec": total_games / elapsed_sec if elapsed_sec > 0.0 else 0.0,
        },
        "batches": batch_reports,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: Sequence[str] | None = None) -> PPOConfig:
    ap = argparse.ArgumentParser(description="Clipped PPO training for Blue Deck Gold Stake shop/pack.")
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=17)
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
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ns = ap.parse_args(argv)
    return PPOConfig(
        arm=ns.arm,
        seeds=ns.seeds,
        out=ns.out,
        steps=ns.steps,
        batch=ns.batch,
        seed=ns.seed,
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


def main(argv: Sequence[str] | None = None) -> None:
    cfg = parse_args(argv)
    report = train_ppo(cfg)
    print(
        json.dumps(
            {
                "arm": report["arm"],
                "policy_path": report["policy_path"],
                "novelty_init": report["novelty_init"],
                "totals": report["totals"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
