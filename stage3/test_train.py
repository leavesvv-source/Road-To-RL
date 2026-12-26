#!/usr/bin/env python3
"""Unit and exact-resume tests for stage3/train.py."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from typing import Any

import numpy as np
import torch

from bc_pilot import CAND_DIM, CandidateScorer, STATE_DIM, collate
from stage2.control import BCShop
from stage2.ppo import (
    ActorCritic,
    BLIND_REWARD,
    EXPLORE_COEF,
    EXPLORE_RUN_CAP,
    Transition,
    WIN_REWARD,
    masked_categorical_stats,
)
from stage3.train import (
    TrainConfig,
    apply_episode_exploration,
    build_actor_critic,
    load_resume_checkpoint,
    normalize_bucket_pair,
    normalize_novelty_counts,
    parse_args,
    train,
)


def make_synthetic_feature(
    n_cands: int = 3,
    *,
    seed_val: float = 0.1,
    phase: str = "shop",
    owned_len: int = 2,
) -> tuple[Any, ...]:
    s_num = np.full((STATE_DIM,), seed_val, dtype=np.float32)
    s_num[0] = 1.0 if phase == "pack_opening" else 0.0
    pack_id = 3 if phase == "pack_opening" else 0
    owned = (
        np.arange(1, 1 + owned_len, dtype=np.int64)
        if owned_len > 0
        else np.array([0], dtype=np.int64)
    )
    c_num = np.zeros((n_cands, CAND_DIM), dtype=np.float32)
    for i in range(n_cands):
        c_num[i, 0] = 0.1 * (i + 1)
        c_num[i, 2] = 1.0
        c_num[i, 4] = float(i) / 10.0
    c_kind = (np.arange(1, 1 + n_cands, dtype=np.int64) % 64)
    c_key = (np.arange(1, 1 + n_cands, dtype=np.int64) % 512)
    kinds = [f"Act{i}" for i in range(n_cands)]
    return (s_num, pack_id, owned, c_num, c_kind, c_key, 0, phase, kinds)


def write_synthetic_bc_ckpt(path: Path, seed: int = 17) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    scorer = CandidateScorer()
    state = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
    torch.save({"epoch": 1, "val_nll": 0.5, "model_state": state}, path)
    return state


def write_synthetic_init_split_data(data_path: Path, splits_path: Path) -> None:
    splits = {
        "r_train_1": "train",
        "r_train_2": "train",
        "r_val": "val",
        "r_test": "imitation_test",
    }
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    rows = [
        {
            "run_id": "r_train_1",
            "phase": "shop",
            "observation": {
                "game": {"ante": 1, "round": 1},
                "jokers": [{"key": "j_b"}, {"key": "j_a"}],
            },
        },
        {
            "run_id": "r_train_2",
            "phase": "shop",
            "observation": {
                "game": {"ante": 2, "round": 2},
                "jokers": [{"key": "j_a"}, {"key": "j_b"}, {"key": "j_c"}],
            },
        },
        # Non-train rows must be ignored by init_novelty_counts_from_train_split.
        {
            "run_id": "r_val",
            "phase": "shop",
            "observation": {
                "game": {"ante": 6, "round": 1},
                "jokers": [{"key": "j_val_1"}, {"key": "j_val_2"}],
            },
        },
        {
            "run_id": "r_test",
            "phase": "shop",
            "observation": {
                "game": {"ante": 6, "round": 1},
                "jokers": [{"key": "j_test_1"}, {"key": "j_test_2"}],
            },
        },
    ]
    with gzip.open(data_path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


class SyntheticRolloutPool:
    """Deterministic in-process RolloutPool matching stage3.rollout.RolloutPool contract."""

    def __init__(self, *, zero_choice_first_n: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.zero_choice_first_n = zero_choice_first_n
        self._zero_emitted = 0

    def _ep_rng(self, seed_base: int, ep_idx: int, game_seed: str) -> torch.Generator:
        digest = hashlib.blake2b(
            f"{seed_base}:{ep_idx}:{game_seed}".encode("utf-8"), digest_size=8
        ).digest()
        g = torch.Generator(device="cpu")
        g.manual_seed(int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF)
        return g

    @torch.no_grad()
    def collect(
        self,
        state_dict: dict[str, torch.Tensor],
        seeds: list[str],
        seed_base: int,
        target: int,
    ) -> tuple[list[dict[str, Any]], int]:
        if self.closed:
            raise RuntimeError("pool already closed")
        self.calls.append(
            {
                "seed_base": seed_base,
                "first_seed": seeds[0] if seeds else None,
                "remaining_count": len(seeds),
                "target": target,
            }
        )
        # Validate CPU full ActorCritic weights
        for k, v in state_dict.items():
            assert isinstance(v, torch.Tensor) and v.device.type == "cpu", f"bad tensor {k}"

        model = ActorCritic()
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        episodes: list[dict[str, Any]] = []
        collected = 0
        consumed = 0

        while collected < target:
            if consumed >= len(seeds):
                raise RuntimeError("Exhausted seeds in synthetic pool")
            game_seed = seeds[consumed]
            ep_idx = consumed
            consumed += 1

            if self._zero_emitted < self.zero_choice_first_n:
                self._zero_emitted += 1
                episodes.append(
                    {
                        "transitions": [],
                        "pairs": [(-1, "1-2", ("j_pre_a", "j_pre_b"))],
                        "end_reason": "lost",
                        "blinds": 0,
                        "ante": 1,
                    }
                )
                continue

            gen = self._ep_rng(seed_base, ep_idx, game_seed)
            n_steps = 7 + (int(torch.randint(0, 7, (1,), generator=gen).item()))
            transitions: list[Transition] = []
            for t in range(n_steps):
                n_cands = 2 + ((ep_idx + t) % 4)
                feat = make_synthetic_feature(
                    n_cands=n_cands,
                    seed_val=0.05 * ((ep_idx + t) % 10 + 1),
                    phase="pack_opening" if t % 3 == 2 else "shop",
                )
                *inp, _ = collate([feat], torch.device("cpu"))
                logits, val = model(*inp)
                probs, log_probs, _, _ = masked_categorical_stats(logits, inp[6])
                act = int(torch.multinomial(probs[0], num_samples=1, generator=gen).item())
                br = BLIND_REWARD if (t % 3 == 1) else 0.0
                transitions.append(
                    Transition(
                        feature=feat,
                        action=act,
                        old_logp=float(log_probs[0, act].item()),
                        old_value=float(val[0].item()),
                        reward=br,
                        blind_reward=br,
                        win_reward=0.0,
                        explore_bonus=0.0,
                    )
                )

            won = (ep_idx + seed_base) % 5 == 0
            if won:
                transitions[-1].reward += WIN_REWARD
                transitions[-1].win_reward += WIN_REWARD
                end_reason = "won"
                blinds = 24
                ante = 8
            else:
                end_reason = "lost" if (ep_idx % 4 != 3) else "truncated"
                blinds = sum(1 for tr in transitions if tr.blind_reward > 0.0)
                ante = min(8, 1 + blinds // 3)

            # Include unordered pairs, multi-pair same transition, and pre-choice pair
            j0 = f"j_{(seed_base + ep_idx) % 4}"
            j1 = f"j_{(seed_base + ep_idx + 1) % 4}"
            j2 = f"j_{(seed_base + ep_idx + 2) % 4}"
            pairs: list[tuple[int, str, tuple[str, str]]] = [
                (-1, "1-2", ("j_b", "j_a")),
                (0, "1-2", (j1, j0)),
                (0, "1-2", (j2, j0)),
                (min(2, n_steps - 1), "3-5", (j2, j1)),
            ]

            episodes.append(
                {
                    "transitions": transitions,
                    "pairs": pairs,
                    "end_reason": end_reason,
                    "blinds": blinds,
                    "ante": ante,
                }
            )
            collected += n_steps

        return episodes, consumed

    def close(self) -> None:
        self.closed = True


class TestStage3Train(unittest.TestCase):
    def test_cli_parse_args_and_validation(self) -> None:
        cfg = parse_args(
            [
                "--arm",
                "explore",
                "--device",
                "cpu",
                "--workers",
                "6",
                "--steps",
                "1000000",
                "--batch",
                "4096",
                "--checkpoint-every",
                "50000",
                "--out",
                "results/stage3/explore",
                "--seed",
                "17",
                "--seeds",
                "results/stage3/rl_seeds.json",
            ]
        )
        self.assertEqual(cfg.arm, "explore")
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.workers, 6)
        self.assertEqual(cfg.steps, 1_000_000)
        self.assertEqual(cfg.batch, 4096)
        self.assertEqual(cfg.checkpoint_every, 50_000)
        self.assertEqual(cfg.minibatch, 256)
        self.assertEqual(cfg.epochs, 4)
        self.assertAlmostEqual(cfg.ent_coef, 0.01)
        self.assertEqual(cfg.out, Path("results/stage3/explore"))
        self.assertEqual(cfg.seeds, Path("results/stage3/rl_seeds.json"))
        cfg.validate()

        bad_cfg = TrainConfig(arm="plain", out=Path("tmp"), checkpoint_every=0)
        with self.assertRaises(ValueError):
            bad_cfg.validate()

    def test_plain_and_explore_identical_initial_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt = td_path / "bc.pt"
            write_synthetic_bc_ckpt(ckpt, seed=17)

            c_plain = TrainConfig(arm="plain", out=td_path / "p", bc_ckpt=ckpt, seed=17)
            c_explore = TrainConfig(arm="explore", out=td_path / "e", bc_ckpt=ckpt, seed=17)
            m_plain, _ = build_actor_critic(c_plain, torch.device("cpu"))
            m_explore, _ = build_actor_critic(c_explore, torch.device("cpu"))

            sd_p, sd_e = m_plain.state_dict(), m_explore.state_dict()
            self.assertEqual(list(sd_p.keys()), list(sd_e.keys()))
            for k in sd_p:
                self.assertTrue(torch.equal(sd_p[k], sd_e[k]), f"param mismatch: {k}")

    def test_exploration_bonus_grouping_prior_counts_cap_decay_and_pre_choice(self) -> None:
        self.assertEqual(normalize_bucket_pair("1-2", ["j_b", " j_a "]), ("1-2", ("j_a", "j_b")))
        with self.assertRaises(ValueError):
            normalize_bucket_pair("9-10", ("j_a", "j_b"))
        with self.assertRaises(ValueError):
            normalize_bucket_pair("1-2", ("j_a", "__face_down__"))

        novelty = normalize_novelty_counts({("1-2", ("j_b", "j_a")): 3})
        self.assertEqual(novelty, {("1-2", ("j_a", "j_b")): 3})

        feat = make_synthetic_feature(2)
        ep1 = {
            "transitions": [
                Transition(feature=feat, action=0, old_logp=-0.5, old_value=0.1, reward=0.05, blind_reward=0.05),
                Transition(feature=feat, action=1, old_logp=-0.6, old_value=0.2, reward=0.0),
            ],
            "pairs": [
                # Pre-choice pair: no transition bonus, marks seen for this episode & counts after episode
                (-1, "1-2", ("j_pre2", "j_pre1")),
                # Repeating pre-choice pair at t=0 must NOT earn bonus
                (0, "1-2", ("j_pre1", "j_pre2")),
                # Two new pairs TOGETHER at t=0: (j_a, j_b) has N=3 -> 0.5; (j_a, j_c) has N=0 -> 1.0
                (0, "1-2", ("j_b", "j_a")),
                (0, "1-2", ("j_c", "j_a")),
                # Duplicate later in episode at t=1 must NOT earn bonus
                (1, "1-2", ("j_a", "j_b")),
                # Same pair in new bucket "3-5" at t=1 DOES earn bonus (N=0 -> 1.0)
                (1, "3-5", ("j_a", "j_b")),
            ],
            "end_reason": "lost",
            "blinds": 1,
            "ante": 3,
        }
        trs1, stat1 = apply_episode_exploration(
            ep1, arm="explore", ep_step_base=0, total_steps=100, novelty_counts=novelty
        )
        expected_t0 = EXPLORE_COEF * ((0.5 + 1.0) / 2.0)
        expected_t1 = EXPLORE_COEF * 1.0
        self.assertAlmostEqual(trs1[0].explore_bonus, expected_t0, places=7)
        self.assertAlmostEqual(trs1[0].reward, 0.05 + expected_t0, places=7)
        self.assertAlmostEqual(trs1[1].explore_bonus, expected_t1, places=7)
        self.assertAlmostEqual(stat1["explore_bonus"], expected_t0 + expected_t1, places=7)

        # Counts incremented AFTER episode, including pre-choice pair
        self.assertEqual(novelty[("1-2", ("j_a", "j_b"))], 4)
        self.assertEqual(novelty[("1-2", ("j_a", "j_c"))], 1)
        self.assertEqual(novelty[("1-2", ("j_pre1", "j_pre2"))], 1)
        self.assertEqual(novelty[("3-5", ("j_a", "j_b"))], 1)

        # Verify decay at step 85 (0.5x) and per-episode cap 0.10
        trs_cap = [
            Transition(feature=feat, action=0, old_logp=-0.5, old_value=0.1, reward=0.0)
            for _ in range(8)
        ]
        ep_cap = {
            "transitions": trs_cap,
            "pairs": [(i, "6-8", (f"j_cap_{i}_a", f"j_cap_{i}_b")) for i in range(8)],
            "end_reason": "lost",
            "blinds": 0,
            "ante": 6,
        }
        _, stat_cap = apply_episode_exploration(
            ep_cap, arm="explore", ep_step_base=0, total_steps=100, novelty_counts=novelty
        )
        self.assertAlmostEqual(stat_cap["explore_bonus"], EXPLORE_RUN_CAP, places=7)

        ep_decay = {
            "transitions": [Transition(feature=feat, action=0, old_logp=-0.5, old_value=0.1)],
            "pairs": [(0, "6-8", ("j_late_a", "j_late_b"))],
            "end_reason": "lost",
            "blinds": 0,
            "ante": 6,
        }
        _, stat_decay = apply_episode_exploration(
            ep_decay, arm="explore", ep_step_base=85, total_steps=100, novelty_counts=novelty
        )
        self.assertAlmostEqual(stat_decay["explore_bonus"], EXPLORE_COEF * 0.5, places=7)

        # Plain arm adds 0 bonus and does not mutate novelty_counts
        before_novelty = dict(novelty)
        trs_plain, stat_plain = apply_episode_exploration(
            ep_decay, arm="plain", ep_step_base=0, total_steps=100, novelty_counts=novelty
        )
        self.assertEqual(stat_plain["explore_bonus"], 0.0)
        self.assertEqual(trs_plain[0].explore_bonus, 0.0)
        self.assertEqual(novelty, before_novelty)

    def test_exact_checkpoint_boundaries_bcshop_compat_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt = td_path / "bc.pt"
            seeds_path = td_path / "seeds.json"
            data_path = td_path / "shop_pack.jsonl.gz"
            splits_path = td_path / "groups.json"
            out_dir = td_path / "out_explore"

            write_synthetic_bc_ckpt(ckpt, seed=17)
            write_synthetic_init_split_data(data_path, splits_path)
            seeds = [f"SEED{i:012d}" for i in range(200)]
            seeds_path.write_text(json.dumps(seeds), encoding="utf-8")

            pool = SyntheticRolloutPool(zero_choice_first_n=2)
            cfg = TrainConfig(
                arm="explore",
                device="cpu",
                workers=2,
                steps=120,
                batch=35,
                checkpoint_every=50,
                out=out_dir,
                seed=17,
                seeds=seeds_path,
                bc_ckpt=ckpt,
                init_data=data_path,
                init_splits=splits_path,
                minibatch=16,
                epochs=2,
            )
            summary = train(cfg, pool=pool)
            self.assertTrue(pool.closed)
            self.assertEqual(summary["counters"]["training_steps"], 120)

            # Exact checkpoint files at 50, 100, and final 120
            for step in (50, 100, 120):
                p_path = out_dir / f"policy_{step:07d}.pt"
                r_path = out_dir / f"resume_{step:07d}.pt"
                self.assertTrue(p_path.is_file(), f"missing {p_path}")
                self.assertTrue(r_path.is_file(), f"missing {r_path}")

                # Compatible with stage2.evaluate --bc-checkpoint (BCShop loads weights_only=True)
                loaded_p = torch.load(p_path, map_location="cpu", weights_only=True)
                self.assertEqual(list(loaded_p.keys()), ["model_state"])
                bc_shop = BCShop(checkpoint=p_path)
                self.assertIsInstance(bc_shop.model, CandidateScorer)

                r_ckpt = load_resume_checkpoint(r_path)
                self.assertEqual(r_ckpt["counters"]["training_steps"], step)

            # Train-split-only novelty init: val/test pairs must not be in initial counts
            r50 = load_resume_checkpoint(out_dir / "resume_0000050.pt")
            nov50 = normalize_novelty_counts(r50["novelty_counts"])
            self.assertNotIn(("6-8", ("j_val_1", "j_val_2")), nov50)
            self.assertNotIn(("6-8", ("j_test_1", "j_test_2")), nov50)
            self.assertIn(("1-2", ("j_a", "j_b")), nov50)
            self.assertIn(("1-2", ("j_pre_a", "j_pre_b")), nov50)

            # Verify seed_base = seed + cursor and monotonic no-wrap cursor across calls
            expected_cursor = 0
            for call in pool.calls:
                self.assertEqual(call["seed_base"], 17 + expected_cursor)
                self.assertEqual(call["first_seed"], seeds[expected_cursor])
                consumed_in_prev = len(seeds) - call["remaining_count"]
                self.assertEqual(consumed_in_prev, expected_cursor)
                # Next cursor checked via remaining_count difference on subsequent call
                expected_cursor = consumed_in_prev
                if pool.calls.index(call) + 1 < len(pool.calls):
                    next_rem = pool.calls[pool.calls.index(call) + 1]["remaining_count"]
                    expected_cursor = len(seeds) - next_rem

            # Verify flushed per-update JSONL log format for monitor
            log_lines = (out_dir / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(log_lines), 3)
            rows = [json.loads(line) for line in log_lines]
            required_keys = {
                "training_steps",
                "episodes",
                "rollouts",
                "wins",
                "blinds",
                "reward",
                "throughput",
                "elapsed",
                "approx_kl",
            }
            for row in rows:
                self.assertTrue(required_keys.issubset(row.keys()))
            self.assertEqual(rows[-1]["training_steps"], 120)
            ckpt_steps = [r["training_steps"] for r in rows if r.get("checkpoint") is not None]
            self.assertEqual(ckpt_steps, [50, 100, 120])

    def _assert_resume_exact_match(self, arm: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt = td_path / "bc.pt"
            seeds_path = td_path / "seeds.json"
            data_path = td_path / "shop_pack.jsonl.gz"
            splits_path = td_path / "groups.json"
            out_full = td_path / f"{arm}_full"
            out_res = td_path / f"{arm}_resumed"

            write_synthetic_bc_ckpt(ckpt, seed=17)
            write_synthetic_init_split_data(data_path, splits_path)
            seeds = [f"RS{arm.upper()}{i:010d}" for i in range(200)]
            seeds_path.write_text(json.dumps(seeds), encoding="utf-8")

            # 1. Uninterrupted run: 0 -> 50 -> 100
            cfg_full = TrainConfig(
                arm=arm,
                device="cpu",
                workers=2,
                steps=100,
                batch=35,
                checkpoint_every=50,
                out=out_full,
                seed=17,
                seeds=seeds_path,
                bc_ckpt=ckpt,
                init_data=data_path,
                init_splits=splits_path,
                minibatch=16,
                epochs=2,
            )
            full_summary = train(cfg_full, pool=SyntheticRolloutPool())

            # 2. Resumed run from step 50 -> 100, skipping BC & novelty re-init
            cfg_res = TrainConfig(
                arm=arm,
                device="cpu",
                workers=2,
                steps=100,
                batch=35,
                checkpoint_every=50,
                out=out_res,
                resume=out_full / "resume_0000050.pt",
                seed=17,
                seeds=seeds_path,
                bc_ckpt=td_path / "missing_bc.pt",
                init_data=td_path / "missing_data.jsonl.gz",
                init_splits=td_path / "missing_splits.json",
                minibatch=16,
                epochs=2,
            )
            res_summary = train(cfg_res, pool=SyntheticRolloutPool())

            # Exact policy weight equality at step 100
            p_full = torch.load(out_full / "policy_0000100.pt", map_location="cpu", weights_only=True)
            p_res = torch.load(out_res / "policy_0000100.pt", map_location="cpu", weights_only=True)
            self.assertEqual(list(p_full["model_state"].keys()), list(p_res["model_state"].keys()))
            for k in p_full["model_state"]:
                self.assertTrue(
                    torch.equal(p_full["model_state"][k], p_res["model_state"][k]),
                    f"{arm}: policy_0000100 mismatch in {k}",
                )

            # Exact full model (incl critic), optimizer, novelty, seed_cursor, counters
            r_full = load_resume_checkpoint(out_full / "resume_0000100.pt")
            r_res = load_resume_checkpoint(out_res / "resume_0000100.pt")

            for k in r_full["model_state"]:
                self.assertTrue(
                    torch.equal(r_full["model_state"][k], r_res["model_state"][k]),
                    f"{arm}: full model mismatch in {k}",
                )

            opt_f = r_full["optimizer_state"]["state"]
            opt_r = r_res["optimizer_state"]["state"]
            self.assertEqual(set(opt_f.keys()), set(opt_r.keys()))
            for pid in opt_f:
                for sk, sv in opt_f[pid].items():
                    if isinstance(sv, torch.Tensor):
                        self.assertTrue(
                            torch.equal(sv, opt_r[pid][sk]),
                            f"{arm}: optimizer state mismatch param={pid} key={sk}",
                        )
                    else:
                        self.assertEqual(sv, opt_r[pid][sk])

            self.assertEqual(r_full["novelty_counts"], r_res["novelty_counts"])
            self.assertEqual(r_full["seed_cursor"], r_res["seed_cursor"])
            self.assertEqual(full_summary["seed_cursor"], res_summary["seed_cursor"])

            for ck in (
                "training_steps",
                "collected_steps",
                "updates",
                "episodes",
                "wins",
                "losses",
                "truncated",
                "blinds",
                "ante_sum",
                "reward",
                "env_reward",
                "blind_reward",
                "win_reward",
                "explore_bonus",
                "last_checkpoint_step",
            ):
                if isinstance(r_full["counters"][ck], float):
                    self.assertAlmostEqual(
                        r_full["counters"][ck], r_res["counters"][ck], places=12, msg=f"{arm}: counter {ck}"
                    )
                else:
                    self.assertEqual(r_full["counters"][ck], r_res["counters"][ck], msg=f"{arm}: counter {ck}")

            # Verify final update PPO metrics match bit-for-bit in train.jsonl
            full_rows = [
                json.loads(line)
                for line in (out_full / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
            ]
            res_rows = [
                json.loads(line)
                for line in (out_res / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
            ]
            full_after_50 = [r for r in full_rows if r["training_steps"] > 50]
            self.assertEqual(len(full_after_50), len(res_rows))
            for rf, rr in zip(full_after_50, res_rows):
                for mk in ("training_steps", "episodes", "wins", "blinds", "reward", "approx_kl", "policy_loss", "value_loss", "entropy"):
                    self.assertEqual(rf[mk], rr[mk], f"{arm}: log mismatch in {mk}")

    def test_cpu_resume_exact_match_plain(self) -> None:
        self._assert_resume_exact_match("plain")

    def test_cpu_resume_exact_match_explore(self) -> None:
        self._assert_resume_exact_match("explore")

    def test_seed_exhaustion_raises_no_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt = td_path / "bc.pt"
            seeds_path = td_path / "seeds.json"
            write_synthetic_bc_ckpt(ckpt, seed=17)
            seeds_path.write_text(json.dumps(["ONLYONE000000001"]), encoding="utf-8")

            pool = SyntheticRolloutPool()
            cfg = TrainConfig(
                arm="plain",
                device="cpu",
                workers=1,
                steps=50,
                batch=20,
                checkpoint_every=50,
                out=td_path / "out",
                seed=17,
                seeds=seeds_path,
                bc_ckpt=ckpt,
                minibatch=8,
                epochs=1,
            )
            with self.assertRaises(RuntimeError):
                train(cfg, pool=pool)
            self.assertTrue(pool.closed)


if __name__ == "__main__":
    unittest.main()
