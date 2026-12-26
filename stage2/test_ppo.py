#!/usr/bin/env python3
"""Pure synthetic unit tests for stage2/ppo.py."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest
from typing import Any

import numpy as np
import torch

from bc_pilot import CAND_DIM, CandidateScorer, STATE_DIM, collate
from stage2.ppo import (
    ActorCritic,
    BLIND_REWARD,
    EXPLORE_COEF,
    EXPLORE_RUN_CAP,
    PPOConfig,
    PPOShop,
    Transition,
    WIN_REWARD,
    ante_bucket,
    build_actor_critic,
    compute_episode_gae,
    extract_joker_pairs,
    init_novelty_counts_from_train_split,
    masked_categorical_stats,
    novelty_decay_factor,
    parse_args,
    ppo_update,
    train_ppo,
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
    owned = np.arange(1, 1 + owned_len, dtype=np.int64) if owned_len > 0 else np.array([0], dtype=np.int64)
    c_num = np.zeros((n_cands, CAND_DIM), dtype=np.float32)
    for i in range(n_cands):
        c_num[i, 0] = 0.1 * (i + 1)
        c_num[i, 2] = 1.0
        c_num[i, 4] = float(i) / 10.0
    c_kind = np.arange(1, 1 + n_cands, dtype=np.int64) % 64
    c_key = np.arange(1, 1 + n_cands, dtype=np.int64) % 512
    kinds = [f"Act{i}" for i in range(n_cands)]
    return (s_num, pack_id, owned, c_num, c_kind, c_key, 0, phase, kinds)


def write_synthetic_bc_ckpt(path: Path, seed: int = 17) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    scorer = CandidateScorer()
    state = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
    torch.save({"epoch": 1, "val_nll": 0.5, "model_state": state, "args": {"seed": str(seed)}}, path)
    return state


class TestPPO(unittest.TestCase):
    def test_actor_critic_matches_bc_scorer_and_policy_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "bc.pt"
            orig_state = write_synthetic_bc_ckpt(ckpt_path, seed=17)

            ac = ActorCritic()
            ac.load_bc_checkpoint(ckpt_path, torch.device("cpu"))
            ref = CandidateScorer()
            ref.load_state_dict(orig_state, strict=True)

            feats = [make_synthetic_feature(2, seed_val=0.2), make_synthetic_feature(4, seed_val=0.7)]
            *inp, _ = collate(feats, torch.device("cpu"))
            with torch.no_grad():
                ac_logits, values = ac(*inp)
                ref_logits = ref(*inp)

            self.assertTrue(torch.equal(ac_logits, ref_logits))
            self.assertEqual(tuple(values.shape), (2,))
            self.assertTrue(torch.isfinite(values).all())

            saved_path = Path(td) / "policy.pt"
            torch.save({"model_state": ac.scorer.state_dict()}, saved_path)
            loaded = torch.load(saved_path, map_location="cpu", weights_only=True)
            reloaded = CandidateScorer()
            reloaded.load_state_dict(loaded["model_state"], strict=True)
            with torch.no_grad():
                self.assertTrue(torch.equal(reloaded(*inp), ref_logits))

    def test_plain_and_explore_identical_initial_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_path = td_path / "bc.pt"
            write_synthetic_bc_ckpt(ckpt_path, seed=17)
            seeds_path = td_path / "seeds.json"
            seeds_path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

            cfg_plain = PPOConfig(arm="plain", seeds=seeds_path, out=td_path / "p", seed=17, bc_ckpt=ckpt_path)
            cfg_explore = PPOConfig(arm="explore", seeds=seeds_path, out=td_path / "e", seed=17, bc_ckpt=ckpt_path)
            m_plain, _ = build_actor_critic(cfg_plain, torch.device("cpu"))
            m_explore, _ = build_actor_critic(cfg_explore, torch.device("cpu"))

            sd_p = m_plain.state_dict()
            sd_e = m_explore.state_dict()
            self.assertEqual(list(sd_p.keys()), list(sd_e.keys()))
            for k in sd_p:
                self.assertTrue(torch.equal(sd_p[k], sd_e[k]), f"Mismatch in parameter {k}")

    def test_masked_categorical_stability_and_validation(self) -> None:
        logits = torch.tensor([[2.0, -1e9, 1e9], [0.0, math.log(3.0), -1e9]], dtype=torch.float32)
        mask = torch.tensor([[True, False, False], [True, True, False]], dtype=torch.bool)
        actions = torch.tensor([0, 1], dtype=torch.long)

        probs, _, entropy, action_logp = masked_categorical_stats(logits, mask, actions)
        assert action_logp is not None
        self.assertAlmostEqual(float(probs[0, 0]), 1.0, places=6)
        self.assertEqual(float(probs[0, 1]), 0.0)
        self.assertEqual(float(probs[0, 2]), 0.0)
        self.assertAlmostEqual(float(entropy[0]), 0.0, places=6)
        self.assertAlmostEqual(float(action_logp[0]), 0.0, places=6)

        self.assertAlmostEqual(float(probs[1, 0]), 0.25, places=6)
        self.assertAlmostEqual(float(probs[1, 1]), 0.75, places=6)
        expected_ent = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
        self.assertAlmostEqual(float(entropy[1]), expected_ent, places=6)
        self.assertAlmostEqual(float(action_logp[1]), math.log(0.75), places=6)

        with self.assertRaises(ValueError):
            masked_categorical_stats(logits, mask, torch.tensor([1, 1], dtype=torch.long))
        with self.assertRaises(ValueError):
            masked_categorical_stats(logits, torch.zeros_like(mask))
        bad_logits = logits.clone()
        bad_logits[0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            masked_categorical_stats(bad_logits, mask)

    def test_compute_episode_gae_exact_and_validation(self) -> None:
        rewards = [0.0, 0.05, 1.05]
        values = [0.2, 0.4, 0.6]
        gamma, lam = 0.99, 0.95
        adv, ret = compute_episode_gae(rewards, values, gamma=gamma, gae_lambda=lam)

        d2 = 1.05 + gamma * 0.0 - 0.6
        a2 = d2
        d1 = 0.05 + gamma * 0.6 - 0.4
        a1 = d1 + gamma * lam * a2
        d0 = 0.0 + gamma * 0.4 - 0.2
        a0 = d0 + gamma * lam * a1

        np.testing.assert_allclose(adv, np.array([a0, a1, a2], dtype=np.float32), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ret, adv + np.array(values, dtype=np.float32), rtol=1e-5, atol=1e-6)

        with self.assertRaises(FloatingPointError):
            compute_episode_gae([0.0, float("nan")], [0.1, 0.2], gamma=0.99, gae_lambda=0.95)

    def test_reward_assignment_blinds_skips_win_and_discard_pre_choice(self) -> None:
        torch.manual_seed(17)
        model = ActorCritic()
        feat_fn = lambda obs, allowed: (make_synthetic_feature(len(allowed)), list(range(len(allowed))))
        shop = PPOShop(model=model, feature_row_fn=feat_fn, arm="plain", total_steps=100)

        # Blind beaten before first shop choice must be discarded.
        shop.on_step(["PlayHand", [0]], "play", "round_eval", 1, [])
        self.assertEqual(len(shop.ep_transitions), 0)
        self.assertAlmostEqual(shop.ep_discarded_pre_choice_reward, BLIND_REWARD)

        # First shop choice.
        idx0 = shop.choose({}, [["NextRound"], ["Reroll"]])
        self.assertIn(idx0, (0, 1))
        # SkipBlind must NOT give blind reward.
        shop.on_step(["SkipBlind"], "blind_select", "blind_select", 1, [])
        # SelectBlind in plain arm must NOT give explore bonus.
        shop.on_step(["SelectBlind"], "blind_select", "play", 1, ["j_a", "j_b"])
        # Entry into round_eval counts once; staying in round_eval does not double count.
        shop.on_step(["PlayHand", [0]], "play", "round_eval", 1, [])
        shop.on_step(["CashOut"], "round_eval", "round_eval", 1, [])
        self.assertAlmostEqual(shop.ep_transitions[0].reward, BLIND_REWARD)

        # Second shop choice followed by another passed blind and win WITHOUT finish() callback.
        shop.choose({}, [["NextRound"], ["Reroll"], ["BuyCard", 0]])
        shop.on_step(["PlayHand", [0]], "play", "round_eval", 8, [])
        ep_stat = shop.finalize_episode({"end_reason": "won", "blinds": 3, "ante": 8})

        self.assertAlmostEqual(shop.ep_transitions[0].reward, BLIND_REWARD)
        self.assertAlmostEqual(shop.ep_transitions[1].reward, BLIND_REWARD + WIN_REWARD)
        self.assertAlmostEqual(ep_stat["blind_reward"], 2 * BLIND_REWARD)
        self.assertAlmostEqual(ep_stat["win_reward"], WIN_REWARD)
        self.assertAlmostEqual(ep_stat["explore_bonus"], 0.0)

        # Calling finish() matching record must NOT double count win reward.
        shop.reset_episode(2)
        shop.choose({}, [["NextRound"]])
        shop.finish("won")
        ep_stat2 = shop.finalize_episode({"end_reason": "won", "blinds": 1, "ante": 8})
        self.assertAlmostEqual(ep_stat2["win_reward"], WIN_REWARD)

        # Mismatched finish() vs record must fail loudly.
        shop.reset_episode(3)
        shop.choose({}, [["NextRound"]])
        shop.finish("lost")
        with self.assertRaises(RuntimeError):
            shop.finalize_episode({"end_reason": "won", "blinds": 1, "ante": 8})

        # Controller error must fail loudly.
        shop.reset_episode(4)
        with self.assertRaises(RuntimeError):
            shop.finalize_episode({"end_reason": "error"})

    def test_explore_bonus_formula_buckets_cap_decay_and_once_per_ep(self) -> None:
        self.assertEqual(ante_bucket(1), "1-2")
        self.assertEqual(ante_bucket(2), "1-2")
        self.assertEqual(ante_bucket(3), "3-5")
        self.assertEqual(ante_bucket(5), "3-5")
        self.assertEqual(ante_bucket(6), "6-8")
        self.assertEqual(ante_bucket(8), "6-8")
        self.assertEqual(extract_joker_pairs(["j_b", "j_a", "__face_down__"]), {("j_a", "j_b")})

        # Linear decay over final 30% of transitions.
        self.assertAlmostEqual(novelty_decay_factor(0, 100), 1.0)
        self.assertAlmostEqual(novelty_decay_factor(70, 100), 1.0)
        self.assertAlmostEqual(novelty_decay_factor(85, 100), 0.5)
        self.assertAlmostEqual(novelty_decay_factor(100, 100), 0.0)

        torch.manual_seed(17)
        model = ActorCritic()
        feat_fn = lambda obs, allowed: (make_synthetic_feature(len(allowed)), list(range(len(allowed))))
        novelty: dict[tuple[str, tuple[str, str]], int] = {("1-2", ("j_a", "j_b")): 3}
        shop = PPOShop(
            model=model,
            feature_row_fn=feat_fn,
            arm="explore",
            total_steps=100,
            novelty_counts=novelty,
        )

        # Episode 1 at global_steps_base=0 (decay=1.0).
        shop.reset_episode(0)
        shop.choose({}, [["NextRound"]])
        # Two pairs in bucket 1-2: (j_a, j_b) with N=3 -> 0.5, (j_a, j_c) & (j_b, j_c) with N=0 -> 1.0 each.
        shop.on_step(["SelectBlind"], "blind_select", "play", 2, ["j_c", "j_a", "j_b"])
        expected_b1 = EXPLORE_COEF * ((0.5 + 1.0 + 1.0) / 3.0)
        self.assertAlmostEqual(shop.ep_explore_bonus, expected_b1, places=7)

        # Repeating same pairs in same bucket ("1-2", ante 2) adds 0.0.
        shop.on_step(["SelectBlind"], "blind_select", "play", 2, ["j_a", "j_b", "j_c"])
        self.assertAlmostEqual(shop.ep_explore_bonus, expected_b1, places=7)

        # Same pair in different ante bucket ("3-5", ante 3) DOES get bonus.
        shop.on_step(["SelectBlind"], "blind_select", "play", 3, ["j_a", "j_b"])
        expected_b2 = EXPLORE_COEF * 1.0
        self.assertAlmostEqual(shop.ep_explore_bonus, expected_b1 + expected_b2, places=7)

        # Novelty counts are NOT incremented until episode finishes.
        self.assertEqual(novelty[("1-2", ("j_a", "j_b"))], 3)
        shop.finalize_episode({"end_reason": "lost", "blinds": 1, "ante": 3})
        # Incremented exactly once per bucket per pair for the episode.
        self.assertEqual(novelty[("1-2", ("j_a", "j_b"))], 4)
        self.assertEqual(novelty[("1-2", ("j_a", "j_c"))], 1)
        self.assertEqual(novelty[("3-5", ("j_a", "j_b"))], 1)

        # Verify per-run cap 0.10.
        shop.reset_episode(0)
        shop.choose({}, [["NextRound"]])
        for i in range(10):
            shop.on_step(["SelectBlind"], "blind_select", "play", 1, [f"j_cap_{i}_a", f"j_cap_{i}_b"])
        self.assertAlmostEqual(shop.ep_explore_bonus, EXPLORE_RUN_CAP, places=7)
        shop.finalize_episode({"end_reason": "lost", "blinds": 0, "ante": 1})

        # Verify decay applied at step 85 (0.5x).
        shop.reset_episode(85)
        shop.choose({}, [["NextRound"]])
        shop.on_step(["SelectBlind"], "blind_select", "play", 6, ["j_late_1", "j_late_2"])
        self.assertAlmostEqual(shop.ep_explore_bonus, EXPLORE_COEF * 0.5, places=7)
        shop.finalize_episode({"end_reason": "lost", "blinds": 0, "ante": 6})

    def test_init_novelty_counts_from_train_split_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            splits_path = td_path / "splits.json"
            data_path = td_path / "shop_pack.jsonl.gz"

            splits = {"r_train_1": "train", "r_train_2": "train", "r_val": "val", "r_test": "imitation_test"}
            splits_path.write_text(json.dumps(splits), encoding="utf-8")

            rows = [
                # Train run 1, round 1, first shop obs -> counts (1-2, (j_a, j_b)).
                {
                    "run_id": "r_train_1",
                    "phase": "shop",
                    "observation": {
                        "game": {"ante": 1, "round": 1},
                        "jokers": [{"key": "j_b"}, {"key": "j_a"}, {"key": "j_hidden", "face_down": True}],
                    },
                },
                # Train run 1, round 1, SECOND shop obs (after buy) -> must be ignored (only first shop per round).
                {
                    "run_id": "r_train_1",
                    "phase": "shop",
                    "observation": {
                        "game": {"ante": 1, "round": 1},
                        "jokers": [{"key": "j_a"}, {"key": "j_b"}, {"key": "j_second_obs"}],
                    },
                },
                # Train run 1, round 2, still ante 2 (bucket 1-2) with same pair -> still counted ONCE for r_train_1.
                {
                    "run_id": "r_train_1",
                    "phase": "shop",
                    "observation": {
                        "game": {"ante": 2, "round": 2},
                        "jokers": [{"key": "j_a"}, {"key": "j_b"}],
                    },
                },
                # Train run 1, pack_opening -> ignored.
                {
                    "run_id": "r_train_1",
                    "phase": "pack_opening",
                    "observation": {
                        "game": {"ante": 3, "round": 3},
                        "jokers": [{"key": "j_pack_1"}, {"key": "j_pack_2"}],
                    },
                },
                # Train run 2, round 1 -> also has (1-2, (j_a, j_b)) -> count becomes 2.
                {
                    "run_id": "r_train_2",
                    "phase": "shop",
                    "observation": {
                        "game": {"ante": 1, "round": 1},
                        "jokers": [{"key": "j_a"}, {"key": "j_b"}],
                    },
                },
                # Val and imitation_test must NEVER be counted.
                {
                    "run_id": "r_val",
                    "phase": "shop",
                    "observation": {
                        "game": {"ante": 1, "round": 1},
                        "jokers": [{"key": "j_val_1"}, {"key": "j_val_2"}],
                    },
                },
                {
                    "run_id": "r_test",
                    "phase": "shop",
                    "observation": {
                        "game": {"ante": 1, "round": 1},
                        "jokers": [{"key": "j_test_1"}, {"key": "j_test_2"}],
                    },
                },
            ]
            with gzip.open(data_path, "wt", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")

            counts, meta = init_novelty_counts_from_train_split(data_path, splits_path)
            self.assertEqual(counts, {("1-2", ("j_a", "j_b")): 2})
            self.assertEqual(meta["mode"], "train_split")
            self.assertEqual(meta["train_runs"], 2)
            self.assertEqual(meta["skipped_non_train_rows"], 2)

    def test_ppo_update_improves_rewarded_action_and_checks_numerics(self) -> None:
        torch.manual_seed(17)
        model = ActorCritic()
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        feat = make_synthetic_feature(2, seed_val=0.3)
        *inp, _ = collate([feat], torch.device("cpu"))

        with torch.no_grad():
            logits0, val0 = model(*inp)
            probs0, logp0, _, _ = masked_categorical_stats(logits0, inp[6])
            p_act0_before = float(probs0[0, 0].item())

        trs = []
        advs = []
        rets = []
        for i in range(16):
            act = 0 if i % 2 == 0 else 1
            trs.append(
                Transition(
                    feature=feat,
                    action=act,
                    old_logp=float(logp0[0, act].item()),
                    old_value=float(val0[0].item()),
                    reward=1.0 if act == 0 else 0.0,
                )
            )
            advs.append(1.0 if act == 0 else -1.0)
            rets.append(1.0 if act == 0 else 0.0)

        cfg = PPOConfig(
            arm="plain",
            seeds=Path("unused.json"),
            out=Path("unused"),
            epochs=4,
            minibatch=8,
            lr=3e-3,
        )
        stats = ppo_update(
            model,
            opt,
            trs,
            np.array(advs, dtype=np.float32),
            np.array(rets, dtype=np.float32),
            cfg,
            torch.device("cpu"),
            np.random.default_rng(17),
        )
        for v in stats.values():
            self.assertTrue(math.isfinite(v))

        with torch.no_grad():
            logits1, _ = model(*inp)
            probs1, _, _, _ = masked_categorical_stats(logits1, inp[6])
            p_act0_after = float(probs1[0, 0].item())
        self.assertGreater(p_act0_after, p_act0_before)

        # NaN advantage must fail loudly.
        bad_adv = np.array(advs, dtype=np.float32)
        bad_adv[0] = float("nan")
        with self.assertRaises(FloatingPointError):
            ppo_update(model, opt, trs, bad_adv, np.array(rets, dtype=np.float32), cfg, torch.device("cpu"), np.random.default_rng(17))

    def test_end_to_end_synthetic_train_ppo_budget_slicing_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_path = td_path / "bc.pt"
            write_synthetic_bc_ckpt(ckpt_path, seed=17)
            seeds_path = td_path / "rl_seeds.json"
            seeds_path.write_text(json.dumps(["S0", "S1", "S2", "S3", "S4", "S5"]), encoding="utf-8")

            # Deterministic synthetic game runner with variable choice counts (including a 0-choice loss).
            ep_plan = {
                "S0": (4, "lost", 1, ["j_a", "j_b"]),
                "S1": (0, "lost", 1, []),
                "S2": (7, "won", 8, ["j_a", "j_c"]),
                "S3": (6, "lost", 3, ["j_b", "j_c"]),
                "S4": (5, "lost", 4, ["j_d", "j_e"]),
                "S5": (7, "won", 8, ["j_e", "j_f"]),
            }

            def fake_feature_row(obs: dict[str, Any], allowed: list[Any]) -> tuple[tuple[Any, ...], list[int]]:
                # Dedup simulates returning subset indices into raw allowed.
                n_cands = max(1, len(allowed) - 1)
                return make_synthetic_feature(n_cands, seed_val=float(obs["step"]) / 10.0), list(range(n_cands))

            def fake_run_game(seed: Any, tactics: Any, shop: PPOShop) -> dict[str, Any]:
                n_choices, end_reason, ante, jokers = ep_plan[seed]
                # Pre-choice blind pass on Ante 1 Small Blind (discarded).
                shop.on_step(["PlayHand", [0]], "play", "round_eval", 1, [])
                for step in range(n_choices):
                    allowed = [["NextRound"], ["Reroll"], ["BuyCard", 0], ["BuyCard", 0]]
                    raw_idx = shop.choose({"step": step}, allowed)
                    assert 0 <= raw_idx < len(allowed)
                    if step == 0:
                        shop.on_step(["SelectBlind"], "blind_select", "play", ante, jokers)
                        shop.on_step(["PlayHand", [0]], "play", "round_eval", ante, [])
                # Deliberately omit shop.finish() on even seeds to verify record-based finalization.
                if seed in ("S1", "S3", "S5"):
                    shop.finish(end_reason)
                return {
                    "back": "b_blue",
                    "stake": 8,
                    "seed": seed,
                    "id": f"sim-{seed}",
                    "track": "blue-8",
                    "tape": [],
                    "end_reason": end_reason,
                    "final_state_hash": "0" * 16,
                    "blinds": 2 if n_choices > 0 else 1,
                    "ante": ante,
                }

            reports = {}
            for arm in ("plain", "explore"):
                out_dir = td_path / arm
                cfg = PPOConfig(
                    arm=arm,
                    seeds=seeds_path,
                    out=out_dir,
                    steps=25,
                    batch=10,
                    seed=17,
                    bc_ckpt=ckpt_path,
                    zero_init_novelty=True,
                    epochs=2,
                    minibatch=8,
                )
                rep = train_ppo(
                    cfg,
                    run_game_fn=fake_run_game,
                    feature_row_fn=fake_feature_row,
                    tactics=object(),
                )
                reports[arm] = rep

                self.assertEqual(rep["totals"]["choices_used"], 25)
                self.assertGreaterEqual(rep["totals"]["choices_collected"], 25)
                self.assertTrue(rep["batches"][-1]["sliced"])
                self.assertGreater(rep["totals"]["training_n"], 0)
                self.assertEqual(rep["totals"]["errors"], 0)

                policy_path = out_dir / "policy.pt"
                metrics_path = out_dir / "metrics.json"
                self.assertTrue(policy_path.exists())
                self.assertTrue(metrics_path.exists())

                ckpt = torch.load(policy_path, map_location="cpu", weights_only=True)
                self.assertEqual(set(ckpt.keys()), {"model_state"})
                scorer = CandidateScorer()
                scorer.load_state_dict(ckpt["model_state"], strict=True)

                metrics_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
                self.assertEqual(metrics_disk["totals"]["choices_used"], 25)
                for b in metrics_disk["batches"]:
                    for key in ("n", "choices_collected", "choices_used", "rewards_total", "bonus_total", "wins", "losses", "seed", "steps_per_sec", "errors"):
                        self.assertIn(key, b)

            self.assertEqual(reports["plain"]["totals"]["total_bonus"], 0.0)
            self.assertGreater(reports["explore"]["totals"]["total_bonus"], 0.0)
            self.assertEqual(reports["explore"]["novelty_init"]["mode"], "zero")

    def test_fail_loud_controller_and_feature_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_path = td_path / "bc.pt"
            write_synthetic_bc_ckpt(ckpt_path, seed=17)
            seeds_path = td_path / "seeds.json"
            seeds_path.write_text(json.dumps(["S_ERR"]), encoding="utf-8")

            cfg = PPOConfig(
                arm="plain",
                seeds=seeds_path,
                out=td_path / "err",
                steps=5,
                batch=5,
                seed=17,
                bc_ckpt=ckpt_path,
            )
            with self.assertRaises(RuntimeError):
                train_ppo(
                    cfg,
                    run_game_fn=lambda seed, tactics, shop: {"end_reason": "error"},
                    feature_row_fn=lambda obs, allowed: (make_synthetic_feature(1), [0]),
                    tactics=object(),
                )

            # Out-of-bounds raw index from feature_row must fail loudly.
            model = ActorCritic()
            bad_shop = PPOShop(
                model=model,
                feature_row_fn=lambda obs, allowed: (make_synthetic_feature(1), [99]),
                arm="plain",
                total_steps=10,
            )
            with self.assertRaises(ValueError):
                bad_shop.choose({}, [["NextRound"]])

    def test_cli_parse_args_matches_spec(self) -> None:
        cfg = parse_args(
            [
                "--arm",
                "explore",
                "--seeds",
                "results/stage2/rl_seeds.json",
                "--out",
                "results/stage2/explore",
                "--steps",
                "8192",
                "--batch",
                "1024",
                "--seed",
                "17",
            ]
        )
        self.assertEqual(cfg.arm, "explore")
        self.assertEqual(cfg.seeds, Path("results/stage2/rl_seeds.json"))
        self.assertEqual(cfg.out, Path("results/stage2/explore"))
        self.assertEqual(cfg.steps, 8192)
        self.assertEqual(cfg.batch, 1024)
        self.assertEqual(cfg.seed, 17)
        self.assertAlmostEqual(cfg.clip_eps, 0.2)
        self.assertAlmostEqual(cfg.gamma, 0.99)
        self.assertAlmostEqual(cfg.gae_lambda, 0.95)
        self.assertAlmostEqual(cfg.ent_coef, 0.01)
        self.assertAlmostEqual(cfg.lr, 3e-4)
        self.assertEqual(cfg.epochs, 4)
        self.assertEqual(cfg.minibatch, 128)


if __name__ == "__main__":
    unittest.main()
