"""Unit and integration tests for Stage 6."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from stage5.env import make_frozen_tactics
from stage6.eval import run_eval_monitor, select_best_step
from stage6.model import Stage6ActorCritic
from stage6.train import (
    DEFAULT_BUILD_CKPT,
    S6TrainConfig,
    lr_for_step,
    progressive_blind_reward,
    run_game_s6,
    train_s6,
)


class TestStage6(unittest.TestCase):
    def test_progressive_reward_totals_exact_1_20_and_cosine_lr(self) -> None:
        total = sum(progressive_blind_reward(a) for a in range(1, 9) for _ in range(3))
        self.assertAlmostEqual(total, 1.20, places=9)
        self.assertAlmostEqual(lr_for_step("s6a_fixed", 1_000_000, 2_000_000), 3e-4, places=9)
        self.assertAlmostEqual(lr_for_step("s6b_cosine", 0, 2_000_000), 1e-4, places=9)
        self.assertAlmostEqual(lr_for_step("s6b_cosine", 2_000_000, 2_000_000), 1e-5, places=9)
        self.assertAlmostEqual(lr_for_step("s6c_prog", 1_000_000, 2_000_000), 5.5e-5, places=9)

    def test_select_best_step_rolling_3(self) -> None:
        steps = [100, 200, 300, 400, 500]
        dev = {
            100: {"n": 200, "mean_blinds": 10.0, "ante_histogram": {"5": 190, "6": 10}},
            200: {"n": 200, "mean_blinds": 11.0, "ante_histogram": {"5": 170, "6": 30}},
            300: {"n": 200, "mean_blinds": 11.2, "ante_histogram": {"5": 170, "6": 30}},
            400: {"n": 200, "mean_blinds": 11.1, "ante_histogram": {"5": 170, "6": 30}},
            500: {"n": 200, "mean_blinds": 10.5, "ante_histogram": {"5": 185, "6": 15}},
        }
        # Center=300 has rolling mean A6=30/200=0.15 (highest!)
        self.assertEqual(select_best_step(steps, dev), 300)

    def test_warm_start_episode_resume_and_monitor(self) -> None:
        if not DEFAULT_BUILD_CKPT.is_file():
            self.skipTest("build 1M checkpoint missing")
        m = Stage6ActorCritic()
        m.load_warm_start(DEFAULT_BUILD_CKPT)
        rec, trs = run_game_s6("S6SMOKE1", m, make_frozen_tactics(), sample=True, progressive_reward=True, verify=True)
        self.assertTrue(rec["verified"])
        self.assertIn(rec["end_reason"], ("won", "lost", "truncated"))
        if rec["blinds"] > 0:
            self.assertGreater(sum(t.blind_reward for t in trs), 0.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf, df, pf = td_p / "seeds.json", td_p / "dev.json", td_p / "pilot.json"
            sf.write_text(json.dumps([f"S6T{i:03d}" for i in range(40)]), encoding="utf-8")
            df.write_text(json.dumps(["S6DEV01"]), encoding="utf-8")
            pf.write_text(json.dumps(["S6PIL01"]), encoding="utf-8")

            out1, out2 = td_p / "s6c_prog", td_p / "s6c_resumed"
            train_s6(S6TrainConfig(arm="s6c_prog", out=out1, device="cpu", workers=2, steps=24, batch=12, checkpoint_every=12, seed=17, seed_offset=0, seeds=sf, minibatch=12, epochs=1))
            train_s6(S6TrainConfig(arm="s6c_prog", out=out2, device="cpu", workers=2, steps=24, batch=12, checkpoint_every=12, resume=out1 / "resume_0000012.pt", seed=17, seed_offset=0, seeds=sf, minibatch=12, epochs=1))
            a = torch.load(out1 / "resume_0000024.pt", map_location="cpu", weights_only=False)
            b = torch.load(out2 / "resume_0000024.pt", map_location="cpu", weights_only=False)
            self.assertEqual(a["seed_cursor"], b["seed_cursor"])
            for k in a["model_state"]:
                self.assertTrue(torch.equal(a["model_state"][k], b["model_state"][k]), f"resume mismatch {k}")

            curve = run_eval_monitor(arm="s6c_prog", root=td_p, steps=24, every=12, workers=1, poll=0, dev_seeds_path=df, pilot_seeds_path=pf, once=True)
            self.assertTrue((td_p / "s6c_prog" / "panel" / "summary.json").is_file())
            self.assertTrue((td_p / "s6c_prog" / "panel_best" / "summary.json").is_file())
            self.assertTrue(len(curve) >= 3)


if __name__ == "__main__":
    unittest.main()
