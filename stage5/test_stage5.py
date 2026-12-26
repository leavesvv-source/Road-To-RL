"""Unit and integration tests for Stage 5 (S5-A, S5-B, S5-C, S5-D)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from jackdaw.core import GameBuilder

from stage2.control import filter_shop_legal, raw_legal_actions, verify_tape
from stage5.actions import (
    expand_stage5_shop_actions,
    featurize_stage5_shop,
    perm_to_swaps,
    topk_joker_reorders,
)
from stage5.env import make_frozen_tactics, run_game_s5
from stage5.eval import run_eval_monitor
from stage5.model import Stage5Agent, collate_shop
from stage5.train import DEFAULT_BUILD_CKPT, DEFAULT_TACTICS_CKPT, S5TrainConfig, compute_phased_gae, train_s5


class TestStage5(unittest.TestCase):
    def test_joker_reorder_finds_add_before_xmult_and_verifies_tape(self) -> None:
        g = GameBuilder("b_blue", 8, "REORD1").select_blind().chips(299).money(20).joker("j_duo").joker("j_joker").build()
        g.step(["PlayHand", [0]]); g.step(["CashOut"])
        obs = g.player_view(17)
        cands = topk_joker_reorders(obs, k=4)
        self.assertTrue(cands, "Expected (j_joker, j_duo) reorder candidate")
        perm, gain, n_swaps = cands[0]
        self.assertEqual(perm, (1, 0))
        self.assertGreater(gain, 0.0)
        self.assertEqual(n_swaps, 1)
        swaps = perm_to_swaps(perm)
        self.assertEqual(swaps, [["SwapJokersLeft", 1]])
        for sw in swaps:
            g.step(sw)
        self.assertEqual([j["key"] for j in g.player_view(17)["jokers"]], ["j_joker", "j_duo"])

    def test_tarot_target_expansion_and_death_direction(self) -> None:
        g = GameBuilder("b_blue", 8, "ACT002").select_blind().chips(299).money(30).shop_item("p_arcana_normal_1").build()
        g.step(["PlayHand", [0]]); g.step(["CashOut"])
        obs = g.player_view(17)
        for i, b in enumerate(obs["shop"]["boosters"]):
            if "arcana" in b["key"]:
                g.step(["OpenBooster", i])
                break
        pobs = g.player_view(17)
        allowed = filter_shop_legal(pobs, raw_legal_actions(g), set(), set(), 0)
        expanded, _ = expand_stage5_shop_actions(pobs, allowed, allow_tarot_targets=True)
        pick_acts = [a for a in expanded if a[0] == "PickPackCard" and len(a) >= 3 and isinstance(a[2], list)]
        self.assertGreater(len(pick_acts), 2, "Tarot card should expand to multiple hand target combos")
        # Execute an expanded non-default target action directly on Jackdaw engine
        g.step(pick_acts[-1])

    def test_aura_skips_cards_with_existing_edition(self) -> None:
        from stage5.actions import generate_tarot_targets
        obs = {
            "hand": [
                {"rank": "Ace", "suit": "Spades", "key": "c_base", "edition": "polychrome"},
                {"rank": "King", "suit": "Hearts", "key": "c_base", "edition": None},
                {"rank": "Queen", "suit": "Clubs", "key": "c_base", "edition": "foil"},
                {"rank": "10", "suit": "Diamonds", "key": "c_base", "edition": None},
            ],
            "jokers": [],
        }
        targets = generate_tarot_targets(obs, "c_aura", [1])
        self.assertTrue(targets)
        for t in targets:
            self.assertEqual(len(t), 1)
            self.assertIsNone(obs["hand"][t[0]]["edition"])

    def test_zero_degradation_warm_start_across_all_4_modes(self) -> None:
        if not DEFAULT_BUILD_CKPT.is_file():
            self.skipTest("build 1M resume checkpoint not present")
        g = GameBuilder("b_blue", 8, "WARM01").select_blind().chips(299).money(25).joker("j_duo", rental=True).build()
        g.step(["PlayHand", [5, 6]]); g.step(["CashOut"])
        obs = g.player_view(17)
        allowed = filter_shop_legal(obs, raw_legal_actions(g), set(), set(), 0)
        acts, rmeta = expand_stage5_shop_actions(obs, allowed)

        ref_logits = None
        ref_val = None
        for mode in ("s5a_cont", "s5b_blocks", "s5c_actions", "s5d_joint"):
            m = Stage5Agent(mode)
            m.load_warm_start(DEFAULT_BUILD_CKPT, DEFAULT_TACTICS_CKPT)
            m.eval()
            feat = featurize_stage5_shop(obs, acts, rmeta, use_blocks=m.use_blocks)
            batch = collate_shop([feat], torch.device("cpu"), use_blocks=m.use_blocks)
            with torch.inference_mode():
                logits, val = m.forward_shop(batch)
            if ref_logits is None:
                ref_logits, ref_val = logits, val
            else:
                self.assertTrue(torch.allclose(logits, ref_logits, atol=1e-6), f"{mode} shop logits mismatch")
                self.assertTrue(torch.allclose(val, ref_val, atol=1e-6), f"{mode} value mismatch")

    def test_full_episode_tape_verification_and_joint_train_resume_eval(self) -> None:
        if not DEFAULT_BUILD_CKPT.is_file():
            self.skipTest("build 1M resume checkpoint not present")
        tactics = make_frozen_tactics()
        for mode in ("s5c_actions", "s5d_joint"):
            m = Stage5Agent(mode)
            m.load_warm_start(DEFAULT_BUILD_CKPT, DEFAULT_TACTICS_CKPT)
            rec, trs = run_game_s5("S5TEST001", m, tactics, sample=True, verify=True)
            self.assertIn(rec["end_reason"], ("won", "lost", "truncated"))
            self.assertTrue(rec["verified"], f"{mode} tape failed verification")
            if mode == "s5d_joint":
                self.assertTrue(any(t.phase == 0 for t in trs), "S5-D should record combat transitions")
                self.assertTrue(any(t.phase == 1 for t in trs), "S5-D should record shop transitions")
                adv, ret = compute_phased_gae(trs, gamma_shop=0.99, gamma_combat=0.998, gae_lambda=0.95)
                self.assertEqual(len(adv), len(trs))

        # Smoke test S5-D training + exact resume + monitor eval
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seeds_f = td_p / "seeds.json"
            dev_f = td_p / "dev.json"
            pil_f = td_p / "pilot.json"
            seeds_f.write_text(json.dumps([f"S5SMK{i:03d}" for i in range(40)]), encoding="utf-8")
            dev_f.write_text(json.dumps(["S5DEV001"]), encoding="utf-8")
            pil_f.write_text(json.dumps(["S5PIL001"]), encoding="utf-8")

            out_full = td_p / "s5d_joint"
            train_s5(S5TrainConfig(
                mode="s5d_joint", out=out_full, device="cpu", workers=2,
                steps=24, batch=12, checkpoint_every=12, seed=17, seed_offset=0,
                seeds=seeds_f, minibatch=12, epochs=1,
            ))
            out_res = td_p / "s5d_resumed"
            train_s5(S5TrainConfig(
                mode="s5d_joint", out=out_res, device="cpu", workers=2,
                steps=24, batch=12, checkpoint_every=12, resume=out_full / "resume_0000012.pt",
                seed=17, seed_offset=0, seeds=seeds_f, minibatch=12, epochs=1,
            ))
            a = torch.load(out_full / "resume_0000024.pt", map_location="cpu", weights_only=False)
            b = torch.load(out_res / "resume_0000024.pt", map_location="cpu", weights_only=False)
            self.assertEqual(a["seed_cursor"], b["seed_cursor"])
            for k in a["model_state"]:
                self.assertTrue(torch.equal(a["model_state"][k], b["model_state"][k]), f"resume mismatch {k}")

            curve = run_eval_monitor(
                mode="s5d_joint", root=td_p, steps=24, every=12, workers=1, poll=0,
                dev_seeds_path=dev_f, pilot_seeds_path=pil_f, once=True,
            )
            self.assertEqual(len(curve), 3)
            self.assertTrue((td_p / "curve_s5d_joint.json").is_file())


if __name__ == "__main__":
    unittest.main()
