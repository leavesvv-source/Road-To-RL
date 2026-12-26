#!/usr/bin/env python3
"""Unit tests for bc_pilot.py (schema, dedup, leakage guards, and end-to-end torch pilot)."""
from __future__ import annotations

import gzip, json, subprocess, sys, tempfile, unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def make_card(key: str, cost: int = 4, sell: int = 2, stickers: dict | None = None, edition: str | None = None, front: str | None = None, face_down: bool = False) -> dict:
    return {
        "key": key, "cost": cost, "sell_cost": sell, "edition": edition, "front": front,
        "face_down": face_down, "debuff": False, "seal": None, "id": 999999999,
        "stickers": stickers or {"eternal": False, "perishable": False, "perish_tally": None, "rental": False, "pinned": False},
    }


def make_row(run_id: str, phase: str, legal: list, label: int, back: str = "b_blue", stake: int = 8) -> dict:
    obs = {
        "run": {"back": back, "stake": stake, "win_ante": 8, "won": True},
        "game": {"dollars": 10, "ante": 2, "round": 4, "joker_slots": 5, "consumable_slots": 2},
        "current_round": {"reroll_cost": 5, "free_rerolls": 0},
        "shop": {
            "jokers": [make_card("j_popcorn", 5, 2, {"eternal": True, "perishable": False, "perish_tally": None, "rental": True, "pinned": False}), make_card("c_venus", 3, 1)],
            "vouchers": [make_card("v_grabber", 10, 5)],
            "boosters": [make_card("p_buffoon_normal_1", 4, 2)],
        },
        "pack": {"kind": "Buffoon", "choices_remaining": 1, "cards": [make_card("j_joker", 2, 1), make_card("j_greedy", 5, 2, edition="foil")]} if phase == "pack_opening" else None,
        "jokers": [make_card("j_clever", 4, 2, edition="holo")],
        "consumables": [make_card("c_fool", 3, 1)],
        "hand": [make_card("c_base", 1, 1, front="S_A")],
    }
    return {"run_id": run_id, "step": 99, "phase": phase, "observation": obs, "legal": legal, "action": legal[label], "label": label}


@unittest.skipUnless(HAS_TORCH, "requires numpy and torch")
class TestBCPilot(unittest.TestCase):
    def test_dedup_and_remap(self) -> None:
        import bc_pilot as bp
        legal = [["PickPackCard", 0, [0]], ["PickPackCard", 0, [1]], ["PickPackCard", 1, [0]], ["SkipPack"]]
        deduped, new_label, dropped = bp.dedup_legal(legal, 2)
        self.assertEqual(deduped, [["PickPackCard", 0], ["PickPackCard", 1], ["SkipPack"]])
        self.assertEqual(new_label, 1)
        self.assertEqual(dropped, 1)
        with self.assertRaises(ValueError):
            bp.dedup_legal(legal, 4)
        with self.assertRaises(ValueError):
            bp.dedup_legal(legal, True)

    def test_blue_gold_guard_and_card_resolution(self) -> None:
        import bc_pilot as bp
        bad = make_row("r1", "shop", [["NextRound"]], 0, back="b_red", stake=1)
        with self.assertRaises(ValueError):
            bp.featurize(bad)
        good = make_row("r1", "shop", [["BuyCard", 0], ["BuyAndUse", 1], ["RedeemVoucher", 0], ["OpenBooster", 0], ["SellCard", "jokers", 0], ["SellCard", "consumables", 0], ["UseConsumable", 0], ["Reroll"], ["NextRound"]], 0)
        ex, dropped = bp.featurize(good)
        self.assertEqual(dropped, 0)
        self.assertEqual(ex[0].shape, (bp.STATE_DIM,))
        self.assertEqual(ex[3].shape, (9, bp.CAND_DIM))
        c, price = bp.resolve_card(good["observation"], ["BuyCard", 0])
        self.assertEqual(c["key"], "j_popcorn")
        self.assertEqual(price, 5.0)
        self.assertEqual(bp.card_key(make_card("j_secret", face_down=True)), "__face_down__")

    def test_end_to_end_cli_and_test_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rows = [
                make_row("tr1", "shop", [["BuyCard", 0], ["BuyCard", 1], ["NextRound"]], 0),
                make_row("tr1", "shop", [["OpenBooster", 0], ["NextRound"]], 1),
                make_row("tr2", "pack_opening", [["PickPackCard", 0], ["PickPackCard", 0], ["PickPackCard", 1], ["SkipPack"]], 2),
                make_row("va1", "shop", [["BuyCard", 0], ["NextRound"]], 0),
                make_row("va1", "pack_opening", [["PickPackCard", 0], ["SkipPack"]], 0),
                # Held-out imitation_test row intentionally has wrong back/stake to prove it is never featurized!
                make_row("te1", "shop", [["NextRound"]], 0, back="b_red", stake=1),
            ]
            data_path = p / "blue8.jsonl.gz"
            with gzip.open(data_path, "wt", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            splits_path = p / "splits.json"
            splits_path.write_text(json.dumps({"tr1": "train", "tr2": "train", "va1": "val", "te1": "imitation_test"}))
            out_dir = p / "out"
            cmd = [sys.executable, str(Path(__file__).with_name("bc_pilot.py")), "--data", str(data_path), "--splits", str(splits_path), "--out", str(out_dir), "--device", "cpu", "--epochs", "2", "--seed", "17"]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "bc_pilot_seed17_best.pt").exists())
            metrics = json.loads((out_dir / "metrics.json").read_text())
            self.assertEqual(metrics["counts"]["train_rows"], 3)
            self.assertEqual(metrics["counts"]["val_rows"], 2)
            self.assertEqual(metrics["counts"]["skipped_imitation_test_rows"], 1)
            self.assertEqual(metrics["counts"]["dedup_options_dropped"], 1)
            self.assertIsNotNone(metrics["bc_best"]["val"]["nll"])
            self.assertIn("shop", metrics["bc_best"]["val"]["per_phase"])
            self.assertIn("pack_opening", metrics["bc_best"]["val"]["per_phase"])
            self.assertIn("non_next_round", metrics["baseline_freq"]["val"])
            self.assertIn("non_next_round", metrics["bc_best"]["val"])


if __name__ == "__main__":
    unittest.main()
