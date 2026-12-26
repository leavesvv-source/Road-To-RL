"""Smoke and contract tests for stage2.control and stage2.evaluate (Blue Deck Gold Stake)."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import replay_export
from stage2.control import (
    BCShop,
    DEFAULT_BC_CHECKPOINT,
    FREE_ACTION_KINDS,
    TAPE_FORMAT,
    enumerate_hand_legal,
    feature_row,
    filter_shop_legal,
    is_win_state,
    run_game,
    verify_tape,
)
from stage2.evaluate import evaluate_seeds, load_seeds, summarize_records

RANK_VALUE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}


class SmokeTactics:
    """Simple public-only stub tactics used ONLY for smoke tests while Tactics trains."""

    def choose(self, obs: dict[str, Any], legal: list[list[Any]]) -> list[Any]:
        hand = obs.get("hand") or []
        plays = [a for a in legal if a[0] == "PlayHand"]
        if not plays:
            return legal[0]

        def score_play(act: list[Any]) -> tuple[int, int, int]:
            idxs = act[1]
            cards = [hand[i] for i in idxs if i < len(hand)]
            ranks = [RANK_VALUE.get(str(c.get("rank")), 1) for c in cards if not c.get("face_down")]
            suits = [str(c.get("suit") or "") for c in cards if not c.get("face_down")]
            rc = Counter(ranks)
            sc = Counter(suits)
            is_flush = len(cards) == 5 and sc and max(sc.values()) == 5
            top_mult = max(rc.values()) if rc else 1
            pair_bonus = 6 if is_flush else (top_mult * 2 + (1 if list(rc.values()).count(2) >= 2 else 0))
            return (pair_bonus, sum(ranks), len(idxs))

        return max(plays, key=score_play)


def _smoke_tactics_factory() -> SmokeTactics:
    return SmokeTactics()


def _bc_shop_factory() -> BCShop:
    return BCShop(DEFAULT_BC_CHECKPOINT)


class SpyBCShop:
    """Wraps BCShop to assert callback and action-filter contracts."""

    def __init__(self, inner: BCShop) -> None:
        self.inner = inner
        self.choose_calls = 0
        self.step_events: list[tuple[list[Any], str, str, int, list[str]]] = []
        self.finish_reasons: list[str] = []
        self.saw_free_action = False

    def choose(self, obs: dict[str, Any], allowed: list[list[Any]]) -> int:
        self.choose_calls += 1
        if any(a[0] in FREE_ACTION_KINDS for a in allowed):
            self.saw_free_action = True
        return self.inner.choose(obs, allowed)

    def on_step(
        self,
        move: list[Any],
        pre_phase: str,
        post_phase: str,
        post_ante: int,
        joker_keys: list[str],
    ) -> None:
        self.step_events.append((move, pre_phase, post_phase, post_ante, list(joker_keys)))

    def finish(self, end_reason: str) -> None:
        self.finish_reasons.append(end_reason)


class BrokenTactics:
    """Deliberately returns an illegal action to test explicit error logging."""

    def choose(self, obs: dict[str, Any], legal: list[list[Any]]) -> list[Any]:
        return ["PlayHand", [99]]


class ControlAndEvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bc_shop = BCShop(DEFAULT_BC_CHECKPOINT)

    def test_cpu_single_thread_and_no_tactics_import(self) -> None:
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertNotIn("stage2.tactics", sys.modules)

    def test_win_state_rules(self) -> None:
        self.assertFalse(is_win_state("game_over", 8, True))
        self.assertFalse(is_win_state("game_over", 9, True))
        self.assertFalse(is_win_state("game_over", 1, False))
        self.assertFalse(is_win_state("round_eval", 8, True))
        self.assertFalse(is_win_state("round_eval", 9, False))
        self.assertFalse(is_win_state("shop", 9, True))
        self.assertTrue(is_win_state("round_eval", 9, True))

    def test_enumerate_hand_legal_standard_and_cerulean_bell(self) -> None:
        obs = {
            "hand": [{"rank": "Ace", "suit": "Spades", "forced": False} for _ in range(8)]
        }
        raw = [["PlayHand", []], ["Discard", []], ["SortHand", "rank"]]
        std = enumerate_hand_legal(obs, raw)
        plays = [a for a in std if a[0] == "PlayHand"]
        discards = [a for a in std if a[0] == "Discard"]
        # sum_{k=1..5} C(8, k) = 8 + 28 + 56 + 70 + 56 = 218
        self.assertEqual(len(plays), 218)
        self.assertEqual(len(discards), 218)

        obs["hand"][3]["forced"] = True
        bell = enumerate_hand_legal(obs, [["PlayHand", []]])
        # sum_{k=1..5} C(7, k-1) = 1 + 7 + 21 + 35 + 35 = 99
        self.assertEqual(len(bell), 99)
        self.assertTrue(all(3 in a[1] for a in bell))

    def test_filter_shop_legal_blocks_free_and_sell_rebuy_loops(self) -> None:
        obs = {
            "phase": "shop",
            "run": {"back": "b_blue", "stake": 8},
            "shop": {"jokers": [{"key": "j_joker", "cost": 2}, {"key": "j_greedy_joker", "cost": 5}]},
            "jokers": [{"key": "j_joker", "sell_cost": 1}, {"key": "j_egg", "sell_cost": 3}],
        }
        raw = [
            ["BuyCard", 0],
            ["BuyCard", 1],
            ["SellCard", "jokers", 0],
            ["SellCard", "jokers", 1],
            ["SwapJokersLeft", 1],
            ["SwapJokersRight", 0],
            ["SortHand", "rank"],
            ["NextRound"],
        ]
        # Bought j_joker this shop -> cannot sell j_joker, CAN sell j_egg
        f1 = filter_shop_legal(obs, raw, bought_keys={"j_joker"}, sold_keys=set(), shop_visit_steps=1)
        self.assertNotIn(["SellCard", "jokers", 0], f1)
        self.assertIn(["SellCard", "jokers", 1], f1)
        self.assertTrue(all(a[0] not in FREE_ACTION_KINDS for a in f1))

        # Sold j_joker this shop -> cannot rebuy j_joker, CAN buy j_greedy_joker
        f2 = filter_shop_legal(obs, raw, bought_keys=set(), sold_keys={"j_joker"}, shop_visit_steps=1)
        self.assertNotIn(["BuyCard", 0], f2)
        self.assertIn(["BuyCard", 1], f2)

        # Visit cap reached -> forces NextRound
        f3 = filter_shop_legal(obs, raw, bought_keys=set(), sold_keys=set(), shop_visit_steps=50)
        self.assertEqual(f3, [["NextRound"]])

    def test_feature_row_dedup_remap_to_raw_index(self) -> None:
        obs = {
            "phase": "pack_opening",
            "run": {"back": "b_blue", "stake": 8},
            "game": {"dollars": 10, "ante": 2, "round": 4, "joker_slots": 5, "consumable_slots": 2},
            "current_round": {"reroll_cost": 5, "free_rerolls": 0},
            "jokers": [],
            "consumables": [],
            "shop": {},
            "pack": {
                "kind": "Arcana",
                "choices_remaining": 1,
                "cards": [{"key": "c_empress"}, {"key": "c_fool"}],
            },
        }
        allowed = [
            ["PickPackCard", 0, [0]],
            ["PickPackCard", 0, [1]],
            ["PickPackCard", 0, [2]],
            ["PickPackCard", 1],
            ["SkipPack"],
        ]
        feat, raw_indices = feature_row(obs, allowed)
        self.assertEqual(raw_indices, [0, 3, 4])
        self.assertEqual(len(feat[4]), 3)
        chosen_raw_idx = self.bc_shop.choose(obs, allowed)
        self.assertIn(chosen_raw_idx, raw_indices)

    def test_smoke_run_game_callbacks_verify_and_replay_export(self) -> None:
        spy = SpyBCShop(self.bc_shop)
        rec = run_game("SMOKE_BLUE8_01", SmokeTactics(), spy, verify=True)

        self.assertEqual(rec["format"], TAPE_FORMAT)
        self.assertEqual(rec["back"], "b_blue")
        self.assertEqual(rec["stake"], 8)
        self.assertEqual(rec["track"], "blue-8")
        self.assertIn(rec["end_reason"], ("won", "lost"))
        self.assertIsNone(rec["error"])
        self.assertTrue(rec["verified"])
        self.assertTrue(verify_tape(rec["seed"], rec["tape"], rec["final_state_hash"]))
        self.assertFalse(spy.saw_free_action)
        self.assertEqual(len(spy.step_events), len(rec["tape"]))
        self.assertEqual(spy.finish_reasons, [rec["end_reason"]])
        self.assertGreaterEqual(rec["blinds"], 1)
        self.assertTrue(rec["first_shop"])
        self.assertGreater(rec["shop_decisions"], 0)
        self.assertGreater(rec["play_count"], 0)

        # Verify SelectBlind callbacks received list of visible joker keys (str list)
        select_events = [e for e in spy.step_events if e[0][0] == "SelectBlind"]
        self.assertGreaterEqual(len(select_events), 2)
        for _mv, pre_p, post_p, post_a, jkeys in select_events:
            self.assertEqual(pre_p, "blind_select")
            self.assertEqual(post_p, "selecting_hand")
            self.assertIsInstance(post_a, int)
            self.assertIsInstance(jkeys, list)
            self.assertTrue(all(isinstance(k, str) for k in jkeys))

        # Check replay_export compatibility when g_won agrees with end_reason
        if rec["g_won"] == (rec["end_reason"] == "won"):
            exported = replay_export.export_replay(rec)
            self.assertEqual(len(exported["frames"]), len(rec["tape"]))

    def test_select_blind_reports_bought_joker_keys(self) -> None:
        """Buy first affordable shop joker, leave shop, and verify SelectBlind joker_keys."""

        class BuyFirstJokerSpy:
            def __init__(self) -> None:
                self.bought_key: str | None = None
                self.select_joker_keys: list[list[str]] = []
                self.finished: str | None = None

            def choose(self, obs: dict[str, Any], allowed: list[list[Any]]) -> int:
                if obs.get("phase") == "shop" and self.bought_key is None:
                    shop_jokers = (obs.get("shop") or {}).get("jokers") or []
                    for i, act in enumerate(allowed):
                        if act[0] == "BuyCard" and len(act) >= 2 and act[1] < len(shop_jokers):
                            key = str(shop_jokers[act[1]].get("key") or "")
                            if key.startswith("j_"):
                                self.bought_key = key
                                return i
                for exit_kind in ("NextRound", "SkipPack"):
                    for i, act in enumerate(allowed):
                        if act[0] == exit_kind:
                            return i
                return 0

            def on_step(self, move, pre_phase, post_phase, post_ante, joker_keys) -> None:
                if move[0] == "SelectBlind":
                    self.select_joker_keys.append(list(joker_keys))

            def finish(self, end_reason: str) -> None:
                self.finished = end_reason

        spy = BuyFirstJokerSpy()
        rec = run_game("SMOKE_BLUE8_01", SmokeTactics(), spy, verify=True)
        self.assertTrue(rec["verified"])
        self.assertEqual(spy.finished, rec["end_reason"])
        self.assertIsNotNone(spy.bought_key)
        self.assertTrue(any(spy.bought_key in ks for ks in spy.select_joker_keys))

    def test_truncation_and_error_handling(self) -> None:
        spy_trunc = SpyBCShop(self.bc_shop)
        trunc = run_game("SMOKE_TRUNC", SmokeTactics(), spy_trunc, max_steps=5, verify=True)
        self.assertEqual(trunc["end_reason"], "truncated")
        self.assertEqual(trunc["steps"], 5)
        self.assertTrue(trunc["verified"])
        self.assertEqual(spy_trunc.finish_reasons, ["truncated"])

        spy_err = SpyBCShop(self.bc_shop)
        err = run_game("SMOKE_ERR", BrokenTactics(), spy_err, verify=True)
        self.assertEqual(err["end_reason"], "error")
        self.assertIsNotNone(err["error"])
        self.assertFalse(err["verified"])
        self.assertEqual(spy_err.finish_reasons, ["error"])

    def test_known_train_ante8_loss_with_g_won_true_is_lost(self) -> None:
        """Verify using a TRAIN-split tape that game_over with g.won==True is classified as lost."""
        splits_path = _ROOT / "data/blue-8/splits.json"
        tapes_path = _ROOT / "data/blue-8/tapes.jsonl.gz"
        if not splits_path.exists() or not tapes_path.exists():
            self.skipTest("data/blue-8 not present")
        splits = json.loads(splits_path.read_text(encoding="utf-8"))["run_id_to_split"]
        target_id = "8a253e91-9fde-4402-a208-035332e0d1e6"
        self.assertEqual(splits.get(target_id), "train")

        rec_orig = None
        with gzip.open(tapes_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if target_id in line:
                    cand = json.loads(line)
                    if cand.get("id") == target_id:
                        rec_orig = cand
                        break
        self.assertIsNotNone(rec_orig)
        assert rec_orig is not None
        from jackdaw.core.game import Game

        g = Game.new("b_blue", 8, rec_orig["seed"])
        for mv in rec_orig["tape"]:
            g.step(mv)
        self.assertEqual(g.phase.value, "game_over")
        self.assertTrue(bool(g.won))
        self.assertFalse(is_win_state(g.phase.value, int(g.ante), bool(g.won)))

    def test_evaluate_seeds_sequential_and_workers_3(self) -> None:
        seeds = ["SMOKE_EVAL_1", "SMOKE_EVAL_2", "SMOKE_EVAL_3", "SMOKE_EVAL_4"]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            seeds_file = td_path / "seeds.json"
            seeds_file.write_text(json.dumps(seeds), encoding="utf-8")
            self.assertEqual(load_seeds(seeds_file, limit=3), seeds[:3])

            out_seq = td_path / "seq"
            recs_seq, sum_seq = evaluate_seeds(
                seeds[:2],
                out_seq,
                workers=1,
                tactics_factory=_smoke_tactics_factory,
                shop_factory=_bc_shop_factory,
            )
            self.assertEqual(sum_seq["n"], 2)
            self.assertEqual(sum_seq["errors"], 0)
            self.assertEqual(sum_seq["verified_count"], 2)
            self.assertEqual([r["seed"] for r in recs_seq], seeds[:2])

            out_par = td_path / "par"
            recs_par, sum_par = evaluate_seeds(
                seeds,
                out_par,
                workers=3,
                tactics_factory=_smoke_tactics_factory,
                shop_factory=_bc_shop_factory,
            )
            self.assertEqual(sum_par["n"], 4)
            self.assertEqual(sum_par["errors"], 0)
            self.assertEqual(sum_par["verified_count"], 4)
            self.assertEqual([r["seed"] for r in recs_par], seeds)
            self.assertEqual(sum_par["wins"] + sum_par["losses"] + sum_par["truncations"] + sum_par["errors"], 4)

            loaded_lines = []
            with gzip.open(out_par / "games.jsonl.gz", "rt", encoding="utf-8") as fh:
                for line in fh:
                    loaded_lines.append(json.loads(line))
            self.assertEqual(len(loaded_lines), 4)
            self.assertTrue(all(r["format"] == TAPE_FORMAT for r in loaded_lines))
            loaded_summary = json.loads((out_par / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded_summary["n"], 4)
            self.assertIn("ante_histogram", loaded_summary)
            self.assertIn("mean_blinds", loaded_summary)
            self.assertAlmostEqual(loaded_summary["win_rate"], loaded_summary["wins"] / 4.0)

    def test_summarize_win_rate_over_all_games_including_errors(self) -> None:
        fake = [
            {"end_reason": "won", "blinds": 24, "ante": 9, "verified": True, "first_shop": True},
            {"end_reason": "lost", "blinds": 3, "ante": 2, "verified": True, "first_shop": True},
            {"end_reason": "truncated", "blinds": 5, "ante": 2, "verified": True, "first_shop": True},
            {"end_reason": "error", "blinds": 0, "ante": 1, "verified": False, "first_shop": False, "error": "boom"},
        ]
        s = summarize_records(fake)
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["wins"], 1)
        self.assertEqual(s["losses"], 1)
        self.assertEqual(s["truncations"], 1)
        self.assertEqual(s["errors"], 1)
        self.assertAlmostEqual(s["win_rate"], 0.25)
        self.assertEqual(len(s["error_records"]), 1)


if __name__ == "__main__":
    unittest.main()
