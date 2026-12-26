"""Unit tests for stage4.build feature block."""
from __future__ import annotations

import copy
import random
import unittest

import numpy as np
from jackdaw.core import GameBuilder

from bc_pilot import dedup_legal
from stage2.control import filter_shop_legal, raw_legal_actions
from stage4 import build


def _make_shop_obs(seed: str = "BUILDTEST1", jokers: tuple[str, ...] = ("j_duo",)):
    gb = GameBuilder("b_blue", 8, seed).select_blind().chips(299).money(25)
    for jk in jokers:
        gb = gb.joker(jk)
    g = gb.build()
    g.step(["PlayHand", [5, 6]])
    g.step(["CashOut"])
    obs = g.player_view(17)
    actions = filter_shop_legal(obs, raw_legal_actions(g), set(), set(), 0)
    deduped, _, _ = dedup_legal(actions, 0)
    return g, obs, deduped


class TestBuildFeatures(unittest.TestCase):
    def test_dims_and_real_obs_shapes_and_finiteness(self) -> None:
        self.assertLessEqual(build.STATE_DIM, 125)
        self.assertLessEqual(build.CAND_DIM, 20)
        _, obs, acts = _make_shop_obs()
        s, c = build.features(obs, acts)
        self.assertEqual(s.dtype, np.float32)
        self.assertEqual(c.dtype, np.float32)
        self.assertEqual(s.shape, (build.STATE_DIM,))
        self.assertEqual(c.shape, (len(acts), build.CAND_DIM))
        self.assertTrue(np.isfinite(s).all())
        self.assertTrue(np.isfinite(c).all())
        self.assertTrue(np.any(s))
        self.assertTrue(np.any(c))

    def test_public_deck_order_invariance(self) -> None:
        _, obs, acts = _make_shop_obs()
        s0, c0 = build.features(obs, acts)
        rng = random.Random(12345)
        obs_shuf = copy.deepcopy(obs)
        rng.shuffle(obs_shuf["deck"])
        # Also mutate IDs -> must remain identical
        for j in obs_shuf["jokers"]:
            j["id"] = 42
        s1, c1 = build.features(obs_shuf, acts)
        np.testing.assert_array_equal(s0, s1)
        np.testing.assert_array_equal(c0, c1)

    def test_duo_mercury_planet_synergy_perturbation(self) -> None:
        _, obs, _ = _make_shop_obs(jokers=("j_duo",))
        # Inject Mercury (Pair) and Jupiter (Flush) into shop jokers area to test candidate synergy
        obs_m = copy.deepcopy(obs)
        obs_m["shop"]["jokers"] = [
            {"key": "c_mercury", "cost": 3, "sell_cost": 1, "debuff": False, "face_down": False, "ability": {}},
            {"key": "c_jupiter", "cost": 3, "sell_cost": 1, "debuff": False, "face_down": False, "ability": {}},
        ]
        acts = [["BuyCard", 0], ["BuyCard", 1], ["NextRound"]]
        _, c_with_duo = build.features(obs_m, acts)
        # Mercury (Pair) must have strictly higher planet-joker synergy than Jupiter (Flush)
        self.assertGreater(float(c_with_duo[0, 3]), float(c_with_duo[1, 3]))
        self.assertEqual(float(c_with_duo[0, 0]), 1.0)
        self.assertEqual(float(c_with_duo[1, 0]), 1.0)

        # Removing j_duo drops Mercury's planet-joker synergy to 0
        obs_no_duo = copy.deepcopy(obs_m)
        obs_no_duo["jokers"] = []
        _, c_no_duo = build.features(obs_no_duo, acts)
        self.assertEqual(float(c_no_duo[0, 3]), 0.0)
        self.assertGreater(float(c_with_duo[0, 3]), float(c_no_duo[0, 3]))

    def test_joker_ordering_add_mult_before_vs_after_xmult(self) -> None:
        _, obs_good, acts = _make_shop_obs(jokers=("j_joker", "j_duo"))  # +Mult then XMult
        _, obs_bad, _ = _make_shop_obs(jokers=("j_duo", "j_joker"))      # XMult then +Mult
        s_good, _ = build.features(obs_good, acts)
        s_bad, _ = build.features(obs_bad, acts)
        g_off = build.HAND_BLOCK_DIM + build.DECK_BLOCK_DIM + build.MAX_SLOTS * build.SLOT_DIM
        self.assertAlmostEqual(float(s_good[g_off + 3]), 1.0, places=5)  # ordered_ratio
        self.assertAlmostEqual(float(s_good[g_off + 4]), 0.0, places=5)  # misordered_ratio
        self.assertAlmostEqual(float(s_bad[g_off + 3]), 0.0, places=5)
        self.assertAlmostEqual(float(s_bad[g_off + 4]), 1.0, places=5)

    def test_no_econ_leakage(self) -> None:
        _, obs, acts = _make_shop_obs()
        s0, c0 = build.features(obs, acts)
        obs2 = copy.deepcopy(obs)
        obs2["game"]["dollars"] = 999
        obs2["game"]["discount_percent"] = 50
        obs2["game"]["interest_cap"] = 100
        obs2["vouchers"] = ["v_seed_money", "v_clearance_sale"]
        for j in obs2["jokers"]:
            j["stickers"]["rental"] = True
            j["stickers"]["eternal"] = True
        s1, c1 = build.features(obs2, acts)
        np.testing.assert_array_equal(s0, s1)
        np.testing.assert_array_equal(c0, c1)


if __name__ == "__main__":
    unittest.main()
