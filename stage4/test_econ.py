"""Unit tests for stage4.econ feature block."""
from __future__ import annotations

import copy
import unittest

import numpy as np
from jackdaw.core import GameBuilder

from bc_pilot import dedup_legal
from stage2.control import filter_shop_legal, raw_legal_actions
from stage4 import econ


def _make_shop_obs(seed: str = "ECONTEST1", money: int = 25, rental: bool = True, shop_item: str | None = None):
    gb = GameBuilder("b_blue", 8, seed).select_blind().chips(299).money(money)
    gb = gb.joker("j_duo", rental=rental)
    if shop_item:
        gb = gb.shop_item(shop_item)
    g = gb.build()
    g.step(["PlayHand", [5, 6]])
    g.step(["CashOut"])
    obs = g.player_view(17)
    actions = filter_shop_legal(obs, raw_legal_actions(g), set(), set(), 0)
    deduped, _, _ = dedup_legal(actions, 0)
    return g, obs, deduped


class TestEconFeatures(unittest.TestCase):
    def test_dims_and_real_obs_shapes_and_finiteness(self) -> None:
        self.assertLessEqual(econ.STATE_DIM, 80)
        self.assertLessEqual(econ.CAND_DIM, 20)
        _, obs, acts = _make_shop_obs()
        s, c = econ.features(obs, acts)
        self.assertEqual(s.dtype, np.float32)
        self.assertEqual(c.dtype, np.float32)
        self.assertEqual(s.shape, (econ.STATE_DIM,))
        self.assertEqual(c.shape, (len(acts), econ.CAND_DIM))
        self.assertTrue(np.isfinite(s).all())
        self.assertTrue(np.isfinite(c).all())
        self.assertTrue(np.any(s))
        self.assertTrue(np.any(c))

    def test_interest_brackets_and_after_rent_drop(self) -> None:
        _, obs, acts = _make_shop_obs(money=20, rental=True)
        # Set exact dollars=25 with 1 rental ($3) -> cur interest=5, after-rent=$22 -> interest=4 (drop=1)
        obs25 = copy.deepcopy(obs)
        obs25["game"]["dollars"] = 25
        obs25["game"]["interest_cap"] = 25
        obs25["game"]["interest_amount"] = 1
        obs25["game"]["rental_rate"] = 3
        s25, _ = econ.features(obs25, acts)
        self.assertAlmostEqual(float(s25[3]), 5.0 / 20.0, places=5)  # 5 brackets
        self.assertAlmostEqual(float(s25[4]), 5.0 / 20.0, places=5)  # $5 interest
        self.assertAlmostEqual(float(s25[5]), 1.0, places=5)         # at cap
        self.assertAlmostEqual(float(s25[8]), 3.0 / 15.0, places=5)  # $3 rent
        self.assertAlmostEqual(float(s25[10]), 4.0 / 20.0, places=5) # $4 after-rent interest
        self.assertAlmostEqual(float(s25[11]), 1.0 / 10.0, places=5) # $1 interest drop

        # Perturb to $28 -> after-rent=$25 -> no interest drop!
        obs28 = copy.deepcopy(obs25)
        obs28["game"]["dollars"] = 28
        s28, _ = econ.features(obs28, acts)
        self.assertAlmostEqual(float(s28[11]), 0.0, places=5)

    def test_no_double_discount_on_clearance_sale(self) -> None:
        g, obs0, _ = _make_shop_obs(seed="DISC002", money=50, shop_item="v_clearance_sale")
        for i, v in enumerate(obs0["shop"]["vouchers"]):
            if v["key"] == "v_clearance_sale":
                g.step(["RedeemVoucher", i])
                break
        obs1 = g.player_view(17)
        self.assertEqual(obs1["game"]["discount_percent"], 25)
        acts1 = dedup_legal(filter_shop_legal(obs1, raw_legal_actions(g), set(), set(), 0), 0)[0]
        s1, c1 = econ.features(obs1, acts1)
        # Owned voucher bit set for v_clearance_sale
        v_off = econ.CORE_DIM + econ.MAX_SLOTS * econ.SLOT_DIM
        self.assertEqual(float(s1[v_off + econ.VOUCHER_TO_IDX["v_clearance_sale"]]), 1.0)
        self.assertAlmostEqual(float(s1[13]), 0.25, places=5)
        # Immediate price for BuyCard equals exact card['cost']/20 (no second 25% discount!)
        for i, act in enumerate(acts1):
            if act[0] == "BuyCard":
                card = obs1["shop"]["jokers"][act[1]]
                self.assertAlmostEqual(float(c1[i, 0]), float(card["cost"]) / 20.0, places=6)

    def test_pack_pick_not_treated_as_purchase_and_rental_delta(self) -> None:
        g, obs, _ = _make_shop_obs(seed="PACK001", money=30)
        # Open first booster pack
        self.assertTrue(obs["shop"]["boosters"])
        g.step(["OpenBooster", 0])
        pobs = g.player_view(17)
        if pobs["phase"] == "pack_opening" and pobs["pack"]["cards"]:
            # Mark first pack card as rental joker with nonzero display cost
            pobs["pack"]["cards"][0]["key"] = "j_joker"
            pobs["pack"]["cards"][0]["cost"] = 6
            pobs["pack"]["cards"][0]["stickers"]["rental"] = True
            pacts = dedup_legal(filter_shop_legal(pobs, raw_legal_actions(g), set(), set(), 0), 0)[0]
            _, pc = econ.features(pobs, pacts)
            pick_idx = next(i for i, a in enumerate(pacts) if a[0] == "PickPackCard" and a[1] == 0)
            self.assertAlmostEqual(float(pc[pick_idx, 0]), 0.0, places=6)  # free pick, not purchase!
            self.assertGreater(float(pc[pick_idx, 4]), 0.0)               # +rental delta!

    def test_no_hand_or_deck_leakage_and_id_invariance(self) -> None:
        _, obs, acts = _make_shop_obs()
        s0, c0 = econ.features(obs, acts)
        obs2 = copy.deepcopy(obs)
        # Mutate hand levels, deck, and card IDs -> econ features MUST NOT change
        obs2["hands"]["Pair"]["level"] = 99
        obs2["hands"]["Pair"]["played"] = 50
        obs2["deck"] = list(reversed(obs2["deck"]))
        for j in obs2["jokers"]:
            j["id"] = 999999
        s1, c1 = econ.features(obs2, acts)
        np.testing.assert_array_equal(s0, s1)
        np.testing.assert_array_equal(c0, c1)


if __name__ == "__main__":
    unittest.main()
