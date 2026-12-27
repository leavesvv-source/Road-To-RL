"""The win estimate's arithmetic, taken out of policy.py so that neither torch nor the simulator is needed."""
import ast
import math
from pathlib import Path
import unittest

TREE = ast.parse((Path(__file__).resolve().parent / "policy.py").read_text(encoding="utf-8"))
CODE = [n for n in TREE.body if getattr(n, "name", None) in ("shifted", "outlook")]


def load(shift=2.0):
    env = dict(math=math, BACK="b_blue", STAKE=8)
    exec(compile(ast.Module(CODE, []), "policy", "exec"), env)
    return lambda *args: env["outlook"](*args, shift)


def table(back="b_blue", stake=8):
    return dict(run=dict(back=back, stake=stake))


RAW = [.99, .97, .95, .9, .85, .8, .75, .6]


class Outlook(unittest.TestCase):
    def test_only_the_last_step_is_corrected(self):
        got = load()(RAW, table(), 0)
        self.assertEqual(got["curve"][:7], RAW[:7])
        self.assertGreater(got["win"], RAW[7])
        self.assertLess(got["win"], RAW[6])
        self.assertEqual((got["win"], got["basis"]), (got["curve"][7], "sim"))

    def test_road_never_rises(self):
        got = load()([.9, .95, .5, .6, .7, .4, .45, .5], table(), 0)["curve"]
        self.assertEqual(got, sorted(got, reverse=True))

    def test_cleared_antes_are_certain(self):
        got = load()(RAW, table(), 7)
        self.assertEqual(got["curve"][:7], [1.0] * 7)
        self.assertTrue(.6 < got["win"] < 1)

    def test_other_decks_and_missing_critic(self):
        for t in (table(back="b_red"), table(stake=1)):
            got = load()(RAW, t, 0)
            self.assertEqual((got["win"], got["basis"]), (RAW[7], "outside"))
        self.assertEqual(load(None)(RAW, table(), 0)["basis"], "raw")
        self.assertEqual(load(None)(RAW, table(), 0)["win"], RAW[7])
        self.assertEqual(load()(None, table(), 0), dict(win=None, curve=None, basis="none"))

    def test_extremes_stay_chances(self):
        for raw in ([0.0] * 8, [1.0] * 8, [1.0] * 7 + [0.0]):
            for cleared in range(9):
                got = load()(raw, table(), cleared)
                self.assertTrue(all(0 <= p <= 1 for p in got["curve"]))


if __name__ == "__main__":
    unittest.main()
