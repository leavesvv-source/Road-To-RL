"""Runs the Lua fixtures with LuaJIT and checks the snapshots they export against the Python schema."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lua_run
import schema

FORBIDDEN = {"seed", "pseudorandom", "rng", "id", "sort_id", "future", "order"}


def keys(x):
    if isinstance(x, dict):
        return set(x).union(*map(keys, x.values()))
    return set().union(*map(keys, x)) if isinstance(x, list) else set()


class Hud(unittest.TestCase):
    def test_fixtures_and_snapshots(self):
        with TemporaryDirectory() as tmp:
            dump = Path(tmp) / "snapshots.jsonl"
            code, text = lua_run.run(HERE / "test_hud.lua", HERE / "RoadAdvisor", dump)
            if code is None:
                self.skipTest("needs luajit or the lupa package")
            self.assertEqual(code, 0, text)
            self.assertIn("ALL_OK", text)
            snaps = [json.loads(line) for line in dump.read_text(encoding="utf-8").splitlines()]
        self.assertEqual({s["state"]["phase"] for s in snaps}, set(schema.PHASES))
        for s in snaps:
            phase = s["state"]["phase"]
            with self.subTest(phase):
                self.assertTrue(schema.valid(s))
                self.assertFalse(keys(s) & FORBIDDEN)
                self.assertEqual("shop" in s["state"], phase in ("shop", "pack_opening"))
                self.assertEqual("cash_out" in s["state"]["current_round"], phase == "round_eval")


if __name__ == "__main__":
    unittest.main()
