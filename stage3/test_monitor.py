"""Tests for stage3.monitor (synthetic fast unit tests + 2-seed real BC smoke CLI test)."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from stage2.control import DEFAULT_BC_CHECKPOINT
from stage2.evaluate import load_seeds
from stage2.panel import wilson_interval as stage2_wilson_interval
from stage3 import monitor

SMOKE_SEEDS_PATH = Path("results/stage2/smoke_seeds.json")


class _StubTactics:
    def choose(self, obs, hand_legal):
        return hand_legal[0]


class _StubShop:
    def __init__(self, ckpt: Path) -> None:
        self.ckpt = ckpt

    def choose(self, obs, allowed):
        return 0


def _fake_record(seed: str, *, end_reason: str = "lost", ante: int = 3, blinds: int = 6, verified: bool = True, error: str | None = None) -> dict:
    return {
        "format": "jackdaw-arena.tape/1",
        "id": f"id-{seed}",
        "engine_version": "1.3.0",
        "action_version": 3,
        "track": "blue-8",
        "back": "b_blue",
        "stake": 8,
        "seed": seed,
        "max_steps": 2000,
        "end_on_win": True,
        "max_free_moves": 10,
        "tape": [],
        "attempted": None,
        "final_state_hash": "deadbeef" if verified else "",
        "verified": verified,
        "end_reason": end_reason,
        "blinds": blinds,
        "ante": ante,
        "round": blinds,
        "steps": 12,
        "first_shop": True,
        "shop_decisions": 2,
        "pack_decisions": 1,
        "play_count": 4,
        "discard_count": 2,
        "free_actions": 0,
        "final_phase": "round_eval" if end_reason == "won" else "game_over",
        "g_won": end_reason == "won",
        "error": error,
        "elapsed_s": 0.01,
    }


def _write_atomic_file(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_bytes(payload)
    os.replace(tmp, path)


class TestMonitorUnit(unittest.TestCase):
    def test_expected_steps_and_metrics(self) -> None:
        self.assertEqual(monitor.expected_steps(1_000_000, 50_000), list(range(50_000, 1_000_001, 50_000)))
        self.assertEqual(monitor.expected_steps(120_000, 50_000), [50_000, 100_000, 120_000])

        for wins, n in [(0, 200), (3, 200), (42, 1000), (10, 10)]:
            self.assertEqual(monitor.wilson_interval(wins, n), stage2_wilson_interval(wins, n))

        r5, r8 = monitor.ante_reach_counts({"1": 10, "4": 20, "5": 5, "7": 2, "8": 1, "9": 3})
        self.assertEqual((r5, r8), (11, 4))

    def test_refuses_test_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = root / "test_seeds.json"
            good = root / "dev_seeds.json"
            bad.write_text('["AAAAAAAA"]\n', encoding="utf-8")
            good.write_text('["BBBBBBBB"]\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                monitor.run_monitor(
                    root=root / "out",
                    steps=50_000,
                    every=50_000,
                    workers=1,
                    poll=0.01,
                    dev_seeds_path=bad,
                    pilot_seeds_path=good,
                    once=True,
                )
            with self.assertRaises(ValueError):
                monitor.run_monitor(
                    root=root / "out",
                    steps=50_000,
                    every=50_000,
                    workers=1,
                    poll=0.01,
                    dev_seeds_path=good,
                    pilot_seeds_path=bad,
                    once=True,
                )

    def test_priority_polling_streaming_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "stage3"
            dev_path = base / "dev_seeds.json"
            pilot_path = base / "pilot_seeds.json"
            dev_seeds = ["DEV00001", "DEV00002"]
            pilot_seeds = ["PIL00001", "PIL00002", "PIL00003"]
            dev_path.write_text(json.dumps(dev_seeds), encoding="utf-8")
            pilot_path.write_text(json.dumps(pilot_seeds), encoding="utf-8")

            # Make plain 50k, plain 100k (final), explore 50k ready immediately; delay explore 100k.
            _write_atomic_file(root / "plain" / "policy_0050000.pt", b"p50")
            _write_atomic_file(root / "plain" / "policy_0100000.pt", b"p100")
            _write_atomic_file(root / "explore" / "policy_0050000.pt", b"e50")

            call_order: list[tuple[str, str]] = []
            tactics_inits = 0
            shop_loads: list[str] = []

            def tactics_factory():
                nonlocal tactics_inits
                tactics_inits += 1
                return _StubTactics()

            def shop_factory(ckpt: Path):
                shop_loads.append(ckpt.parent.name + "/" + ckpt.name)
                return _StubShop(ckpt)

            def fake_run_game(seed, tactics, shop, **kwargs):
                tag = shop.ckpt.parent.name + "/" + shop.ckpt.name
                split = "dev" if seed.startswith("DEV") else "panel"
                if not call_order or call_order[-1] != (tag, split):
                    call_order.append((tag, split))
                # Give one win on explore/policy_0100000.pt so wilson95 & ante8+ are non-trivial.
                if tag == "explore/policy_0100000.pt" and seed.endswith("1"):
                    return _fake_record(seed, end_reason="won", ante=9, blinds=24, verified=True)
                if seed.endswith("2"):
                    return _fake_record(seed, end_reason="lost", ante=5, blinds=12, verified=True)
                return _fake_record(seed, end_reason="lost", ante=3, blinds=6, verified=True)

            def delayed_writer():
                time.sleep(0.15)
                _write_atomic_file(root / "explore" / "policy_0100000.pt", b"e100")

            writer_thread = threading.Thread(target=delayed_writer, daemon=True)
            writer_thread.start()

            with mock.patch.object(monitor, "run_game", side_effect=fake_run_game):
                curve = monitor.run_monitor(
                    root=root,
                    steps=100_000,
                    every=50_000,
                    workers=1,
                    poll=0.05,
                    dev_seeds_path=dev_path,
                    pilot_seeds_path=pilot_path,
                    tactics_factory=tactics_factory,
                    shop_factory=shop_factory,
                )
            writer_thread.join(timeout=5.0)

            # Dev jobs MUST run ahead of panel jobs when ready.
            self.assertEqual(
                call_order[:4],
                [
                    ("plain/policy_0050000.pt", "dev"),
                    ("explore/policy_0050000.pt", "dev"),
                    ("plain/policy_0100000.pt", "dev"),
                    ("plain/policy_0100000.pt", "panel"),
                ],
            )
            self.assertEqual(
                call_order[4:],
                [
                    ("explore/policy_0100000.pt", "dev"),
                    ("explore/policy_0100000.pt", "panel"),
                ],
            )
            # Persistent tactics initialized once; shop reloaded only when checkpoint changes (not per seed).
            self.assertEqual(tactics_inits, 1)
            self.assertEqual(
                shop_loads,
                [
                    "plain/policy_0050000.pt",
                    "explore/policy_0050000.pt",
                    "plain/policy_0100000.pt",
                    "explore/policy_0100000.pt",
                ],
            )

            # Verify curve.json contents (4 dev + 2 panel = 6 rows).
            self.assertEqual(len(curve), 6)
            curve_disk = json.loads((root / "curve.json").read_text(encoding="utf-8"))
            self.assertEqual(curve_disk, curve)
            explore_panel = [r for r in curve_disk if r["arm"] == "explore" and r["split"] == "panel"][0]
            self.assertEqual(explore_panel["n"], 3)
            self.assertEqual(explore_panel["wins"], 1)
            self.assertEqual(explore_panel["reach_ante5_count"], 2)
            self.assertEqual(explore_panel["reach_ante8_count"], 1)
            self.assertEqual(explore_panel["wilson95"], stage2_wilson_interval(1, 3))

            # Resume test: delete curve.json and restart; must skip ALL 6 jobs and rebuild curve.json.
            (root / "curve.json").unlink()
            called_on_resume = 0

            def fail_if_called(*args, **kwargs):
                nonlocal called_on_resume
                called_on_resume += 1
                raise AssertionError("Should not re-run already verified jobs")

            with mock.patch.object(monitor, "run_game", side_effect=fail_if_called):
                resumed_curve = monitor.run_monitor(
                    root=root,
                    steps=100_000,
                    every=50_000,
                    workers=1,
                    poll=0.05,
                    dev_seeds_path=dev_path,
                    pilot_seeds_path=pilot_path,
                    tactics_factory=fail_if_called,
                    shop_factory=fail_if_called,
                )
            self.assertEqual(called_on_resume, 0)
            self.assertEqual(resumed_curve, curve_disk)
            self.assertTrue((root / "curve.json").is_file())

            # Partial crash recovery: remove only summary.json from explore/eval_0050000;
            # restart should re-run ONLY that single job.
            (root / "explore" / "eval_0050000" / "summary.json").unlink()
            rerun_calls: list[str] = []

            def rerun_one(seed, tactics, shop, **kwargs):
                rerun_calls.append(f"{shop.ckpt.parent.name}/{shop.ckpt.name}:{seed}")
                return _fake_record(seed, end_reason="lost", ante=4, blinds=9, verified=True)

            with mock.patch.object(monitor, "run_game", side_effect=rerun_one):
                monitor.run_monitor(
                    root=root,
                    steps=100_000,
                    every=50_000,
                    workers=1,
                    poll=0.05,
                    dev_seeds_path=dev_path,
                    pilot_seeds_path=pilot_path,
                    tactics_factory=lambda: _StubTactics(),
                    shop_factory=lambda p: _StubShop(p),
                )
            self.assertEqual(
                rerun_calls,
                ["explore/policy_0050000.pt:DEV00001", "explore/policy_0050000.pt:DEV00002"],
            )

    def test_verification_failures_raise(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "stage3"
            dev_path = base / "dev_seeds.json"
            pilot_path = base / "pilot_seeds.json"
            dev_seeds = ["DEV00001", "DEV00002"]
            dev_path.write_text(json.dumps(dev_seeds), encoding="utf-8")
            pilot_path.write_text(json.dumps(dev_seeds), encoding="utf-8")
            _write_atomic_file(root / "plain" / "policy_0050000.pt", b"p50")

            # 1) Unverified game during evaluation must raise VerificationError and not commit summary.json.
            with mock.patch.object(
                monitor,
                "run_game",
                side_effect=lambda seed, *a, **kw: _fake_record(seed, verified=(seed == "DEV00001")),
            ):
                with self.assertRaises(monitor.VerificationError):
                    monitor.run_monitor(
                        root=root,
                        steps=50_000,
                        every=50_000,
                        workers=1,
                        poll=0.01,
                        arms=["plain"],
                        dev_seeds_path=dev_path,
                        pilot_seeds_path=pilot_path,
                        once=True,
                        tactics_factory=lambda: _StubTactics(),
                        shop_factory=lambda p: _StubShop(p),
                    )
            self.assertFalse((root / "plain" / "eval_0050000" / "summary.json").exists())

            # 2) Corrupted/wrong-count summary on resume must raise VerificationError.
            bad_dir = root / "plain" / "eval_0050000"
            bad_dir.mkdir(parents=True, exist_ok=True)
            with gzip.open(bad_dir / "games.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(_fake_record("DEV00001", verified=True)) + "\n")
            (bad_dir / "summary.json").write_text(
                json.dumps({"n": 1, "wins": 0, "losses": 1, "truncations": 0, "errors": 0, "verified_count": 1, "unverified_count": 0}),
                encoding="utf-8",
            )
            with self.assertRaises(monitor.VerificationError):
                monitor.run_monitor(
                    root=root,
                    steps=50_000,
                    every=50_000,
                    workers=1,
                    poll=0.01,
                    arms=["plain"],
                    dev_seeds_path=dev_path,
                    pilot_seeds_path=pilot_path,
                    once=True,
                )


class TestMonitorRealSmokeCLI(unittest.TestCase):
    def test_cli_two_smoke_seeds_persistent_pool(self) -> None:
        self.assertTrue(DEFAULT_BC_CHECKPOINT.is_file(), f"Missing {DEFAULT_BC_CHECKPOINT}")
        self.assertTrue(SMOKE_SEEDS_PATH.is_file(), f"Missing {SMOKE_SEEDS_PATH}")
        smoke_all = load_seeds(SMOKE_SEEDS_PATH)
        dev2 = smoke_all[:2]
        pilot2 = smoke_all[2:4]

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "stage3"
            dev_path = base / "dev_smoke.json"
            pilot_path = base / "pilot_smoke.json"
            dev_path.write_text(json.dumps(dev2), encoding="utf-8")
            pilot_path.write_text(json.dumps(pilot2), encoding="utf-8")

            for arm in ("plain", "explore"):
                dst = root / arm / "policy_0050000.pt"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(DEFAULT_BC_CHECKPOINT, dst)

            cmd = [
                sys.executable,
                "-m",
                "stage3.monitor",
                "--root",
                str(root),
                "--steps",
                "50000",
                "--every",
                "50000",
                "--workers",
                "2",
                "--poll",
                "0.1",
                "--dev-seeds",
                str(dev_path),
                "--pilot-seeds",
                str(pilot_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")

            curve = json.loads((root / "curve.json").read_text(encoding="utf-8"))
            self.assertEqual(len(curve), 4)
            self.assertEqual(
                [(r["split"], r["step"], r["arm"]) for r in curve],
                [
                    ("dev", 50000, "plain"),
                    ("dev", 50000, "explore"),
                    ("panel", 50000, "plain"),
                    ("panel", 50000, "explore"),
                ],
            )
            for arm in ("plain", "explore"):
                for sub, expected_seeds in (("eval_0050000", dev2), ("panel", pilot2)):
                    d = root / arm / sub
                    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["n"], 2)
                    self.assertEqual(summary["verified_count"], 2)
                    self.assertEqual(summary["errors"], 0)
                    self.assertIn("wilson95", summary)
                    self.assertIn("reach_ante5_rate", summary)
                    self.assertIn("reach_ante8_rate", summary)
                    self.assertIn("ante_histogram", summary)
                    self.assertIn("first_shop_rate", summary)
                    self.assertIn("config", summary)
                    with gzip.open(d / "games.jsonl.gz", "rt", encoding="utf-8") as fh:
                        recs = [json.loads(line) for line in fh if line.strip()]
                    self.assertEqual([r["seed"] for r in recs], expected_seeds)
                    self.assertTrue(all(r["verified"] is True for r in recs))

            # Restart CLI on completed root: must skip all 4 jobs and exit 0 fast.
            t0 = time.perf_counter()
            proc2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            elapsed2 = time.perf_counter() - t0
            self.assertEqual(proc2.returncode, 0, f"stderr:\n{proc2.stderr}\nstdout:\n{proc2.stdout}")
            self.assertIn("resumed=4/4", proc2.stdout)
            self.assertLess(elapsed2, 5.0)


if __name__ == "__main__":
    unittest.main()
