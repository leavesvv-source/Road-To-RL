"""Tests for stage4.prepare isolated workspace builder and patched Stage 4 framework."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from stage4.prepare import prepare_workspace

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_py(workspace: Path, code: str, *, variant: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("BZ_VARIANT", None)
    env.pop("PYTHONPATH", None)
    if variant is not None:
        env["BZ_VARIANT"] = variant
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(workspace),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestPrepareWorkspace(unittest.TestCase):
    def test_copies_clean_no_symlinks_or_weights_and_rejects_existing_dest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ws"
            info = prepare_workspace(dest, src_root=REPO_ROOT)
            self.assertGreater(info["copied_count"], 15)
            # Required files present
            for rel in (
                "bc_pilot.py",
                "stage2/ppo.py",
                "stage2/control.py",
                "stage3/train.py",
                "stage3/rollout.py",
                "stage3/monitor.py",
                "stage3/fast_score.cpp",
                "stage4/__init__.py",
                "stage4/econ.py",
                "stage4/build.py",
                "stage4/launch.sh",
                "stage4/smoke.sh",
                "stage4/preflight.py",
            ):
                self.assertTrue((dest / rel).is_file(), f"Missing {rel}")
            # No symlinks, no data/results/weights/.so
            for p in dest.rglob("*"):
                self.assertFalse(p.is_symlink(), f"Unexpected symlink: {p}")
                self.assertNotIn(p.suffix, {".pt", ".so", ".gz", ".jsonl"})
            self.assertFalse((dest / "data").exists())
            self.assertFalse((dest / "results").exists())
            # Refuses existing destination
            with self.assertRaises(FileExistsError):
                prepare_workspace(dest, src_root=REPO_ROOT)

    def test_stub_source_workspace_build(self) -> None:
        """Verify prepare_workspace works with minimal stub econ/build modules."""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "stub_src"
            (src / "stage2").mkdir(parents=True)
            (src / "stage3").mkdir(parents=True)
            (src / "stage4").mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "bc_pilot.py", src / "bc_pilot.py")
            for p in (REPO_ROOT / "stage2").glob("*.py"):
                shutil.copy2(p, src / "stage2" / p.name)
            for pattern in ("*.py", "*.sh"):
                for p in (REPO_ROOT / "stage3").glob(pattern):
                    shutil.copy2(p, src / "stage3" / p.name)
            shutil.copy2(REPO_ROOT / "stage3" / "fast_score.cpp", src / "stage3" / "fast_score.cpp")
            (src / "stage4" / "__init__.py").write_text("", encoding="utf-8")
            (src / "stage4" / "econ.py").write_text(
                "import numpy as np\nSTATE_DIM=3\nCAND_DIM=2\n"
                "def features(obs, acts):\n"
                "    return np.full(3, 1.5, np.float32), np.full((len(acts), 2), 2.5, np.float32)\n",
                encoding="utf-8",
            )
            (src / "stage4" / "build.py").write_text(
                "import numpy as np\nSTATE_DIM=4\nCAND_DIM=5\n"
                "def features(obs, acts):\n"
                "    return np.full(4, 3.5, np.float32), np.full((len(acts), 5), 4.5, np.float32)\n",
                encoding="utf-8",
            )
            dest = Path(td) / "ws"
            prepare_workspace(dest, src_root=src)
            res = _run_py(
                dest,
                "import bc_pilot; assert bc_pilot.STATE_DIM == 27 and bc_pilot.CAND_DIM == 24; print('OK')",
                variant="both",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("OK", res.stdout)

    def test_four_way_masking_init_parity_old_and_expanded_loads_and_strict_variant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ws"
            prepare_workspace(dest, src_root=REPO_ROOT)
            tactics_src = REPO_ROOT / "results" / "stage2" / "tactics.pt"
            if tactics_src.is_file():
                (dest / "results" / "stage2").mkdir(parents=True, exist_ok=True)
                os.symlink(tactics_src, dest / "results" / "stage2" / "tactics.pt")

            # Capture exact original unexpanded init weights, logits, value, and RNG state from REPO_ROOT.
            orig_ckpt_path = Path(td) / "old_bc.pt"
            orig_ac_path = Path(td) / "old_ac.pt"
            orig_ref_path = Path(td) / "orig_ref.json"
            orig_code = f"""
import json, torch
from pathlib import Path
from jackdaw.core import GameBuilder
import bc_pilot
from stage2.control import filter_shop_legal, raw_legal_actions, feature_row
from stage2.ppo import ActorCritic
from stage3.train import set_deterministic

set_deterministic(17, torch.device("cpu"))
ac = ActorCritic()
# Save old 125-dim BC checkpoint and full ActorCritic state
torch.save({{"epoch": 1, "model_state": ac.scorer.state_dict()}}, {str(orig_ckpt_path)!r})
torch.save(ac.state_dict(), {str(orig_ac_path)!r})
rng_after = torch.get_rng_state().tolist()

g = GameBuilder("b_blue", 8, "COUPLE001").select_blind().chips(299).money(25).joker("j_duo", rental=True).build()
g.step(["PlayHand", [5, 6]]); g.step(["CashOut"])
obs = g.player_view(17)
actions = filter_shop_legal(obs, raw_legal_actions(g), set(), set(), 0)
feat, _ = feature_row(obs, actions)
*inp, _ = bc_pilot.collate([feat], torch.device("cpu"))
ac.eval()
with torch.inference_mode():
    logits, val = ac(*inp)
Path({str(orig_ref_path)!r}).write_text(json.dumps({{
    "logits": logits[0].tolist(),
    "value": float(val.item()),
    "rng_after": rng_after,
}}))
"""
            r0 = _run_py(REPO_ROOT, orig_code)
            self.assertEqual(r0.returncode, 0, r0.stderr)

            # Missing or invalid BZ_VARIANT must fail strictly.
            r_missing = _run_py(dest, "import bc_pilot; bc_pilot.active_variant()", variant=None)
            self.assertNotEqual(r_missing.returncode, 0)
            r_bad = _run_py(dest, "import bc_pilot; bc_pilot.active_variant()", variant="bogus")
            self.assertNotEqual(r_bad.returncode, 0)

            # Test all 4 variants in isolated workspace: exact dims, masking, init/RNG parity, old/expanded load, strict variant checks.
            check_code = f"""
import json, os, torch, numpy as np
from pathlib import Path
from jackdaw.core import GameBuilder
import bc_pilot
from stage2.control import BCShop, feature_row, filter_shop_legal, raw_legal_actions
from stage2.ppo import ActorCritic
from stage3.train import set_deterministic
from stage4 import build as s4_build, econ as s4_econ

v = os.environ["BZ_VARIANT"]
ref = json.loads(Path({str(orig_ref_path)!r}).read_text())
old_ac = torch.load({str(orig_ac_path)!r}, map_location="cpu", weights_only=True)

# 1. Exact RNG & starting parameter parity (including critic value_head!)
set_deterministic(17, torch.device("cpu"))
ac = ActorCritic()
assert torch.get_rng_state().tolist() == ref["rng_after"], "RNG stream diverged!"
assert torch.equal(ac.value_head[0].weight[:, :20], old_ac["value_head.0.weight"][:, :20])
assert torch.equal(ac.value_head[0].weight[:, 20:bc_pilot.STATE_DIM], torch.zeros(64, bc_pilot.STATE_DIM - 20))
assert torch.equal(ac.value_head[0].weight[:, bc_pilot.STATE_DIM:bc_pilot.STATE_DIM+40], old_ac["value_head.0.weight"][:, 20:60])
c0 = bc_pilot.STATE_DIM + 40
assert torch.equal(ac.value_head[0].weight[:, c0:c0+17], old_ac["value_head.0.weight"][:, 60:77])
assert torch.equal(ac.value_head[0].weight[:, c0+17:c0+bc_pilot.CAND_DIM], torch.zeros(64, bc_pilot.CAND_DIM - 17))
assert torch.equal(ac.value_head[0].weight[:, c0+bc_pilot.CAND_DIM:], old_ac["value_head.0.weight"][:, 77:125])
assert torch.equal(ac.value_head[2].weight, old_ac["value_head.2.weight"])
assert torch.equal(ac.value_head[2].bias, old_ac["value_head.2.bias"])

# 2. Load old 125-dim BC checkpoint (preserving dtype float64 check too)
ac.load_bc_checkpoint(Path({str(orig_ckpt_path)!r}), torch.device("cpu"))
old_w64 = old_ac["scorer.mlp.0.weight"].to(torch.float64)
exp_w64 = bc_pilot.expand_first_layer_weight(old_w64)
assert exp_w64.dtype == torch.float64 and exp_w64.device == old_w64.device

# 3. Also load old 125-dim full ActorCritic state_dict cleanly
ac2 = ActorCritic()
ac2.load_state_dict(old_ac, strict=True)
for k in ac.state_dict():
    assert torch.equal(ac.state_dict()[k], ac2.state_dict()[k]), f"old AC load mismatch on {{k}}"

# 4. Feature dims & masking on real obs
g = GameBuilder("b_blue", 8, "COUPLE001").select_blind().chips(299).money(25).joker("j_duo", rental=True).build()
g.step(["PlayHand", [5, 6]]); g.step(["CashOut"])
obs = g.player_view(17)
actions = filter_shop_legal(obs, raw_legal_actions(g), set(), set(), 0)
feat, _ = feature_row(obs, actions)
acts = bc_pilot.dedup_legal(actions, 0)[0]
assert feat[0].shape == (20 + s4_econ.STATE_DIM + s4_build.STATE_DIM,)
assert feat[3].shape == (len(acts), 17 + s4_econ.CAND_DIM + s4_build.CAND_DIM)
es, ec = s4_econ.features(obs, acts)
bs, bc = s4_build.features(obs, acts)
if v in ("econ", "both"):
    assert np.any(es) and np.any(ec)
    assert np.array_equal(feat[0][20:20+s4_econ.STATE_DIM], es)
    assert np.array_equal(feat[3][:, 17:17+s4_econ.CAND_DIM], ec)
else:
    assert not np.any(feat[0][20:20+s4_econ.STATE_DIM])
    assert not np.any(feat[3][:, 17:17+s4_econ.CAND_DIM])
if v in ("build", "both"):
    assert np.any(bs) and np.any(bc)
    assert np.array_equal(feat[0][20+s4_econ.STATE_DIM:], bs)
    assert np.array_equal(feat[3][:, 17+s4_econ.CAND_DIM:], bc)
else:
    assert not np.any(feat[0][20+s4_econ.STATE_DIM:])
    assert not np.any(feat[3][:, 17+s4_econ.CAND_DIM:])

# 5. Functional equivalence of expanded actor & critic outputs with original unexpanded model!
*inp, _ = bc_pilot.collate([feat], torch.device("cpu"))
ac.eval()
with torch.inference_mode():
    logits, val = ac(*inp)
assert np.allclose(logits[0].tolist(), ref["logits"], atol=1e-5, rtol=1e-6), "logits diverged!"
assert abs(float(val.item()) - ref["value"]) < 1e-5, "value diverged!"

# 6. BCShop loads old 125-dim checkpoint identically
shop_old = BCShop(checkpoint={str(orig_ckpt_path)!r})
sl, _ = shop_old.score(obs, actions)
assert np.allclose(sl.tolist(), ref["logits"], atol=1e-5, rtol=1e-6)

# 7. Expanded checkpoint saves variant metadata & strictly rejects wrong variant
exp_path = Path({td!r}) / f"exp_{{v}}.pt"
torch.save({{"model_state": ac.scorer.state_dict(), **bc_pilot.stage4_metadata()}}, exp_path)
shop_exp = BCShop(checkpoint=exp_path)
sl2, _ = shop_exp.score(obs, actions)
assert np.allclose(sl2.tolist(), ref["logits"], atol=1e-5, rtol=1e-6)

other = "econ" if v == "base" else "base"
os.environ["BZ_VARIANT"] = other
for fn in (lambda: BCShop(checkpoint=exp_path), lambda: ac.load_bc_checkpoint(exp_path, torch.device("cpu"))):
    try:
        fn()
    except ValueError as exc:
        assert "does not match active BZ_VARIANT" in str(exc)
    else:
        raise AssertionError("Expected ValueError on mismatched variant!")
print("PASS", v)
"""
            for v in ("base", "econ", "build", "both"):
                res = _run_py(dest, check_code, variant=v)
                self.assertEqual(res.returncode, 0, f"variant={v}\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
                self.assertIn(f"PASS {v}", res.stdout)

    def test_train_resume_validation_spawn_and_monitor_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ws"
            prepare_workspace(dest, src_root=REPO_ROOT)
            tactics_src = REPO_ROOT / "results" / "stage2" / "tactics.pt"
            if tactics_src.is_file():
                (dest / "results" / "stage2").mkdir(parents=True, exist_ok=True)
                os.symlink(tactics_src, dest / "results" / "stage2" / "tactics.pt")

            bc_ckpt = Path(td) / "bc_init.pt"
            seeds_file = Path(td) / "seeds.json"
            dev_seeds = Path(td) / "dev.json"
            pilot_seeds = Path(td) / "pilot.json"
            seeds_file.write_text(json.dumps([f"S4SMOKE{i:03d}" for i in range(40)]), encoding="utf-8")
            dev_seeds.write_text(json.dumps(["S4DEV001"]), encoding="utf-8")
            pilot_seeds.write_text(json.dumps(["S4PILOT001"]), encoding="utf-8")

            # Create an old-format 125-dim BC checkpoint using original REPO_ROOT
            r_bc = _run_py(
                REPO_ROOT,
                f"import torch; from bc_pilot import CandidateScorer; torch.manual_seed(17); "
                f"torch.save({{'model_state': CandidateScorer().state_dict()}}, {str(bc_ckpt)!r})",
            )
            self.assertEqual(r_bc.returncode, 0, r_bc.stderr)

            out_root = Path(td) / "results" / "stage4"
            # Run tiny train with spawn pool (workers=2, steps=16, batch=8, checkpoint_every=8) under BZ_VARIANT=base
            train_code = f"""
import json, os, torch
from pathlib import Path
from stage3.train import TrainConfig, train
from stage3.monitor import run_monitor

out_dir = Path({str(out_root / 'base')!r})
cfg = TrainConfig(
    arm="plain",
    out=out_dir,
    device="cpu",
    workers=2,
    steps=16,
    batch=8,
    checkpoint_every=8,
    seed=17,
    seeds=Path({str(seeds_file)!r}),
    bc_ckpt=Path({str(bc_ckpt)!r}),
    minibatch=8,
    epochs=1,
)
summary = train(cfg)
assert summary["variant"] == "base"
pol = torch.load(out_dir / "policy_0000016.pt", map_location="cpu", weights_only=True)
assert pol["variant"] == "base" and "stage4_dims" in pol
res = torch.load(out_dir / "resume_0000008.pt", map_location="cpu", weights_only=False)
assert res["variant"] == "base" and res["config"]["variant"] == "base"
rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines()]
assert all(r["variant"] == "base" for r in rows)

# Resume under matching variant must produce bit-identical final weights
res_dir = Path({str(out_root / 'base_resumed')!r})
cfg_r = TrainConfig(
    arm="plain",
    out=res_dir,
    device="cpu",
    workers=2,
    steps=16,
    batch=8,
    checkpoint_every=8,
    resume=out_dir / "resume_0000008.pt",
    seed=17,
    seeds=Path({str(seeds_file)!r}),
    bc_ckpt=Path({str(bc_ckpt)!r}),
    minibatch=8,
    epochs=1,
)
train(cfg_r)
r_full = torch.load(out_dir / "resume_0000016.pt", map_location="cpu", weights_only=False)
r_res = torch.load(res_dir / "resume_0000016.pt", map_location="cpu", weights_only=False)
assert r_full["seed_cursor"] == r_res["seed_cursor"]
for k in r_full["model_state"]:
    assert torch.equal(r_full["model_state"][k], r_res["model_state"][k]), f"resume mismatch {{k}}"

# Resume under WRONG variant must fail strictly!
os.environ["BZ_VARIANT"] = "econ"
try:
    train(TrainConfig(
        arm="plain",
        out=Path({str(out_root / 'bad_resume')!r}),
        device="cpu",
        workers=1,
        steps=16,
        batch=8,
        checkpoint_every=8,
        resume=out_dir / "resume_0000008.pt",
        seed=17,
        seeds=Path({str(seeds_file)!r}),
        bc_ckpt=Path({str(bc_ckpt)!r}),
        minibatch=8,
        epochs=1,
    ))
except ValueError as exc:
    assert "does not match active BZ_VARIANT" in str(exc)
else:
    raise AssertionError("Expected ValueError on wrong-variant resume!")

# Monitor with --arms base --once writes per-arm curve_base.json and evaluates cleanly
os.environ["BZ_VARIANT"] = "base"
curve = run_monitor(
    root=Path({str(out_root)!r}),
    steps=16,
    every=8,
    workers=1,
    poll=0,
    arms=["base"],
    dev_seeds_path=Path({str(dev_seeds)!r}),
    pilot_seeds_path=Path({str(pilot_seeds)!r}),
    max_steps=500,
    once=True,
)
assert len(curve) == 3  # dev@8, dev@16, panel@16
assert (Path({str(out_root)!r}) / "curve_base.json").is_file()
assert (out_dir / "panel" / "summary.json").is_file()
ps = json.loads((out_dir / "panel" / "summary.json").read_text())
assert ps["config"]["variant"] == "base"
print("SMOKE_OK")
"""
            res = _run_py(dest, train_code, variant="base")
            self.assertEqual(res.returncode, 0, f"STDOUT:{res.stdout}\nSTDERR:{res.stderr}")
            self.assertIn("SMOKE_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
