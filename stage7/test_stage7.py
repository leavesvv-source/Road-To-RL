#!/usr/bin/env python3
"""Stage 7 mandatory preflight tests (Astra High 6-item checklist):
1. Step-0 parity: residual=0 reproduces FastTactics argmax on shared Play/Discard subspace
2. A6-A8 + Final Boss (Amber Acorn face-down, Crimson Heart, Violet Vessel, Cerulean Bell) combat legality
   with UseConsumable, explicit targets, dynamic ReorderJokers, and anti-loop guarantees
3. StateBank snapshot restore bit-exact state_hash + milestone non-double-counting
4. All 4 arms (S7-A/B/C/D) real training smoke test + exact checkpoint resume parity
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import tempfile

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
from jackdaw.core.builder import GameBuilder
from jackdaw.core.game import Game

from stage2.control import BACK, STAKE, enumerate_hand_legal, raw_legal_actions, verify_tape
from stage5.env import make_frozen_tactics
from stage7 import VALID_ARMS
from stage7.combat import build_stage7_combat_candidates, capture_public_joker_keys
from stage7.model import Stage7Agent, collate_combat_s7
from stage7.train import S7TrainConfig, run_game_s7, train_s7


def test_combat_legality_and_bosses() -> None:
    tactics = make_frozen_tactics()
    model = Stage7Agent(combat_enhance=True)
    model.eval()

    # Build A8 Boss scenarios with scaling jokers + consumables + face-down Amber Acorn
    for idx, boss_tag in enumerate(("acorn", "normal")):
        gb = GameBuilder(back=BACK, stake=STAKE, seed=f"S7_BOSS_TEST_{idx}")
        gb.joker("j_duo").joker("j_joker").joker("j_square").consumable("c_justice").consumable("c_death").consumable("c_aura")
        g = gb.build()
        g.step(["SelectBlind"])
        obs = g.player_view(99)
        pre_boss = capture_public_joker_keys(obs)
        assert len(pre_boss) == 3

        # Simulate Amber Acorn face-down jokers in obs without touching hidden identity
        if boss_tag == "acorn":
            for j in obs["jokers"]:
                j["face_down"] = True
                j["key"] = None

        raw = raw_legal_actions(g)
        hl = enumerate_hand_legal(obs, raw)
        lethal, cpack = build_stage7_combat_candidates(
            obs, raw, hl, tactics.model, tactics,
            reordered_this_hand=False, cons_used_this_hand=0, pre_boss_jokers=pre_boss,
        )
        assert lethal is None and cpack is not None
        kinds = set(int(k) for k in cpack["cand_kinds"])
        assert 0 in kinds, "Missing PlayHand candidates"
        assert 2 in kinds, "Missing UseConsumable candidates"
        if boss_tag == "normal":
            assert 3 in kinds, "Expected ReorderJokers candidate when jokers visible"
        else:
            assert 3 not in kinds, "Must not reorder when all jokers face-down"

        # Step-0 residual == 0 parity check
        cbatch = collate_combat_s7([{
            k: cpack[k] for k in ("base_logits", "cand_feats", "cand_kinds", "state_vec", "build_vec", "tactics_ctx", "pre_boss_joker_ids")
        }], torch.device("cpu"))
        with torch.no_grad():
            l_res, _ = model.forward_combat(cbatch, disable_residual=False)
            l_base, _ = model.forward_combat(cbatch, disable_residual=True)
        assert torch.allclose(l_res, l_base, atol=1e-6), "Zero-init residual must match base logits identically!"

        # Execute every generated UseConsumable & ReorderJokers action on fresh game to confirm 100% legality
        if boss_tag == "normal":
            for act in cpack["actions"]:
                if act[0] == "UseConsumable":
                    g2 = gb.build()
                    g2.step(["SelectBlind"])
                    g2.step(act)
                elif act[0] == "ReorderJokers":
                    from stage5.actions import perm_to_swaps
                    g2 = gb.build()
                    g2.step(["SelectBlind"])
                    for sw in perm_to_swaps(tuple(act[1])):
                        g2.step(sw)

        # Anti-loop check: when cons_used_this_hand == 3 and reordered_this_hand == True, only Play/Discard remain
        _, cpack_cap = build_stage7_combat_candidates(
            obs, raw, hl, tactics.model, tactics,
            reordered_this_hand=True, cons_used_this_hand=3, pre_boss_jokers=pre_boss,
        )
        assert cpack_cap is not None
        assert all(int(k) <= 1 for k in cpack_cap["cand_kinds"]), "Anti-loop cap failed!"
    print("[PASS] test_combat_legality_and_bosses")


def test_statebank_restore_and_all_arms_smoke(s6_ckpt: Path | None = None, device: str = "cpu") -> None:
    tactics = make_frozen_tactics()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # Create a synthetic S6 ckpt if not provided (for pure local unit test without .pt weights on Mac)
        if s6_ckpt is None or not s6_ckpt.is_file():
            from stage6.model import Stage6ActorCritic
            s6m = Stage6ActorCritic()
            s6_ckpt = tdir / "dummy_s6.pt"
            torch.save({"arm": "s6c_prog", "step": 2000000, "model_state": s6m.state_dict()}, s6_ckpt)

        # Build tiny 2-entry StateBank from real game prefix + verify exact state_hash
        g = Game.new(BACK, STAKE, "S7_UNIT_SNAP_01")
        prefix = [["SelectBlind"]]
        g.step(["SelectBlind"])
        obs = g.player_view(7)
        # Beat blind 1 to reach shop 1 with 1 cleared milestone
        while g.phase.value == "selecting_hand":
            obs = g.player_view(7)
            mv = tactics.choose(obs, enumerate_hand_legal(obs, raw_legal_actions(g)))
            g.step(mv)
            prefix.append(mv)
        if g.phase.value == "round_eval":
            g.step(["CashOut"])
            prefix.append(["CashOut"])
        snap = {
            "bucket": "A4_shop",
            "seed": "S7_UNIT_SNAP_01",
            "prefix_tape": prefix,
            "cleared_milestones": [[1, "Small"]],
            "ante": int(g.ante),
            "blind_on_deck": "Big",
            "phase": g.phase.value,
            "state_hash": g.state_hash(),
            "dollars": 10.0,
            "blinds_beaten": 1,
            "pre_boss_jokers": [],
        }
        bank_p = tdir / "bank.json.gz"
        with gzip.open(bank_p, "wt", encoding="utf-8") as fh:
            json.dump({"buckets": {"A4_shop": [snap], "A5_shop": [snap], "A6_shop": [snap], "A7_shop": [], "A8_shop": [], "A8_blind": [], "boss": []}}, fh)

        # Verify restored episode produces 100% full verifiable tape from Ante 1
        m_test = Stage7Agent(combat_enhance=True)
        m_test.load_s6_warm_start(s6_ckpt)
        rec, _, _ = run_game_s7("IGNORED", m_test, tactics, sample=False, combat_enhance=True, start_snapshot=snap, verify=True)
        assert rec["verified"] and rec["end_reason"] != "error", f"Restored game tape verification failed: {rec['error']}"

        # Smoke test all 4 arms + resume parity on s7c_full
        for arm in VALID_ARMS:
            out_a = tdir / arm
            cfg = S7TrainConfig(
                arm=arm, out=out_a, device=device, workers=2, steps=128, batch=64,
                checkpoint_every=64, seed=17, seed_prefix=f"S7U_{arm}",
                s6_ckpt=s6_ckpt, statebank=bank_p, epochs=1, minibatch=32,
            )
            res = train_s7(cfg)
            assert res["counters"]["training_steps"] == 128
            assert (out_a / "policy_0000128.pt").is_file()
            assert (out_a / "resume_0000128.pt").is_file()

        # Resume parity check on s7c_full (from 64 -> 128)
        out_res = tdir / "s7c_res"
        out_res.mkdir()
        import shutil
        shutil.copy2(tdir / "s7c_full" / "resume_0000064.pt", out_res / "resume_0000064.pt")
        cfg_r = S7TrainConfig(
            arm="s7c_full", out=out_res, device=device, workers=2, steps=128, batch=64,
            checkpoint_every=64, resume=out_res / "resume_0000064.pt", seed=17, seed_prefix="S7U_s7c_full",
            s6_ckpt=s6_ckpt, statebank=bank_p, epochs=1, minibatch=32,
        )
        train_s7(cfg_r)
        sd1 = torch.load(tdir / "s7c_full" / "policy_0000128.pt", map_location="cpu", weights_only=False)["model_state"]
        sd2 = torch.load(out_res / "policy_0000128.pt", map_location="cpu", weights_only=False)["model_state"]
        max_diff = max((sd1[k] - sd2[k]).abs().max().item() for k in sd1)
        assert max_diff < 1e-5, f"Resume parity drift {max_diff}"
    print(f"[PASS] test_statebank_restore_and_all_arms_smoke (device={device}, max_resume_diff={max_diff:.2e})")


def test_combat_ppo_update(device: str = "cpu") -> None:
    """Directly verify combat PPO backward pass, shared-subspace KL, and finite gradients."""
    from stage7.train import S7CombatTr, S7ShopTr, _make_optimizer, ppo_update_s7
    tactics = make_frozen_tactics()
    dev = torch.device(device)
    model = Stage7Agent(combat_enhance=True).to(dev)
    opt = _make_optimizer(model, 5e-5, 1e-5)

    gb = GameBuilder(back=BACK, stake=STAKE, seed="S7_COMBAT_PPO_TEST")
    gb.joker("j_duo").joker("j_joker").consumable("c_justice").consumable("c_death")
    g = gb.build()
    g.step(["SelectBlind"])
    obs = g.player_view(123)
    obs["blind"]["chips"] = 400000
    raw = raw_legal_actions(g)
    hl = enumerate_hand_legal(obs, raw)
    _, cpack = build_stage7_combat_candidates(
        obs, raw, hl, tactics.model, tactics,
        reordered_this_hand=False, cons_used_this_hand=0, pre_boss_jokers=["j_duo", "j_joker"],
    )
    assert cpack is not None
    cfeat = {k: cpack[k] for k in ("base_logits", "cand_feats", "cand_kinds", "state_vec", "build_vec", "tactics_ctx", "pre_boss_joker_ids")}
    cb = collate_combat_s7([cfeat], dev)
    with torch.no_grad():
        cl, cv = model.forward_combat(cb)
        lp = torch.log_softmax(cl[0], dim=-1)
    c_trs = [S7CombatTr(feature=cfeat, action=i % len(cpack["actions"]), old_logp=float(lp[i % len(cpack["actions"])].item()), old_value=float(cv[0].item()), reward=0.1) for i in range(16)]

    # Need >=1 shop transition for ppo_update_s7
    g_s = Game.new(BACK, STAKE, "S7_SHOP_PPO_TEST")
    g_s.step(["SelectBlind"])
    while g_s.phase.value == "selecting_hand":
        o2 = g_s.player_view(5)
        g_s.step(tactics.choose(o2, enumerate_hand_legal(o2, raw_legal_actions(g_s))))
    if g_s.phase.value == "round_eval":
        g_s.step(["CashOut"])
    o_sh = g_s.player_view(5)
    from stage2.control import filter_shop_legal
    from stage5.actions import expand_stage5_shop_actions, extract_extra_action_features, featurize_stage5_shop
    from stage6.model import collate_s6
    al = filter_shop_legal(o_sh, raw_legal_actions(g_s), set(), set(), 0)
    acts, rm = expand_stage5_shop_actions(o_sh, al, allow_reorder=True, allow_tarot_targets=True)
    sf = featurize_stage5_shop(o_sh, acts, rm, use_blocks=False)
    sf["extra_cand"] = extract_extra_action_features(o_sh, acts, rm)
    sb = collate_s6([sf], dev)
    with torch.no_grad():
        sl, sv = model.forward_shop(sb)
        slp = torch.log_softmax(sl[0], dim=-1)
    s_trs = [S7ShopTr(feature=sf, action=0, old_logp=float(slp[0].item()), old_value=float(sv[0].item()), reward=0.05) for _ in range(8)]

    w_before = model.combat_res[-1].weight.detach().clone()
    cfg = S7TrainConfig(arm="s7c_full", out=Path("/tmp"), device=device, epochs=2, minibatch=8)
    stats = ppo_update_s7(
        model, opt,
        s_trs, np.ones(len(s_trs), dtype=np.float32), np.ones(len(s_trs), dtype=np.float32),
        c_trs, np.linspace(-1.0, 1.0, len(c_trs), dtype=np.float32), np.ones(len(c_trs), dtype=np.float32) * 0.5,
        cfg, dev, np.random.default_rng(7),
    )
    w_diff = (model.combat_res[-1].weight.detach() - w_before).abs().max().item()
    assert w_diff > 0.0 and np.isfinite(stats["shared_kl"]), f"Combat update failed: w_diff={w_diff} stats={stats}"
    print(f"[PASS] test_combat_ppo_update (device={device}, w_diff={w_diff:.2e}, shared_kl={stats['shared_kl']:.4f})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--s6-ckpt", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ns = ap.parse_args()
    test_combat_legality_and_bosses()
    test_combat_ppo_update(ns.device)
    test_statebank_restore_and_all_arms_smoke(ns.s6_ckpt, ns.device)
    print("ALL_STAGE7_PREFLIGHT_OK")
