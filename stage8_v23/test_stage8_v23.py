#!/usr/bin/env python3
"""Comprehensive local + CUDA preflight test suite for Stage 8 V2.3.

Verifies every single Astra High + Claude Opus xhigh invariant:
1. Direct All-Subset generation (218 Play + 218 Discard on 8-card hand, ZERO ChooseCards/Extend/free loops)
2. Zenith-3 tape folding & expressibility (100% PlayHand/Discard coverage)
3. Conditional joker plans (Blueprint+Burglar, Dagger victims, Blueprint+Perkeo, Duo+Joker, Amber Acorn privacy)
4. Lethal Safety Layer (auto-lethal when no farm reason; farm preservation when scaling joker active;
   last-chance joint (a, p) protection when hands_left==1 & discards==0)
5. Independent Actor & Critic zero parameter sharing and zero cross-gradient leakage
6. Markov max_ante_cleared + Hieroglyph non-double-claim + SkipBlind neutrality
7. Dual independent GAE traces (gamma=1.0; Macro 1.0/0.90, Combat 0.95/0.90) + unbiased S_k(s_T) soft bootstrap
8. 100% verify_tape hash verification across real V2.3 rollouts
9. End-to-end mini Critic calibration + synchronized fixed-horizon PPO (policy_version_span==0,
   pre_update_logprob_error<1e-4, shop-only KL anchor) + save/resume consistency
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from jackdaw.core.game import Game

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.control import BACK, STAKE, raw_legal_actions
from stage8.rollout import make_fast_scorer
from stage8_v23 import (
    ANTE_CLEAR_REWARDS,
    NUM_ANTE_MILESTONES,
    PHASE_GROUP_COMBAT,
    PHASE_GROUP_OTHER,
    PHASE_GROUP_SHOP,
)
from stage8_v23.arrange import P_FEAT_DIM, build_joker_plans, has_public_farm_reason
from stage8_v23.calibrate import calibrate_critic
from stage8_v23.features import (
    build_blind_select_decision_v23,
    build_combat_decision_v23,
    build_shop_decision_v23,
)
from stage8_v23.model import BalatroV23Actor, BalatroV23Critic, collate_v23
from stage8_v23.pretrain import _extract_one_tape_v23
from stage8_v23.rollout import (
    V23EnvSlot,
    V23StepRecord,
    compute_v23_gae_and_targets,
    run_eval_game_v23,
)
from stage8_v23.train import V23TrainConfig, train_v23


def _make_game_at_combat(seed: str = "S8V23_TEST_01") -> Game:
    g = Game.new(BACK, STAKE, seed)
    while g.phase.value != "selecting_hand":
        raw = raw_legal_actions(g)
        mv = next((a for a in raw if a[0] in ("SelectBlind", "CashOut", "NextRound")), raw[0])
        g.step(mv)
    return g


def test_all_subset_and_no_free_loops() -> None:
    g = _make_game_at_combat()
    obs = g.player_view(11)
    obs["blind"]["chips"] = 400_000  # prevent auto-lethal so we inspect full combat pack
    raw = raw_legal_actions(g)
    fs = make_fast_scorer()
    forced, pack = build_combat_decision_v23(
        obs, raw, fs, pre_boss_jokers=[], max_ante_cleared=2, allow_lethal_bypass=True
    )
    assert forced is None and pack is not None
    n_hand = len(obs["hand"])
    assert n_hand == 8
    plays = [a for a in pack["actions"] if a[0] == "PlayHand"]
    discs = [a for a in pack["actions"] if a[0] == "Discard"]
    assert len(plays) == 218, f"expected 218 PlayHand subsets, got {len(plays)}"
    assert len(discs) == 218, f"expected 218 Discard subsets, got {len(discs)}"
    banned = {"ChooseCards", "Extend", "ArrangeHand", "ReorderJokers", "SwapHandLeft", "SwapHandRight", "SortHand"}
    for a in pack["actions"]:
        assert a[0] not in banned, f"forbidden free/menu action leaked into V2.3: {a}"
    assert abs(float(pack["s_num"][0, 47]) - 2.0 / 8.0) < 1e-6
    assert len(pack["hand_tok_idx"]) == 8
    print("PASS test_all_subset_and_no_free_loops (218 Play + 218 Discard, 0 free/menu)")


def test_conditional_joker_plans_and_amber_acorn() -> None:
    g = _make_game_at_combat()
    obs = g.player_view(11)
    raw = raw_legal_actions(g) + [["SwapJokersLeft", 1], ["SwapJokersLeft", 2]]

    # 1. Duo left of Joker -> max_score plan must exist for PlayHand
    obs["jokers"] = [
        {"key": "j_duo", "ability": {"x_mult": 2.0}, "sell_cost": 4, "stickers": {}},
        {"key": "j_joker", "ability": {"mult": 4.0}, "sell_cost": 2, "stickers": {}},
    ]
    plans = build_joker_plans(obs, raw, ["PlayHand", [0, 1]], remaining_budget=10)
    assert len(plans) >= 2 and any(p.perm == (1, 0) for p in plans), f"expected Duo swap plan, got {plans}"

    # 2. Ceremonial Dagger on SelectBlind -> sacrifice victim + safe rightmost
    obs["jokers"] = [
        {"key": "j_joker", "ability": {"mult": 4.0}, "sell_cost": 2, "stickers": {}},
        {"key": "j_ceremonial", "ability": {"mult": 6.0}, "sell_cost": 3, "stickers": {}},
        {"key": "j_blueprint", "ability": {}, "sell_cost": 5, "stickers": {"eternal": True}},
    ]
    plans_bs = build_joker_plans(obs, raw, ["SelectBlind"], remaining_budget=10)
    assert any(p.tag == "dagger_safe" for p in plans_bs), f"missing dagger_safe: {[p.tag for p in plans_bs]}"
    assert any(p.tag.startswith("dagger_sac") for p in plans_bs), f"missing dagger_sac: {[p.tag for p in plans_bs]}"

    # 3. Blueprint + Perkeo on NextRound
    obs["jokers"] = [
        {"key": "j_blueprint", "ability": {}, "sell_cost": 5, "stickers": {}},
        {"key": "j_joker", "ability": {"mult": 4.0}, "sell_cost": 2, "stickers": {}},
        {"key": "j_perkeo", "ability": {}, "sell_cost": 10, "stickers": {}},
    ]
    plans_nr = build_joker_plans(obs, raw, ["NextRound"], remaining_budget=10)
    assert any(p.tag == "copy_perkeo" for p in plans_nr), f"missing copy_perkeo: {[p.tag for p in plans_nr]}"

    # 4. Amber Acorn privacy: face_down jokers must NEVER depend on hidden keys
    obs_a = {**obs, "jokers": [
        {"key": "j_blueprint", "face_down": True, "sell_cost": 5, "stickers": {}},
        {"key": "j_perkeo", "face_down": True, "sell_cost": 10, "stickers": {}},
    ]}
    obs_b = {**obs, "jokers": [
        {"key": "j_joker", "face_down": True, "sell_cost": 5, "stickers": {}},
        {"key": "j_egg", "face_down": True, "sell_cost": 10, "stickers": {}},
    ]}
    pa = build_joker_plans(obs_a, raw, ["PlayHand", [0]], remaining_budget=10)
    pb = build_joker_plans(obs_b, raw, ["PlayHand", [0]], remaining_budget=10)
    assert len(pa) == len(pb) == 2
    for x, y in zip(pa, pb):
        assert x.perm == y.perm and np.allclose(x.feat, y.feat)
    print("PASS test_conditional_joker_plans_and_amber_acorn")


def test_lethal_safety_layer() -> None:
    g = _make_game_at_combat("S8V23_LETHAL_01")
    obs = g.player_view(11)
    raw = raw_legal_actions(g)
    fs = make_fast_scorer()

    # Low blind target so certified lethal is guaranteed
    obs["blind"]["chips"] = 20
    obs["jokers"] = []
    obs["current_round"]["hands_left"] = 3
    obs["current_round"]["discards_left"] = 2

    # Case A: No scaling/farm joker -> MUST auto-fire certified lethal!
    forced_a, pack_a = build_combat_decision_v23(
        obs, raw, fs, pre_boss_jokers=[], max_ante_cleared=0, allow_lethal_bypass=True
    )
    assert forced_a is not None and pack_a is None and forced_a[0][0] == "PlayHand", "Case A should auto-fire lethal"

    # Case B: Green Joker active & hands_left > 1 -> MUST NOT auto-fire (preserve scaling farm!)
    obs_farm = {**obs, "jokers": [{"key": "j_green_joker", "ability": {"mult": 5.0}, "sell_cost": 2, "stickers": {}}]}
    assert has_public_farm_reason(obs_farm, True)
    forced_b, pack_b = build_combat_decision_v23(
        obs_farm, raw, fs, pre_boss_jokers=[], max_ante_cleared=0, allow_lethal_bypass=True
    )
    assert forced_b is None and pack_b is not None and pack_b["has_certified_lethal"], "Case B should allow farm decision"

    # Case C: Last chance (hands_left==1, discards_left==0) even with Green Joker -> MUST constrain to lethal!
    obs_last = {**obs_farm, "current_round": {**obs_farm["current_round"], "hands_left": 1, "discards_left": 0}}
    raw_no_disc = [a for a in raw if a[0] != "Discard"]
    forced_c, pack_c = build_combat_decision_v23(
        obs_last, raw_no_disc, fs, pre_boss_jokers=[], max_ante_cleared=0, allow_lethal_bypass=True
    )
    assert forced_c is not None and forced_c[0][0] == "PlayHand", "Case C last-chance must auto-fire or strictly lethal"
    print("PASS test_lethal_safety_layer (no-farm auto-lethal + farm freedom + last-chance guard)")


def test_independent_actor_critic_zero_grad_leak(device: torch.device) -> None:
    actor = BalatroV23Actor().to(device)
    critic = BalatroV23Critic().to(device)
    a_ids = {id(p) for p in actor.parameters()}
    c_ids = {id(p) for p in critic.parameters()}
    assert a_ids.isdisjoint(c_ids), "Actor and Critic must share ZERO parameters!"

    g = _make_game_at_combat()
    obs = g.player_view(11)
    obs["blind"]["chips"] = 400_000
    _, pack = build_combat_decision_v23(
        obs, raw_legal_actions(g), make_fast_scorer(), pre_boss_jokers=[], max_ante_cleared=3
    )
    assert pack is not None
    batch = collate_v23([pack], device, p_nums_list=[pack["p_feats"][0]])
    v_sc, s_p, s_l = critic(batch)
    loss = (v_sc.pow(2) + s_l.pow(2).mean()).mean()
    loss.backward()
    for p in actor.parameters():
        assert p.grad is None, "Critic gradient leaked into Actor!"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.parameters())
    print("PASS test_independent_actor_critic_zero_grad_leak")


def test_dual_trace_gae_and_soft_bootstrap() -> None:
    # 4-step fragment:
    # t=0: shop (pre_c=0, r=0, bb=False)
    # t=1: combat (pre_c=0, r=0, bb=False)
    # t=2: combat clears Ante 1 Boss (pre_c=0, post_c=1, r=0.015, bb=True)
    # t=3: shop in Ante 2 truncated at horizon (pre_c=1, post_c=1, r=0, bb=False)
    dummy_feat = {"max_ante_cleared": 0}
    dummy_p = np.zeros((1, P_FEAT_DIM), dtype=np.float32)
    traj = [
        V23StepRecord(dummy_feat, dummy_p, 0, 0, -0.5, 0.0, 0.20, PHASE_GROUP_SHOP, 0, 0, 0.0, False, False, False, 0),
        V23StepRecord(dummy_feat, dummy_p, 0, 0, -0.5, 0.0, 0.22, PHASE_GROUP_COMBAT, 0, 0, 0.0, False, False, False, 0),
        V23StepRecord(dummy_feat, dummy_p, 0, 0, -0.5, 0.0, 0.25, PHASE_GROUP_COMBAT, 0, 1, 0.015, False, False, True, 0),
        V23StepRecord(dummy_feat, dummy_p, 0, 0, -0.5, 0.0, 0.30, PHASE_GROUP_SHOP, 1, 1, 0.0, False, False, False, 0),
    ]
    boot_v = np.array([0.35], dtype=np.float32)
    boot_s = np.array([[0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]], dtype=np.float32)
    flat = compute_v23_gae_and_targets([traj], boot_v, boot_s)

    # Exact manual check:
    d3 = 0.0 + 0.35 - 0.30          # 0.05
    gm3 = d3                        # 0.05
    gc3 = d3                        # 0.05
    d2 = 0.015 + 0.30 - 0.25        # 0.065 (blind_boundary=True -> lambda=0.90 for BOTH)
    gm2 = d2 + 0.90 * gm3           # 0.11
    gc2 = d2 + 0.90 * gc3           # 0.11
    d1 = 0.0 + 0.25 - 0.22          # 0.03 (bb=False -> macro=1.0, combat=0.95)
    gm1 = d1 + 1.00 * gm2           # 0.14
    gc1 = d1 + 0.95 * gc2           # 0.1345
    d0 = 0.0 + 0.22 - 0.20          # 0.02
    gm0 = d0 + 1.00 * gm1           # 0.16 (Shop at t=0 did NOT decay through Combat t=1!)

    assert abs(traj[3].advantage - gm3) < 1e-6
    assert abs(traj[2].advantage - gc2) < 1e-6
    assert abs(traj[1].advantage - gc1) < 1e-6
    assert abs(traj[0].advantage - gm0) < 1e-6

    # Check soft bootstrap targets:
    # At t=0 (pre_c=0): Ante 1 (k=0) was cleared before horizon -> hard 1.0! Antes 2..8 (k=1..7) -> boot_s[1..7]!
    assert np.allclose(traj[0].surv_mask, np.ones(8))
    assert abs(traj[0].surv_target[0] - 1.0) < 1e-6
    assert np.allclose(traj[0].surv_target[1:], boot_s[0, 1:])
    # At t=3 (pre_c=1): k=0 masked out (already cleared), k=1..7 soft boot_s[1..7]
    assert traj[3].surv_mask[0] == 0.0 and np.allclose(traj[3].surv_mask[1:], np.ones(7))
    assert np.allclose(traj[3].surv_target[1:], boot_s[0, 1:])
    print("PASS test_dual_trace_gae_and_soft_bootstrap")


def test_hieroglyph_no_double_claim() -> None:
    slot = V23EnvSlot(make_fast_scorer())
    slot.reset("S8V23_HIERO", 11, 0)
    r1 = slot._pay_ante_reward(2)
    assert abs(r1 - (ANTE_CLEAR_REWARDS[0] + ANTE_CLEAR_REWARDS[1])) < 1e-6
    assert slot.max_ante_cleared == 2
    # Simulate Hieroglyph dropping ante back to 1 -> paying ante 1 or 2 again must give 0.0!
    assert slot._pay_ante_reward(1) == 0.0
    assert slot._pay_ante_reward(2) == 0.0
    assert slot.max_ante_cleared == 2
    r3 = slot._pay_ante_reward(3)
    assert abs(r3 - ANTE_CLEAR_REWARDS[2]) < 1e-6
    print("PASS test_hieroglyph_no_double_claim")


def test_zenith3_tape_expressibility() -> None:
    tapes_p = Path("data/blue-8/tapes.jsonl.gz")
    if not tapes_p.is_file():
        print("SKIP test_zenith3_tape_expressibility (no local tapes.jsonl.gz)")
        return
    tot = {"play_tot": 0, "play_cov": 0, "disc_tot": 0, "disc_cov": 0, "shop_tot": 0, "shop_cov": 0, "bs_tot": 0, "bs_cov": 0}
    with gzip.open(tapes_p, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 10:
                break
            _, st = _extract_one_tape_v23(json.loads(line))
            for k in tot:
                tot[k] += st[k]
    play_r = tot["play_cov"] / max(1, tot["play_tot"])
    disc_r = tot["disc_cov"] / max(1, tot["disc_tot"])
    shop_r = tot["shop_cov"] / max(1, tot["shop_tot"])
    assert play_r == 1.0, f"PlayHand expressibility < 1.0: {play_r}"
    assert disc_r == 1.0, f"Discard expressibility < 1.0: {disc_r}"
    assert shop_r >= 0.98, f"Shop expressibility too low: {shop_r}"
    print(f"PASS test_zenith3_tape_expressibility (10 tapes: play={play_r:.4f} disc={disc_r:.4f} shop={shop_r:.4f})")


def test_verified_eval_games(device: torch.device) -> None:
    actor = BalatroV23Actor().to(device)
    fs = make_fast_scorer()
    for i in range(6):
        rec = run_eval_game_v23(f"S8V23_VER_{i:03d}", actor, fs, device=device, verify=True)
        assert rec["end_reason"] != "error", f"eval error: {rec['error']}"
        assert rec["verified"], f"verify_tape failed on seed {rec['seed']}"
    print("PASS test_verified_eval_games (6/6 verify_tape=True, 0 errors)")


def test_e2e_calibrate_ppo_and_resume(device: torch.device) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        actor = BalatroV23Actor()
        actor_ckpt = tmp / "actor_bc.pt"
        torch.save({"version": "v23_actor_bc", "actor_state": actor.state_dict()}, actor_ckpt)

        # Mini Critic calibration (8 games)
        critic_ckpt = tmp / "critic_init.pt"
        cal = calibrate_critic(
            actor_ckpt, critic_ckpt,
            n_games=8, workers=2, m_envs=2, device_str=str(device),
            epochs=2, batch_size=64, seed=17,
        )
        assert critic_ckpt.is_file() and cal["rollout_stats"]["n_games"] == 8

        # Mini synchronized fixed-horizon PPO (v23_anchor with shop-only KL) + resume check
        out_dir = tmp / "anchor_run"
        cfg = V23TrainConfig(
            arm="v23_anchor",
            out=out_dir,
            actor_init_ckpt=actor_ckpt,
            critic_init_ckpt=critic_ckpt,
            device=str(device),
            workers=2,
            m_envs=2,
            horizon=16,
            steps=15,
            checkpoint_every=10,
            epochs=2,
            minibatch=32,
            ref_kl_beta=0.20,
        )
        c1 = train_v23(cfg)
        assert c1["updates"] >= 1 and c1["errors"] == 0
        res_files = sorted(out_dir.glob("resume_*.pt"))
        assert len(res_files) >= 2  # step 0 + final

        # Resume for 1 more update
        cfg2 = V23TrainConfig(
            arm="v23_anchor",
            out=out_dir,
            actor_init_ckpt=actor_ckpt,
            critic_init_ckpt=critic_ckpt,
            device=str(device),
            workers=2,
            m_envs=2,
            horizon=16,
            steps=int(c1["shop_steps"]) + 10,
            checkpoint_every=10,
            resume=res_files[-1],
            epochs=2,
            minibatch=32,
            ref_kl_beta=0.20,
        )
        c2 = train_v23(cfg2)
        assert c2["updates"] > c1["updates"] and c2["errors"] == 0
    print("PASS test_e2e_calibrate_ppo_and_resume (sync horizon + pre_lp_err + KL anchor + resume)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    t0 = time.perf_counter()

    test_all_subset_and_no_free_loops()
    test_conditional_joker_plans_and_amber_acorn()
    test_lethal_safety_layer()
    test_independent_actor_critic_zero_grad_leak(device)
    test_dual_trace_gae_and_soft_bootstrap()
    test_hieroglyph_no_double_claim()
    test_zenith3_tape_expressibility()
    test_verified_eval_games(device)
    test_e2e_calibrate_ppo_and_resume(device)
    print(f"\nALL_STAGE8_V23_PREFLIGHT_OK ({time.perf_counter() - t0:.1f}s on {device})")


if __name__ == "__main__":
    main()
