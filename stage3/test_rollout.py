#!/usr/bin/env python3
"""Tests for stage3.rollout: parallel determinism, pairs callback, overshoot, and error handling."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import types
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.control import feature_row, run_game
from stage2.ppo import (
    ActorCritic,
    BLIND_REWARD,
    DEFAULT_BC_CKPT,
    EXPLORE_COEF,
    EXPLORE_RUN_CAP,
    IGNORED_JOKER_KEYS,
    PPOShop,
    Transition,
    VALID_END_REASONS,
    WIN_REWARD,
    novelty_decay_factor,
)
from stage2.tactics import Tactics
from stage3.rollout import RolloutPool, RolloutShop, _episode_seeds, _load_tactics, _run_one_episode

SMOKE_SEEDS_PATH = _ROOT / "results/stage2/smoke_seeds.json"


def _load_bc_actor_critic() -> ActorCritic:
    torch.manual_seed(17)
    model = ActorCritic()
    model.load_bc_checkpoint(_ROOT / DEFAULT_BC_CKPT, torch.device("cpu"))
    model.eval()
    return model


def _assert_episode_schema(ep: dict[str, Any]) -> None:
    assert set(ep.keys()) == {"transitions", "pairs", "end_reason", "blinds", "ante"}
    assert ep["end_reason"] in VALID_END_REASONS
    assert isinstance(ep["blinds"], int) and not isinstance(ep["blinds"], bool) and ep["blinds"] >= 0
    assert isinstance(ep["ante"], int) and not isinstance(ep["ante"], bool) and ep["ante"] >= 1

    trs = ep["transitions"]
    assert isinstance(trs, list)
    for tr in trs:
        assert isinstance(tr, Transition)
        assert isinstance(tr.action, int)
        assert math.isfinite(tr.old_logp) and math.isfinite(tr.old_value) and math.isfinite(tr.reward)
        assert tr.explore_bonus == 0.0, f"Plain rollout must not add explore_bonus: {tr.explore_bonus}"
        assert math.isclose(tr.reward, tr.blind_reward + tr.win_reward, rel_tol=0.0, abs_tol=1e-12)

    pairs = ep["pairs"]
    assert isinstance(pairs, list)
    seen: set[tuple[str, tuple[str, str]]] = set()
    for item in pairs:
        assert isinstance(item, tuple) and len(item) == 3
        tr_idx, bucket, pair = item
        assert isinstance(tr_idx, int) and not isinstance(tr_idx, bool)
        assert -1 <= tr_idx < len(trs)
        assert bucket in ("1-2", "3-5", "6-8")
        assert isinstance(pair, tuple) and len(pair) == 2
        assert isinstance(pair[0], str) and isinstance(pair[1], str)
        assert pair[0] <= pair[1]
        assert pair[0] not in IGNORED_JOKER_KEYS and pair[1] not in IGNORED_JOKER_KEYS
        assert (bucket, pair) not in seen, f"Duplicate (bucket, pair) in episode: {(bucket, pair)}"
        seen.add((bucket, pair))


def _assert_episodes_equal(ep_a: dict[str, Any], ep_b: dict[str, Any]) -> None:
    assert ep_a["end_reason"] == ep_b["end_reason"]
    assert ep_a["blinds"] == ep_b["blinds"]
    assert ep_a["ante"] == ep_b["ante"]
    assert ep_a["pairs"] == ep_b["pairs"]
    trs_a, trs_b = ep_a["transitions"], ep_b["transitions"]
    assert len(trs_a) == len(trs_b)
    for ta, tb in zip(trs_a, trs_b):
        assert ta.action == tb.action
        assert ta.old_logp == tb.old_logp
        assert ta.old_value == tb.old_value
        assert ta.reward == tb.reward
        assert ta.blind_reward == tb.blind_reward
        assert ta.win_reward == tb.win_reward
        assert ta.explore_bonus == tb.explore_bonus
        assert len(ta.feature) == len(tb.feature)
        for fa, fb in zip(ta.feature, tb.feature):
            if isinstance(fa, np.ndarray):
                assert np.array_equal(fa, fb)
            else:
                assert fa == fb


def test_rollout_shop_pairs_callback_and_pre_choice() -> None:
    model = _load_bc_actor_critic()
    shop = RolloutShop(model=model, feature_row_fn=feature_row)
    shop.reset_episode(0)

    # Pre-choice SelectBlind with 2 valid jokers + ignored markers -> tr_idx == -1
    shop.on_step(
        ["SelectBlind"],
        "blind_select",
        "selecting_hand",
        1,
        ["j_zany", "__face_down__", "j_abstract", "", "__unknown__", "__none__"],
    )
    assert shop.ep_pairs == [(-1, "1-2", ("j_abstract", "j_zany"))]

    # Simulate first shop transition
    dummy_tr = Transition(feature=(), action=0, old_logp=-0.5, old_value=0.1)
    shop.ep_transitions.append(dummy_tr)

    # Same ante bucket (ante 2 -> "1-2"), same pair + a third joker
    shop.on_step(
        ["SelectBlind"],
        "blind_select",
        "selecting_hand",
        2,
        ["j_zany", "j_abstract", "j_banner"],
    )
    assert shop.ep_pairs == [
        (-1, "1-2", ("j_abstract", "j_zany")),
        (0, "1-2", ("j_abstract", "j_banner")),
        (0, "1-2", ("j_banner", "j_zany")),
    ]

    # Blind beaten adds BLIND_REWARD on latest transition, no explore bonus
    shop.on_step(["PlayHand", [0]], "selecting_hand", "round_eval", 2, [])
    assert math.isclose(shop.ep_transitions[-1].blind_reward, BLIND_REWARD)
    assert math.isclose(shop.ep_transitions[-1].reward, BLIND_REWARD)
    assert shop.ep_transitions[-1].explore_bonus == 0.0

    # New ante bucket (ante 3 -> "3-5") re-records pair at current tr_idx
    shop.ep_transitions.append(Transition(feature=(), action=1, old_logp=-0.3, old_value=0.2))
    shop.on_step(["SelectBlind"], "blind_select", "selecting_hand", 3, ["j_zany", "j_abstract"])
    assert shop.ep_pairs[-1] == (1, "3-5", ("j_abstract", "j_zany"))

    # Win reward on finalize_episode
    shop.finish("won")
    ep_stat = shop.finalize_episode({"end_reason": "won", "blinds": 24, "ante": 9})
    assert ep_stat["end_reason"] == "won"
    assert math.isclose(shop.ep_transitions[-1].win_reward, WIN_REWARD)
    assert math.isclose(shop.ep_transitions[-1].reward, WIN_REWARD)
    assert shop.ep_transitions[-1].explore_bonus == 0.0
    print("[PASS] test_rollout_shop_pairs_callback_and_pre_choice")


def test_explore_replay_equivalence() -> None:
    """Verify RolloutShop plain transitions + pairs exactly reproduce PPOShop(arm='explore')."""
    seeds = json.loads(SMOKE_SEEDS_PATH.read_text(encoding="utf-8"))[:6]
    tactics = Tactics()
    model = _load_bc_actor_critic()
    total_steps = 1000

    # Reference: stage2.ppo.PPOShop in explore mode
    ref_counts: dict[tuple[str, tuple[str, str]], int] = {}
    ref_shop = PPOShop(model, feature_row, arm="explore", total_steps=total_steps, novelty_counts=ref_counts)

    # Candidate: RolloutShop + post-hoc deterministic explore reward calculation
    cand_shop = RolloutShop(model, feature_row)
    cand_counts: dict[tuple[str, tuple[str, str]], int] = {}

    global_step = 0
    total_pairs_seen = 0
    for s in seeds:
        rng_seed, view_key = _episode_seeds(17, s)

        random.seed(rng_seed)
        np.random.seed(rng_seed & 0xFFFF_FFFF)
        torch.manual_seed(rng_seed)
        ref_shop.reset_episode(global_step)
        rec_ref = run_game(s, tactics, ref_shop, run_id=f"ref-{s}", view_key=view_key, verify=False)
        ref_shop.finalize_episode(rec_ref)

        ep_cand = _run_one_episode(tactics, cand_shop, 0, s, 17)
        total_pairs_seen += len(ep_cand["pairs"])

        # Reconstruct explore bonuses from ep_cand["pairs"] identically to PPOShop.on_step
        trs = ep_cand["transitions"]
        ep_bonus = 0.0
        # Group consecutive pairs by (tr_idx, bucket)
        i = 0
        pairs_list = ep_cand["pairs"]
        while i < len(pairs_list):
            tr_idx, bucket, _ = pairs_list[i]
            group: list[tuple[str, str]] = []
            while i < len(pairs_list) and pairs_list[i][0] == tr_idx and pairs_list[i][1] == bucket:
                group.append(pairs_list[i][2])
                i += 1
            if tr_idx >= 0:
                inv_sqrt_mean = sum(
                    1.0 / math.sqrt(1.0 + float(cand_counts.get((bucket, p), 0)))
                    for p in group
                ) / float(len(group))
                raw_bonus = EXPLORE_COEF * inv_sqrt_mean
                decay = novelty_decay_factor(global_step + tr_idx, total_steps)
                applied = min(raw_bonus * decay, max(0.0, EXPLORE_RUN_CAP - ep_bonus))
                trs[tr_idx].reward += applied
                trs[tr_idx].explore_bonus += applied
                ep_bonus += applied
        for _, bucket, p in pairs_list:
            cand_counts[(bucket, p)] = cand_counts.get((bucket, p), 0) + 1

        assert len(ref_shop.ep_transitions) == len(trs)
        for tr_r, tr_c in zip(ref_shop.ep_transitions, trs):
            assert tr_r.action == tr_c.action
            assert math.isclose(tr_r.old_logp, tr_c.old_logp, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(tr_r.old_value, tr_c.old_value, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(tr_r.explore_bonus, tr_c.explore_bonus, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(tr_r.reward, tr_c.reward, rel_tol=0.0, abs_tol=1e-12)

        global_step += len(trs)

    assert ref_counts == cand_counts
    print(f"[PASS] test_explore_replay_equivalence (pairs_seen={total_pairs_seen}, counts={len(cand_counts)})")


def test_parallel_pool_reproducibility_and_overshoot() -> None:
    seeds = json.loads(SMOKE_SEEDS_PATH.read_text(encoding="utf-8"))
    model = _load_bc_actor_critic()
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # 2 workers, target=128 and target=192, verify determinism and low overshoot
    with RolloutPool(workers=2) as pool2:
        eps_128_a, cons_128_a = pool2.collect(sd, seeds, seed_base=17, target=128)
        eps_128_b, cons_128_b = pool2.collect(sd, seeds, seed_base=17, target=128)
        eps_220, cons_220 = pool2.collect(sd, seeds, seed_base=17, target=220)
        # Sequential remaining-seeds slice on same pool
        eps_next, cons_next = pool2.collect(sd, seeds[cons_128_a:], seed_base=17, target=96)

    assert cons_128_a == len(eps_128_a)
    assert cons_128_a == cons_128_b
    for ea, eb in zip(eps_128_a, eps_128_b):
        _assert_episode_schema(ea)
        _assert_episodes_equal(ea, eb)

    n128 = sum(len(e["transitions"]) for e in eps_128_a)
    n220 = sum(len(e["transitions"]) for e in eps_220)
    n_next = sum(len(e["transitions"]) for e in eps_next)
    assert n128 >= 128
    assert n220 >= 220
    assert n_next >= 96
    # Overshoot should stay well within ~1-2 games on smoke seeds
    assert n128 - 128 <= 60, f"High overshoot for target=128: collected={n128}"
    assert n220 - 220 <= 60, f"High overshoot for target=220: collected={n220}"

    # Verify prefix consistency: first cons_128_a episodes of eps_220 == eps_128_a
    # AND continuation eps_next matches eps_220[cons_128_a : cons_128_a + cons_next]
    for i in range(min(cons_128_a, cons_220)):
        _assert_episodes_equal(eps_128_a[i], eps_220[i])
    for j in range(min(cons_next, cons_220 - cons_128_a)):
        _assert_episodes_equal(eps_next[j], eps_220[cons_128_a + j])

    # Cross-worker-count reproducibility: workers=1 vs workers=2
    with RolloutPool(workers=1) as pool1:
        eps_1w, cons_1w = pool1.collect(sd, seeds, seed_base=17, target=128)
    for i in range(min(cons_1w, cons_128_a)):
        _assert_episodes_equal(eps_1w[i], eps_128_a[i])

    # Check total pairs observed on real games
    pairs_220 = sum(len(e["pairs"]) for e in eps_220)
    print(
        f"[PASS] test_parallel_pool_reproducibility_and_overshoot "
        f"(t128={n128}/{cons_128_a}g, t220={n220}/{cons_220}g, pairs={pairs_220})"
    )


def test_error_and_edge_cases() -> None:
    model = _load_bc_actor_critic()
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    seeds = json.loads(SMOKE_SEEDS_PATH.read_text(encoding="utf-8"))

    # 1. Fail loudly on game error with seed included
    shop = RolloutShop(model=model, feature_row_fn=feature_row)

    def _broken_run_game(seed: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "end_reason": "error",
            "seed": seed,
            "final_phase": "shop",
            "steps": 7,
            "attempted": ["BuyCard", 99],
            "error": "ValueError: illegal action",
        }

    try:
        _run_one_episode(None, shop, 0, "BADSEED123456789", 17, run_game_fn=_broken_run_game)
        raise AssertionError("Expected RuntimeError on game error")
    except RuntimeError as exc:
        assert "BADSEED123456789" in str(exc)
        assert "illegal action" in str(exc)

    # 2. Seed exhaustion (no wrap), duplicate seed rejection, target=0, closed pool
    pool = RolloutPool(workers=2)
    try:
        assert pool.collect(sd, seeds, seed_base=17, target=0) == ([], 0)

        try:
            pool.collect(sd, seeds[:1], seed_base=17, target=9999)
            raise AssertionError("Expected RuntimeError on seed exhaustion")
        except RuntimeError as exc:
            assert "Exhausted" in str(exc) or "wrap" in str(exc)

        try:
            pool.collect(sd, [seeds[0], seeds[0]], seed_base=17, target=9999)
            raise AssertionError("Expected ValueError on duplicate seeds")
        except ValueError as exc:
            assert "Duplicate seed" in str(exc)

        bad_sd = {k: v.clone() for k, v in sd.items()}
        first_key = next(iter(bad_sd))
        bad_sd[first_key].fill_(float("nan"))
        try:
            pool.collect(bad_sd, seeds[:2], seed_base=17, target=10)
            raise AssertionError("Expected RuntimeError on NaN policy weights")
        except RuntimeError as exc:
            msg = str(exc)
            assert seeds[0] in msg or seeds[1] in msg
            assert "Non-finite" in msg or "FloatingPointError" in msg
    finally:
        pool.close()
        pool.close()  # idempotent

    try:
        pool.collect(sd, seeds, seed_base=17, target=10)
        raise AssertionError("Expected RuntimeError on closed pool")
    except RuntimeError as exc:
        assert "closed" in str(exc)

    # 3. BALATRO_FAST=1 loader dispatch check (in-process stub)
    assert type(_load_tactics(False)) is Tactics

    class _StubFastTactics(Tactics):
        def __init__(self) -> None:
            pass

    stub_mod = types.ModuleType("stage3.fast_tactics")
    stub_mod.FastTactics = _StubFastTactics  # type: ignore[attr-defined]
    prev = sys.modules.get("stage3.fast_tactics")
    sys.modules["stage3.fast_tactics"] = stub_mod
    try:
        loaded = _load_tactics(True)
        assert isinstance(loaded, _StubFastTactics)
    finally:
        if prev is None:
            sys.modules.pop("stage3.fast_tactics", None)
        else:
            sys.modules["stage3.fast_tactics"] = prev

    print("[PASS] test_error_and_edge_cases")


def main() -> None:
    test_rollout_shop_pairs_callback_and_pre_choice()
    test_explore_replay_equivalence()
    test_parallel_pool_reproducibility_and_overshoot()
    test_error_and_edge_cases()
    print("ALL STAGE3 ROLLOUT TESTS PASSED")


if __name__ == "__main__":
    main()
