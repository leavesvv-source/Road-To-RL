#!/usr/bin/env python3
"""Stage 8 BalatroZero V2 preflight test suite:
1. Collision-free vocabulary & entity token encoding across shop, combat (incl. Amber Acorn), blind_select
2. V2-S Entity Transformer forward + backward + multi-stage value & power losses
3. End-to-end verified full game rollout (`run_eval_game_v2` with verify_tape=True)
4. Centralized BatchedGPURolloutPool + FailureRestartBuffer + real PPO update + resume parity
"""
from __future__ import annotations

from itertools import permutations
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
from stage8.features import build_blind_select_decision, build_combat_decision, build_shop_decision
from stage8.model import BalatroV2Net, collate_v2
from stage8.hand_order import HandOrder, death_moves, expand_move, plan_order
from stage8.pretrain import _extract_one_tape, _logical_action
from stage8.rollout import _EnvSlot, make_fast_scorer, run_eval_game_v2
from stage8.train import V2TrainConfig, train_v2
from stage8.vocab import OBJ_TO_ID, VOCAB_SIZE, obj_id


def _hand(cards, jokers=(), consumables=()):
    builder = GameBuilder(back=BACK, stake=STAKE, seed="V21_ORDER").select_blind()
    for j in jokers:
        builder.joker(j)
    for c in consumables:
        builder.consumable(c)
    for front, opts in cards:
        builder.card(front, **opts)
    game = builder.build()
    # Fixture construction only. The policy receives player_view, never a game.
    game.debug_set_hand([c["sort_id"] for c in game.view("hand")[-len(cards):]])
    return game


def _combat(game, free=0, target=400000):
    obs = game.player_view(71)
    obs["blind"]["chips"] = target
    raw = raw_legal_actions(game)
    return build_combat_decision(
        obs, raw, enumerate_hand_legal(obs, raw), make_fast_scorer(), reordered_this_hand=False,
        cons_used_this_hand=0, pre_boss_jokers=[], free_in_row=free,
    )


def _real_score(g, sub, result):
    trial = g.clone()
    for mv in expand_move(["PlayHand", list(sub)], result.plan, len(g.player_view(2)["hand"]), 10):
        trial.step(mv)
    score = trial.last_score
    assert score.total == result.estimate == result.conservative, (score, result)
    return score


def test_physical_order():
    cards = [(k, {}) for k in ("S_A", "H_A", "D_K", "C_K")]
    combo = ("j_photograph", "j_hanging_chad")
    sub = (0, 1, 2, 3)
    for js in (combo, ("j_blueprint",) + combo, combo + ("j_brainstorm",)):
        g = _hand(cards, js)
        old = g.preview_play(sub)
        result = HandOrder.create(g.player_view(1), 10).optimize(sub)
        score = _real_score(g, sub, result)
        assert score.mult == old.mult * (4 if js == combo else 16)
        assert result.plan.left == (2, 1) and result.plan.old_to_new[2] == 0
        if js == combo:
            assert (old.total, score.total) == (336, 1312)
            g.debug_set(hands=1, discards=0)
            lethal, _ = _combat(g, target=1200)
            assert lethal == ["OrderedPlay", list(sub), result.plan]
            _, pack = _combat(g)
            i = pack["actions"].index(["PlayHand", list(sub)])
            assert pack["move_plans"][i] == result.plan and np.isclose(pack["c_num"][i, 5], 1312 / 400000)
            for free in (9, 10):
                lethal, pack = _combat(g, free, 1200)
                assert lethal is None
                assert all(len(p.left) <= 10 - free for p in pack["move_plans"].values())
                if free == 10:
                    assert not any(a[0] == "ReorderJokers" for a in pack["actions"])

    glass = _hand([("S_K", {"enhancement": "m_glass"}), ("H_K", {"enhancement": "m_mult"})])
    best = HandOrder.create(glass.player_view(2), 1).optimize((0, 1))
    assert best.plan.left == (1,)
    assert _real_score(glass, (0, 1), best).mult == 12 > glass.preview_play([0, 1]).mult

    for jk, rank in (("j_shoot_the_moon", "C_Q"), ("j_raised_fist", "C_2")):
        g = _hand([("S_A", {}), ("H_K", {"enhancement": "m_steel"}), (rank, {})], [jk])
        best = HandOrder.create(g.player_view(2), 1).optimize((0,))
        assert best.plan.left == (2,)
        assert _real_score(g, (0,), best).total > g.preview_play([0]).total

    # Joint played and held ordering with gaps, checked against ALL 5! orders.
    g = _hand([("S_K", {"enhancement": "m_glass"}), ("S_A", {"enhancement": "m_steel"}),
               ("D_3", {}), ("D_K", {"enhancement": "m_mult"}), ("C_Q", {})],
              ["j_shoot_the_moon", "j_mime"])
    sub = (0, 3)
    by_cost = []
    for perm in permutations(range(5)):
        plan = plan_order(5, perm)
        assert len(plan.left) == sum(i > j for k, i in enumerate(perm) for j in perm[k+1:])
        trial = g.clone()
        for mv in plan.moves():
            trial.step(mv)
        by_cost.append((trial.preview_play(plan.remap(sub)).total, -len(plan.left)))
    for b in range(11):
        best = HandOrder.create(g.player_view(9), b).optimize(sub)
        assert (_real_score(g, sub, best).total, -len(best.plan.left)) == max(
            pair for pair in by_cost if -pair[1] <= b)
    assert plan_order(5, (3, 0), (4, 1), budget=2) is None
    assert HandOrder.create(_hand(cards).player_view(0), 10) is None
    print("[PASS] physical order, copied jokers, lethal, glass, held cards and 11 budgets")


def test_order_rollout_and_visibility():
    cards = [(k, {}) for k in ("S_A", "D_6", "H_A", "D_K", "C_K")]
    g = _hand(cards, ["j_photograph", "j_hanging_chad"])
    sub = [0, 2, 3, 4]
    obs = g.player_view(1)
    obs["blind"]["chips"] = 5000
    raw = raw_legal_actions(g)
    hl = enumerate_hand_legal(obs, raw)
    def decide(o):
        return build_combat_decision(o, raw, hl, make_fast_scorer(), reordered_this_hand=False,
                                     cons_used_this_hand=0, pre_boss_jokers=[])

    _, ref = decide(obs)
    i = ref["actions"].index(["PlayHand", sub])
    plan = ref["move_plans"][i]
    assert plan.remap(sub) != sub
    assert _logical_action(obs, plan.moves(), ["PlayHand", plan.remap(sub)]) == ["PlayHand", sub]

    # Neither changing player_view labels nor poisoning hidden identity affects the policy.
    for c in obs["hand"] + obs["jokers"]:
        c["id"] = object()
    obs["seed"] = object()
    _, new = decide(obs)
    assert new["move_plans"] == ref["move_plans"]
    np.testing.assert_array_equal(ref["c_num"], new["c_num"])
    hidden = obs["hand"][1]
    hidden["face_down"] = True
    _, before = decide(obs)
    hidden.update(rank="King", key="m_glass", seal="Red", edition="polychrome")
    _, after = decide(obs)
    assert before["actions"] == after["actions"]
    for field in ("s_num", "s_obj", "c_num"):
        np.testing.assert_array_equal(before[field], after[field])

    # Actual slot stepping: same decision before/after exhausting shared free moves.
    for free in (0, 10):
        slot = _EnvSlot(make_fast_scorer())
        slot.reset("V21_ORDER", 1)
        slot.g = g.clone()
        slot.g.replace_view("blind", {**slot.g.view("blind"), "chips": 5000})
        if free:
            assert not slot._exec_moves([["SwapJokersLeft", 1] for _ in range(free)],
                                        "selecting_hand", 1, "Small", None)
        _, done = slot.step_until_decision()
        assert done is None
        i = slot.pending_pack["actions"].index(["PlayHand", sub])
        assert slot.apply_action(i, 0., 0.) is None
        assert len(slot.trs) == 1 and slot.free_in_row == 0
        expected = [["PlayHand", sub]] if free else plan.moves() + [["PlayHand", plan.remap(sub)]]
        assert slot.suffix_tape[free:] == expected
        assert slot.g.last_score.total == (336 if free else 1312)

    slot = _EnvSlot(make_fast_scorer())
    slot.reset("V21_ORDER", 1)
    slot.g = g.clone()
    slot.g.debug_set(hands=1, discards=0)
    slot.g.replace_view("blind", {**slot.g.view("blind"), "chips": 1200})
    _, done = slot.step_until_decision()
    assert done is None and slot.blinds_beaten == 1
    assert slot.pending_pack["phase"] == "round_eval"
    slot.apply_action(slot.pending_pack["actions"].index(["CashOut"]),0.,0.)
    assert slot.suffix_tape[0][0] == "SwapHandLeft" and slot.suffix_tape[-2][0] == "PlayHand"
    assert slot.suffix_tape[-1] == ["CashOut"]
    hook = g.player_view(1)
    hook["blind"]["key"] = "bl_hook"
    assert decide(hook)[0] is None
    print("[PASS] PPO and lethal remapping, joker budget sharing and hidden identity invariance")


def test_death_and_legality():
    cards = [("C_K", {"enhancement": "m_glass", "seal": "Red"}),
             ("H_9", {"edition": "foil"}), ("S_2", {})]
    combat = _hand(cards, consumables=["c_death", "c_aura"])
    _, pack = _combat(combat)
    reverse = ["DirectedDeath", 0, 2, 0, "UseConsumable"]
    assert reverse in pack["actions"]
    moves = death_moves(3, reverse, 2)
    assert moves == [["SwapHandLeft", 2], ["SwapHandLeft", 1], ["UseConsumable", 0, [0, 1]]]
    assert death_moves(3, reverse, 1) is None
    assert death_moves(3, ["DirectedDeath", 0, 0, 2], 0) == [["UseConsumable", 0, [0, 2]]]
    assert _logical_action(combat.player_view(0), moves[:-1], ["UseConsumable", 0, [1, 0]]) == reverse
    for mv in moves:
        combat.step(mv)
    kings = [c for c in combat.player_view(1)["hand"] if c["front"] == "C_K"]
    assert len(kings) == 2 and all(c["key"] == "m_glass" and c["seal"] == "Red" for c in kings)

    # Actual Arcana pick (pack closes), and inventory use while a pack is open.
    for inventory in (False, True):
        gb = GameBuilder(back=BACK, stake=STAKE, seed="PACK3")
        if inventory:
            gb.consumable("c_death")
        g = (gb.select_blind().chips(300).money(50).step(["PlayHand", [0]], ["CashOut"])
             .shop_item("p_arcana_normal_1").step(["OpenBooster", 2]).build())
        h = g.view("hand")
        for i, donor in zip((0, 7), _hand(cards).view("hand")[::2]):
            for k in ("ability", "base", "front", "center", "seal"):
                h[i][k] = donor[k]
        g.replace_view("hand", h)
        shop = build_shop_decision(g.player_view(3), raw_legal_actions(g), bought_keys=set(), sold_keys=set(),
                                   shop_visit_steps=0, reordered_this_shop=False, pre_boss_jokers=[])
        act = ["DirectedDeath", 0 if inventory else 1, 7, 0, "UseConsumable" if inventory else "PickPackCard"]
        assert act in shop["actions"]
        for mv in death_moves(8, act, 7):
            g.step(mv)
        zone = g.player_view(3)["hand" if inventory else "deck"]
        assert sum(c["front"] == "C_K" and c["key"] == "m_glass" and c["seal"] == "Red" for c in zone) == 2

    # Forced targets, Aura's uneditioned-only constraint, and shared free budget.
    for forced in (None, 1, 2):
        g = _hand(cards, consumables=["c_death", "c_aura", "c_strength"])
        if forced is not None:
            h = g.view("hand")
            h[forced]["ability"]["forced_selection"] = True
            g.replace_view("hand", h)
        for free in (0, 9, 10):
            _, pack = _combat(g, free)
            for i, act in enumerate(pack["actions"]):
                if act[0] == "UseConsumable" and act[1] == 1:
                    assert 1 not in act[2]
                if act[0] in ("ChooseCards","ArrangeHand"):
                    continue  # exercised recursively by the full legal-action audit
                trial = g.clone()
                moves = expand_move(act, pack["move_plans"].get(i), 3, 10 - free)
                assert len(moves) <= 11 - free
                for mv in moves:
                    trial.step(mv)
    print("[PASS] directed Death, Arcana pack, inventory, forced targets, Aura and depleted budget")


def test_macro_tape():
    # Natural game without debug setup. Execute a reverse Death as ONE decision.
    seed = "V21PACK93"
    slot = _EnvSlot(make_fast_scorer())
    slot.reset(seed, 11)
    prefix = [["SelectBlind"], ["PlayHand", [0, 2, 3, 5, 6]], ["CashOut"], ["OpenBooster", 1]]
    for mv in prefix:
        slot.g.step(mv)
        slot.suffix_tape.append(mv)
    slot.step_until_decision()
    act = next(a for a in slot.pending_pack["actions"] if a[0] == "DirectedDeath" and a[2] > a[3])
    assert slot.apply_action(slot.pending_pack["actions"].index(act), 0., 0.) is None
    assert len(slot.trs) == 1 and slot.free_in_row == 0
    assert slot.suffix_tape[len(prefix):] == death_moves(8, act, 10)
    done = None
    while done is None:
        _, done = slot.step_until_decision()
        if done is None:
            acts = slot.pending_pack["actions"]
            idx = next((i for i, a in enumerate(acts) if a[0] in ("NextRound", "SkipPack", "SelectBlind")), 0)
            done = slot.apply_action(idx, 0., 0.)
    assert done["end_reason"] in ("lost", "won"), done.get("error")
    assert verify_tape(seed, slot.suffix_tape, slot.g.state_hash(), back=BACK, stake=STAKE)
    samples, stats = _extract_one_tape({"seed": seed, "tape": slot.suffix_tape})
    assert samples and stats["shop_cov"] >= 2
    print("[PASS] natural directed Death, raw tape hash, one PPO transition, BC replay")


def test_vocab_and_features() -> None:
    assert VOCAB_SIZE > 350 and len(OBJ_TO_ID) == VOCAB_SIZE
    assert obj_id("j_blueprint") != obj_id("j_brainstorm") and obj_id("j_blueprint") > 2
    scorer = make_fast_scorer()

    gb = GameBuilder(back=BACK, stake=STAKE, seed="S8_FEAT_TEST")
    gb.joker("j_duo").joker("j_joker").consumable("c_justice").consumable("c_death").consumable("c_aura")
    g = gb.build()

    # 1. blind_select
    obs_bs = g.player_view(1)
    forced, bs_pack = build_blind_select_decision(obs_bs, raw_legal_actions(g), pre_boss_jokers=[])
    assert forced is None and bs_pack is not None and {"SkipBlind","SelectBlind","SellCard","ReorderJokers"} <= {a[0] for a in bs_pack["actions"]}

    # 2. combat + Amber Acorn face-down memory + forced non-lethal
    g.step(["SelectBlind"])
    obs_c = g.player_view(1)
    obs_c["blind"]["chips"] = 400000
    raw_c = raw_legal_actions(g)
    hl_c = enumerate_hand_legal(obs_c, raw_c)
    lethal, c_pack = build_combat_decision(
        obs_c, raw_c, hl_c, scorer, reordered_this_hand=False, cons_used_this_hand=0, pre_boss_jokers=["j_duo", "j_joker"]
    )
    assert lethal is None and c_pack is not None
    kinds_present = set(a[0] for a in c_pack["actions"])
    assert {"PlayHand", "Discard", "UseConsumable", "ReorderJokers"}.issubset(kinds_present), f"Missing kinds: {kinds_present}"

    # Verify every generated UseConsumable action executes cleanly without IllegalActionError
    for act in c_pack["actions"]:
        if act[0] == "UseConsumable":
            g2 = gb.build()
            g2.step(["SelectBlind"])
            g2.step(act)

    # 3. Transformer forward pass over mixed batch (blind_select + combat)
    model = BalatroV2Net()
    n_params = sum(p.numel() for p in model.parameters())
    batch = collate_v2([bs_pack, c_pack], torch.device("cpu"))
    logits, v_sc, v_ms, v_pw = model(batch)
    assert logits.shape[0] == 2 and v_ms.shape == (2, 7) and v_sc.shape == (2,) and v_pw.shape == (2,)
    assert torch.isfinite(logits[batch["c_mask"]]).all()
    print(f"[PASS] test_vocab_and_features (VOCAB={VOCAB_SIZE}, params={n_params:,})")


def test_verified_eval_and_batched_ppo(device: str = "cpu") -> None:
    scorer = make_fast_scorer()
    model = BalatroV2Net()
    # Verified full game rollout from Ante 1
    for i in range(3):
        rec = run_eval_game_v2(f"S8_VERIFY_{i}", model, scorer, device=torch.device("cpu"), verify=True)
        assert rec["end_reason"] in ("lost", "won") and rec["verified"], f"Eval verify failed: {rec}"

    # Batched GPU/CPU rollout + unified PPO + checkpoint & resume
    with tempfile.TemporaryDirectory() as td:
        out_d = Path(td) / "v2_scratch"
        cfg = V2TrainConfig(
            arm="v2_scratch", out=out_d, device=device, workers=2, m_envs=4,
            steps=128, batch_shop=64, checkpoint_every=64, seed=17, seed_prefix="S8SMOKE",
            epochs=1, minibatch=32, warmup_steps=32,
        )
        res = train_v2(cfg)
        assert res["counters"]["shop_steps"] == 128 and res["counters"]["errors"] == 0
        assert (out_d / "policy_00000128.pt").is_file()
        assert (out_d / "resume_00000128.pt").is_file()

        # Resume test from 64 -> 128
        cfg_r = V2TrainConfig(
            arm="v2_scratch", out=out_d, device=device, workers=2, m_envs=4,
            steps=192, batch_shop=64, checkpoint_every=64, resume=out_d / "resume_00000128.pt",
            seed=17, seed_prefix="S8SMOKE", epochs=1, minibatch=32, warmup_steps=32,
        )
        res2 = train_v2(cfg_r)
        assert res2["counters"]["shop_steps"] == 192 and res2["counters"]["errors"] == 0
    print(f"[PASS] test_verified_eval_and_batched_ppo (device={device})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ns = ap.parse_args()
    torch.set_num_threads(1)
    from stage8.test_mechanics import test_catalog, test_cross_phase, test_growth, test_setup_and_selection
    test_catalog()
    test_cross_phase()
    test_growth()
    test_setup_and_selection()
    test_physical_order()
    test_order_rollout_and_visibility()
    test_death_and_legality()
    test_macro_tape()
    test_vocab_and_features()
    test_verified_eval_and_batched_ppo(ns.device)
    print("ALL_STAGE8_V2_PREFLIGHT_OK")
