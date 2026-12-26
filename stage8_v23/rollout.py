"""Stage 8 V2.3 Synchronized Fixed-Horizon Rollout Pool, Dual-Trace GAE & Soft Survival Bootstrap.

Guarantees:
- Strictly single frozen `policy_version` across the entire rollout fragment (`policy_version_span == 0`).
- Ante-clear-only rewards (SkipBlind neutral; monotonic `max_ante_cleared` blocks Hieroglyph double-claim).
- Dual independent GAE traces (Macro: 1.0 in-blind / 0.90 cross-blind; Combat: 0.95 in-blind / 0.90 cross-blind; gamma=1.0).
- Unbiased `S_k(s_T)` soft bootstrap for unfinished survival milestones at horizon truncation (no survivorship bias!).
- Exact per-phase rollout temperature `T_0` applied identically to `a` and `p` heads.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import multiprocessing as mp
from multiprocessing.connection import Connection
import random
import traceback
from typing import Any

import numpy as np
import torch
from jackdaw.core.game import Game

from stage2.control import (
    BACK,
    DEFAULT_MAX_FREE_MOVES,
    DEFAULT_MAX_STEPS,
    FREE_ACTION_KINDS,
    STAKE,
    is_win_state,
    raw_legal_actions,
    verify_tape,
)
from stage2.ppo import masked_categorical_stats
from stage7.combat import capture_public_joker_keys
from stage8.hand_order import SwapPlan, expand_move, forced_indices
from stage8.rollout import make_fast_scorer
from stage8_v23 import (
    ANTE_CLEAR_REWARDS,
    NUM_ANTE_MILESTONES,
    PHASE_GROUP_COMBAT,
    PHASE_GROUP_OTHER,
    PHASE_GROUP_SHOP,
    PHASE_TO_GROUP,
)
from stage8_v23.arrange import JokerPlan
from stage8_v23.features import (
    build_blind_select_decision_v23,
    build_combat_decision_v23,
    build_shop_decision_v23,
)
from stage8_v23.model import (
    BalatroV23Actor,
    BalatroV23Critic,
    collate_state_v23,
    collate_v23,
)


def _strip_feat(pack: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": pack["phase"],
        "s_type": pack["s_type"],
        "s_obj": pack["s_obj"],
        "s_slot": pack["s_slot"],
        "s_num": pack["s_num"],
        "hand_tok_idx": pack["hand_tok_idx"],
        "max_ante_cleared": pack["max_ante_cleared"],
        "c_kind": pack["c_kind"],
        "c_obj": pack["c_obj"],
        "c_num": pack["c_num"],
        "c_card_mask": pack["c_card_mask"],
        "p_feats": pack["p_feats"],  # list[np.ndarray [Lp, P_FEAT_DIM]]
    }


def _strip_for_buffer(feat: dict[str, Any], act_idx: int) -> tuple[dict[str, Any], np.ndarray]:
    """Keep compact state+candidates + ONLY chosen action's p_num [Lp, P_FEAT_DIM] in PPO buffer."""
    p_num = feat["p_feats"][act_idx]
    slim = {k: v for k, v in feat.items() if k != "p_feats"}
    return slim, p_num


@dataclass
class V23StepRecord:
    feature: dict[str, Any]
    p_num: np.ndarray            # float32 [Lp, P_FEAT_DIM] stored in buffer!
    action: int
    plan_idx: int
    old_logp_a: float
    old_logp_p: float
    old_value: float
    phase_group: int             # 0=combat, 1=shop/pack, 2=blind_select/round_eval
    pre_max_ante_cleared: int
    post_max_ante_cleared: int
    reward: float
    terminated: bool
    won: bool
    blind_boundary: bool
    policy_version: int
    # Filled by compute_v23_gae_and_targets:
    advantage: float = 0.0
    surv_target: np.ndarray | None = None  # float32 [8]
    surv_mask: np.ndarray | None = None    # float32 [8]


def _blind_slot_offset(bod: str) -> int:
    if bod == "Small":
        return 1
    if bod == "Big":
        return 2
    if bod == "Boss":
        return 3
    return 0


class V23EnvSlot:
    """One live Balatro game inside a V2.3 synchronized rollout worker (persists across fragments!)."""

    def __init__(self, fast_scorer: Any, *, allow_lethal_bypass: bool = True) -> None:
        self.fast_scorer = fast_scorer
        self.allow_lethal_bypass = allow_lethal_bypass
        self.g: Game | None = None
        self.pending_pack: dict[str, Any] | None = None
        self.pending_meta: dict[str, Any] | None = None
        self.active = False

    def reset(self, seed_str: str, vkey: int, game_id: int) -> None:
        self.seed_str = str(seed_str)
        self.vkey = int(vkey)
        self.game_id = int(game_id)
        self.g = Game.new(BACK, STAKE, self.seed_str)
        self.tape: list[list[Any]] = []
        self.pre_boss_jokers: list[str] = []
        self.max_ante_cleared = 0
        self.blinds_beaten = 0
        self.reached_blind_idx = 0
        self.free_in_row = 0
        self.shop_steps = 0
        self.combat_steps = 0
        self.other_steps = 0
        self.combat_cons = 0
        self.skips = 0
        self.boosters = 0
        self.p_non_id = 0
        self.boss8_reached = False
        self.a4_cash: float | None = None
        self.a4_seen = False
        self.had_lethal_this_blind = False
        self.last_blind_id: tuple[int, str] | None = None
        self.missed_lethal_deaths = 0
        self.pending_pack = None
        self.pending_meta = None
        self.active = True

    def _pay_ante_reward(self, new_cleared: int) -> float:
        target = min(NUM_ANTE_MILESTONES, max(0, int(new_cleared)))
        if target <= self.max_ante_cleared:
            return 0.0
        rew = sum(ANTE_CLEAR_REWARDS[k] for k in range(self.max_ante_cleared, target))
        self.max_ante_cleared = target
        return float(rew)

    def _finish_summary(self, end_reason: str, error_msg: str | None = None) -> dict[str, Any]:
        assert self.g is not None
        won = end_reason == "won"
        if won:
            self.reached_blind_idx = 24
        self.active = False
        return {
            "game_id": self.game_id,
            "seed": self.seed_str,
            "end_reason": end_reason,
            "error": error_msg,
            "won": won,
            "ante": int(self.g.ante),
            "max_ante_cleared": int(self.max_ante_cleared),
            "blinds": int(self.blinds_beaten),
            "reached_blind_idx": int(self.reached_blind_idx),
            "boss8_reached": bool(self.boss8_reached),
            "shop_steps": int(self.shop_steps),
            "combat_steps": int(self.combat_steps),
            "other_steps": int(self.other_steps),
            "combat_cons": int(self.combat_cons),
            "skips": int(self.skips),
            "boosters": int(self.boosters),
            "p_non_id": int(self.p_non_id),
            "a4_cash": self.a4_cash,
            "missed_lethal_deaths": int(self.missed_lethal_deaths),
            "steps": len(self.tape),
            "tape": list(self.tape) if won else None,
        }

    def _exec_moves(
        self,
        moves: list[list[Any]],
        pre_phase: str,
        pre_ante: int,
        pre_bod: str,
    ) -> tuple[float, bool, bool]:
        """Execute raw moves on Jackdaw. Returns (ante_reward, blind_boundary, truncated)."""
        assert self.g is not None
        g = self.g
        for mv in moves:
            if len(self.tape) >= DEFAULT_MAX_STEPS:
                return 0.0, False, True
            if mv[0] in FREE_ACTION_KINDS:
                if self.free_in_row >= DEFAULT_MAX_FREE_MOVES:
                    return 0.0, False, True
                self.free_in_row += 1
            else:
                self.free_in_row = 0
            g.step(mv)
            self.tape.append(mv)

        post_phase = g.phase.value
        reward = 0.0
        blind_boundary = False

        if pre_phase == "blind_select" and moves and moves[-1][0] == "SkipBlind":
            self.skips += 1
            blind_boundary = True
            self.reached_blind_idx = max(
                self.reached_blind_idx, (min(8, pre_ante) - 1) * 3 + _blind_slot_offset(pre_bod)
            )
        elif pre_phase == "selecting_hand" and post_phase == "round_eval":
            self.blinds_beaten += 1
            blind_boundary = True
            self.had_lethal_this_blind = False
            self.reached_blind_idx = max(
                self.reached_blind_idx, (min(8, pre_ante) - 1) * 3 + _blind_slot_offset(pre_bod)
            )
            if pre_bod == "Boss":
                reward += self._pay_ante_reward(pre_ante)

        if is_win_state(post_phase, int(g.ante), bool(g.won)):
            reward += self._pay_ante_reward(8)
        elif post_phase == "game_over" and pre_phase == "selecting_hand" and self.had_lethal_this_blind:
            self.missed_lethal_deaths += 1

        return reward, blind_boundary, False

    def step_until_decision(self) -> tuple[dict[str, Any] | None, float, bool, dict[str, Any] | None]:
        """Advance game through any forced/auto-executed actions until next neural decision or terminal.

        Returns (stripped_feat_or_None, auto_reward, auto_blind_boundary, finished_summary_or_None).
        """
        assert self.g is not None
        g = self.g
        if self.pending_pack is not None:
            return _strip_feat(self.pending_pack), 0.0, False, None

        acc_reward = 0.0
        acc_boundary = False
        try:
            while True:
                pre_phase = g.phase.value
                if pre_phase == "game_over":
                    return None, acc_reward, acc_boundary, self._finish_summary("lost")
                if is_win_state(pre_phase, int(g.ante), bool(g.won)):
                    acc_reward += self._pay_ante_reward(8)
                    return None, acc_reward, acc_boundary, self._finish_summary("won")
                if len(self.tape) >= DEFAULT_MAX_STEPS:
                    return None, acc_reward, acc_boundary, self._finish_summary("truncated")

                pre_ante = int(g.ante)
                if pre_phase in ("round_eval", "blind_select"):
                    obs_bs = g.player_view(self.vkey)
                    bod_bs = str((obs_bs.get("game") or {}).get("blind_on_deck") or "")
                    if pre_phase == "blind_select" and bod_bs == "Boss":
                        self.pre_boss_jokers = capture_public_joker_keys(obs_bs)
                    raw_legal = raw_legal_actions(g)
                    forced, pack = build_blind_select_decision_v23(
                        obs_bs,
                        raw_legal,
                        pre_boss_jokers=self.pre_boss_jokers,
                        max_ante_cleared=self.max_ante_cleared,
                        free_in_row=self.free_in_row,
                    )
                    if forced is not None:
                        act, p_plan = forced
                        moves = p_plan.moves() + [act]
                        r, bb, tr = self._exec_moves(moves, pre_phase, pre_ante, bod_bs)
                        acc_reward += r
                        acc_boundary = acc_boundary or bb
                        if tr:
                            return None, acc_reward, acc_boundary, self._finish_summary("truncated")
                        continue
                    assert pack is not None
                    self.pending_pack = pack
                    self.pending_meta = {"pre_phase": pre_phase, "pre_ante": pre_ante, "pre_bod": bod_bs, "obs": obs_bs}
                    return _strip_feat(pack), acc_reward, acc_boundary, None

                if pre_phase == "selecting_hand":
                    obs = g.player_view(self.vkey)
                    pre_bod = str((obs.get("game") or {}).get("blind_on_deck") or "")
                    if pre_ante >= 8 and pre_bod == "Boss":
                        self.boss8_reached = True
                    cur_bid = (pre_ante, pre_bod)
                    if cur_bid != self.last_blind_id:
                        self.last_blind_id = cur_bid
                        self.had_lethal_this_blind = False
                    raw_legal = raw_legal_actions(g)
                    if not raw_legal:
                        return None, acc_reward, acc_boundary, self._finish_summary("error", "No legal hand actions")
                    forced, pack = build_combat_decision_v23(
                        obs,
                        raw_legal,
                        self.fast_scorer,
                        pre_boss_jokers=self.pre_boss_jokers,
                        max_ante_cleared=self.max_ante_cleared,
                        free_in_row=self.free_in_row,
                        allow_lethal_bypass=self.allow_lethal_bypass,
                    )
                    if forced is not None:
                        act, p_plan, h_plan = forced
                        rem = DEFAULT_MAX_FREE_MOVES - self.free_in_row
                        p_moves = p_plan.moves() if len(p_plan.swaps) <= rem else []
                        rem_after_p = rem - len(p_moves)
                        use_hp = h_plan if (h_plan is not None and len(h_plan.left) <= rem_after_p) else None
                        moves = p_moves + expand_move(act, use_hp, len(obs.get("hand") or ()), rem_after_p)
                        r, bb, tr = self._exec_moves(moves, pre_phase, pre_ante, pre_bod)
                        acc_reward += r
                        acc_boundary = acc_boundary or bb
                        if tr:
                            return None, acc_reward, acc_boundary, self._finish_summary("truncated")
                        continue
                    assert pack is not None
                    if pack.get("has_certified_lethal"):
                        self.had_lethal_this_blind = True
                    self.pending_pack = pack
                    self.pending_meta = {"pre_phase": pre_phase, "pre_ante": pre_ante, "pre_bod": pre_bod, "obs": obs}
                    return _strip_feat(pack), acc_reward, acc_boundary, None

                if pre_phase in ("shop", "pack_opening"):
                    obs = g.player_view(self.vkey)
                    if not self.a4_seen and pre_phase == "shop" and pre_ante == 4:
                        self.a4_seen = True
                        self.a4_cash = float((obs.get("game") or {}).get("dollars") or 0.0)
                    raw_legal = raw_legal_actions(g)
                    forced, pack = build_shop_decision_v23(
                        obs,
                        raw_legal,
                        pre_boss_jokers=self.pre_boss_jokers,
                        max_ante_cleared=self.max_ante_cleared,
                        free_in_row=self.free_in_row,
                    )
                    if forced is not None:
                        act, p_plan = forced
                        rem = DEFAULT_MAX_FREE_MOVES - self.free_in_row
                        p_moves = p_plan.moves() if len(p_plan.swaps) <= rem else []
                        rem_after_p = rem - len(p_moves)
                        moves = p_moves + expand_move(act, None, len(obs.get("hand") or ()), rem_after_p)
                        r, bb, tr = self._exec_moves(moves, pre_phase, pre_ante, "")
                        acc_reward += r
                        acc_boundary = acc_boundary or bb
                        if tr:
                            return None, acc_reward, acc_boundary, self._finish_summary("truncated")
                        continue
                    assert pack is not None
                    self.pending_pack = pack
                    self.pending_meta = {"pre_phase": pre_phase, "pre_ante": pre_ante, "pre_bod": "", "obs": obs}
                    return _strip_feat(pack), acc_reward, acc_boundary, None

                return None, acc_reward, acc_boundary, self._finish_summary("error", f"Unexpected phase {pre_phase!r}")
        except Exception as exc:
            return None, acc_reward, acc_boundary, self._finish_summary("error", f"{type(exc).__name__}: {exc}")

    def apply_action(self, act_idx: int, plan_idx: int) -> tuple[float, bool, int, dict[str, Any] | None]:
        """Apply chosen `(act_idx, plan_idx)` and advance through auto actions to next state or terminal.

        Returns (step_reward, blind_boundary, post_max_ante_cleared, finished_summary_or_None).
        """
        assert self.g is not None and self.pending_pack is not None and self.pending_meta is not None
        pack = self.pending_pack
        meta = self.pending_meta
        self.pending_pack = None
        self.pending_meta = None

        pre_phase = meta["pre_phase"]
        pre_ante = meta["pre_ante"]
        pre_bod = meta["pre_bod"]
        obs = meta["obs"]
        phase_tag = pack["phase"]

        chosen: list[Any] = pack["actions"][act_idx]
        p_plan: JokerPlan = pack["p_plans"][act_idx][plan_idx]
        h_plan: SwapPlan | None = pack["move_plans_by_p"].get((act_idx, plan_idx), pack["move_plans"].get(act_idx))

        if phase_tag in ("shop", "pack_opening"):
            self.shop_steps += 1
            if chosen[0] == "OpenBooster":
                self.boosters += 1
        elif phase_tag == "combat":
            self.combat_steps += 1
            if chosen[0] in ("UseConsumable", "DirectedDeath"):
                self.combat_cons += 1
        else:
            self.other_steps += 1
        if len(p_plan.swaps) > 0:
            self.p_non_id += 1

        try:
            rem = DEFAULT_MAX_FREE_MOVES - self.free_in_row
            p_moves = p_plan.moves() if len(p_plan.swaps) <= rem else []
            rem_after_p = rem - len(p_moves)
            n_hand = len(obs.get("hand") or ())
            use_hp = h_plan if (h_plan is not None and chosen[0] == "PlayHand" and len(h_plan.left) <= rem_after_p) else None
            moves = p_moves + expand_move(chosen, use_hp, n_hand, rem_after_p)

            rew, bb, trunc = self._exec_moves(moves, pre_phase, pre_ante, pre_bod)
            if trunc:
                return rew, bb, self.max_ante_cleared, self._finish_summary("truncated")
            post_phase = self.g.phase.value
            if post_phase == "game_over":
                return rew, bb, self.max_ante_cleared, self._finish_summary("lost")
            if is_win_state(post_phase, int(self.g.ante), bool(self.g.won)):
                rew += self._pay_ante_reward(8)
                return rew, bb, self.max_ante_cleared, self._finish_summary("won")
            return rew, bb, self.max_ante_cleared, None
        except Exception as exc:
            return 0.0, False, self.max_ante_cleared, self._finish_summary("error", f"{type(exc).__name__}: {exc}")


def _v23_worker_main(worker_id: int, conn: Connection, m_envs: int, allow_lethal_bypass: bool) -> None:
    try:
        torch.set_num_threads(1)
        fs = make_fast_scorer()
        slots = [V23EnvSlot(fs, allow_lethal_bypass=allow_lethal_bypass) for _ in range(m_envs)]
        conn.send(("ready", None))
    except BaseException:
        conn.send(("init_error", traceback.format_exc()))
        return

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            if cmd == "reset_all":
                # payload: list of (seed_str, vkey, game_id)
                feats = []
                dones = []
                for idx, (s_str, vk, gid) in enumerate(payload):
                    slots[idx].reset(s_str, vk, gid)
                    feat, _, _, done = slots[idx].step_until_decision()
                    while done is not None:
                        dones.append((idx, done))
                        # Rare immediate terminal; re-seed deterministically with suffix
                        slots[idx].reset(f"{s_str}_r", vk ^ 0x5A5A, gid)
                        feat, _, _, done = slots[idx].step_until_decision()
                    feats.append(feat)
                conn.send(("ready_feats", feats, dones))
            elif cmd == "step":
                # payload: (act_idxs, plan_idxs, next_seeds_pool)
                act_idxs, plan_idxs, next_seeds = payload
                seed_iter = iter(next_seeds)
                step_info = []  # (reward, blind_boundary, post_cleared, done_summary_or_None)
                next_feats = []
                for idx in range(m_envs):
                    r1, bb1, pc1, done = slots[idx].apply_action(int(act_idxs[idx]), int(plan_idxs[idx]))
                    if done is None:
                        feat, r2, bb2, done2 = slots[idx].step_until_decision()
                        r1 += r2
                        bb1 = bb1 or bb2
                        pc1 = slots[idx].max_ante_cleared
                        done = done2
                    else:
                        feat = None

                    if done is not None:
                        # Immediately reset env slot for the NEXT step t+1 so every step has a valid state
                        s_str, vk, gid = next(seed_iter)
                        slots[idx].reset(s_str, vk, gid)
                        feat, _, _, imm_done = slots[idx].step_until_decision()
                        while imm_done is not None:
                            s_str, vk, gid = next(seed_iter)
                            slots[idx].reset(s_str, vk, gid)
                            feat, _, _, imm_done = slots[idx].step_until_decision()
                    step_info.append((float(r1), bool(bb1), int(pc1), done))
                    next_feats.append(feat)
                conn.send(("stepped", step_info, next_feats))
    except EOFError:
        pass
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


def _phase_temps_tensor(
    phase_groups: list[int],
    temp_shop: float,
    temp_combat: float,
    temp_other: float,
    device: torch.device,
) -> torch.Tensor:
    vals = []
    for pg in phase_groups:
        if pg == PHASE_GROUP_COMBAT:
            vals.append(temp_combat)
        elif pg == PHASE_GROUP_SHOP:
            vals.append(temp_shop)
        else:
            vals.append(temp_other)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def compute_v23_gae_and_targets(
    env_trajs: list[list[V23StepRecord]],
    boot_v: np.ndarray,   # float32 [N_envs]
    boot_s: np.ndarray,   # float32 [N_envs, 8]
    *,
    lam_macro_in: float = 1.0,
    lam_combat_in: float = 0.95,
    lam_cross_blind: float = 0.90,
) -> list[V23StepRecord]:
    """Compute Dual Independent GAE Traces (gamma=1.0) + Soft S_k(s_T) Survival Bootstrap."""
    flat: list[V23StepRecord] = []
    for e_idx, traj in enumerate(env_trajs):
        T = len(traj)
        if T == 0:
            continue
        next_v = float(boot_v[e_idx])
        gae_macro = 0.0
        gae_combat = 0.0

        # Track future milestone outcome backwards from fragment end T
        end_boot_s = boot_s[e_idx].astype(np.float32).copy()
        end_cleared = int(traj[-1].post_max_ante_cleared)

        for t in reversed(range(T)):
            rec = traj[t]
            if rec.terminated:
                next_v = 0.0
                gae_macro = 0.0
                gae_combat = 0.0
                end_cleared = 8 if rec.won else int(rec.post_max_ante_cleared)
                end_boot_s = np.zeros(NUM_ANTE_MILESTONES, dtype=np.float32)

            delta = rec.reward + next_v - rec.old_value
            lm = lam_cross_blind if rec.blind_boundary else lam_macro_in
            lc = lam_cross_blind if rec.blind_boundary else lam_combat_in
            gae_macro = delta + lm * gae_macro
            gae_combat = delta + lc * gae_combat
            rec.advantage = float(gae_combat if rec.phase_group == PHASE_GROUP_COMBAT else gae_macro)
            next_v = rec.old_value

            # Unbiased 8-dim survival target with S_k(s_T) soft bootstrap (NOT masking!)
            y = np.zeros(NUM_ANTE_MILESTONES, dtype=np.float32)
            m = np.zeros(NUM_ANTE_MILESTONES, dtype=np.float32)
            pre_c = int(rec.pre_max_ante_cleared)
            for k in range(pre_c, NUM_ANTE_MILESTONES):
                m[k] = 1.0
                y[k] = 1.0 if k < end_cleared else float(end_boot_s[k])
            rec.surv_target = y
            rec.surv_mask = m
            flat.append(rec)
    return flat


class SyncHorizonRolloutPool:
    """Strictly synchronized fixed-horizon rollout engine (`policy_version_span == 0`)."""

    def __init__(
        self,
        workers: int,
        m_envs: int,
        device: torch.device,
        *,
        allow_lethal_bypass: bool = True,
    ) -> None:
        self.workers = int(workers)
        self.m_envs = int(m_envs)
        self.n_envs = self.workers * self.m_envs
        self.device = device
        self.allow_lethal_bypass = allow_lethal_bypass
        self._closed = False
        self._initialized = False
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        self._cur_feats: list[list[dict[str, Any]]] = []
        self._game_counter = 0
        self._spawn()

    def _spawn(self) -> None:
        ctx = mp.get_context("spawn")
        for wid in range(self.workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_v23_worker_main,
                args=(wid, c_conn, self.m_envs, self.allow_lethal_bypass),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self._conns.append(p_conn)
            self._procs.append(proc)
        for wid, conn in enumerate(self._conns):
            msg = conn.recv()
            if msg[0] != "ready":
                raise RuntimeError(f"V23 worker {wid} init failed:\n{msg[1]}")

    def _next_spec(self, seed_prefix: str, seed_cursor: int) -> tuple[str, int, int]:
        s_str = f"{seed_prefix}_{seed_cursor:07d}"
        d = hashlib.blake2b(f"v23:{s_str}".encode(), digest_size=8).digest()
        vk = int.from_bytes(d, "little")
        self._game_counter += 1
        return s_str, vk, self._game_counter

    @torch.no_grad()
    def collect_horizon(
        self,
        actor: BalatroV23Actor,
        critic: BalatroV23Critic,
        *,
        horizon: int,
        policy_version: int,
        seed_prefix: str,
        seed_cursor: int,
        temp_shop: float = 0.40,
        temp_combat: float = 0.25,
        temp_other: float = 0.25,
    ) -> tuple[list[V23StepRecord], list[dict[str, Any]], int]:
        """Collect `n_envs × horizon` transitions strictly under frozen `policy_version`."""
        actor.eval()
        critic.eval()

        completed_eps: list[dict[str, Any]] = []
        if not self._initialized:
            self._cur_feats = []
            for wid in range(self.workers):
                specs = []
                for _ in range(self.m_envs):
                    specs.append(self._next_spec(seed_prefix, seed_cursor))
                    seed_cursor += 1
                self._conns[wid].send(("reset_all", specs))
            for wid in range(self.workers):
                msg = self._conns[wid].recv()
                if msg[0] != "ready_feats":
                    raise RuntimeError(f"V23 worker {wid} reset error:\n{msg[1]}")
                self._cur_feats.append(msg[1])
                completed_eps.extend(ep for _, ep in msg[2])
            self._initialized = True

        env_trajs: list[list[V23StepRecord]] = [[] for _ in range(self.n_envs)]

        for _ in range(horizon):
            flat_feats = [self._cur_feats[w][s] for w in range(self.workers) for s in range(self.m_envs)]
            phase_groups = [PHASE_TO_GROUP.get(f["phase"], PHASE_GROUP_OTHER) for f in flat_feats]
            batch = collate_v23(flat_feats, self.device)
            temps = _phase_temps_tensor(phase_groups, temp_shop, temp_combat, temp_other, self.device)

            a_logits, cls_out, cand_emb = actor.forward_actions(batch)
            v_sc, _, _ = critic(batch)

            scaled_a = a_logits / temps.unsqueeze(-1)
            probs_a, logp_all_a, _, _ = masked_categorical_stats(scaled_a, batch["c_mask"])
            act_t = torch.multinomial(probs_a, num_samples=1).squeeze(-1)
            lp_a_t = logp_all_a.gather(1, act_t.unsqueeze(-1)).squeeze(-1)

            act_np = act_t.cpu().numpy()
            lp_a_np = lp_a_t.cpu().numpy()
            v_np = v_sc.cpu().numpy()

            # Score conditional joker plans pi(p | s, a) for chosen actions
            p_nums_chosen = [flat_feats[i]["p_feats"][int(act_np[i])] for i in range(self.n_envs)]
            max_lp = max(len(pn) for pn in p_nums_chosen)
            if max_lp > 1:
                p_num_arr = np.zeros((self.n_envs, max_lp, p_nums_chosen[0].shape[1]), dtype=np.float32)
                p_mask_arr = np.zeros((self.n_envs, max_lp), dtype=np.bool_)
                for i, pn in enumerate(p_nums_chosen):
                    p_num_arr[i, : len(pn)] = pn
                    p_mask_arr[i, : len(pn)] = True
                p_num_t = torch.as_tensor(p_num_arr, device=self.device)
                p_mask_t = torch.as_tensor(p_mask_arr, device=self.device)
                chosen_emb = cand_emb.gather(1, act_t.view(-1, 1, 1).expand(-1, 1, cand_emb.shape[-1])).squeeze(1)
                p_logits = actor.score_plans(cls_out, chosen_emb, p_num_t, p_mask_t)
                probs_p, logp_all_p, _, _ = masked_categorical_stats(p_logits / temps.unsqueeze(-1), p_mask_t)
                plan_t = torch.multinomial(probs_p, num_samples=1).squeeze(-1)
                lp_p_t = logp_all_p.gather(1, plan_t.unsqueeze(-1)).squeeze(-1)
                # Single-plan states strictly have logp_p == 0.0
                single_p = p_mask_t.sum(dim=-1) <= 1
                lp_p_t = lp_p_t.masked_fill(single_p, 0.0)
                plan_t = plan_t.masked_fill(single_p, 0)
                plan_np = plan_t.cpu().numpy()
                lp_p_np = lp_p_t.cpu().numpy()
            else:
                plan_np = np.zeros(self.n_envs, dtype=np.int64)
                lp_p_np = np.zeros(self.n_envs, dtype=np.float32)

            # Dispatch step to all workers (include extra replacement seeds in case multiple envs finish)
            for wid in range(self.workers):
                lo = wid * self.m_envs
                hi = lo + self.m_envs
                repl_seeds = []
                for _ in range(self.m_envs * 2):
                    repl_seeds.append(self._next_spec(seed_prefix, seed_cursor))
                    seed_cursor += 1
                self._conns[wid].send(("step", (act_np[lo:hi].tolist(), plan_np[lo:hi].tolist(), repl_seeds)))

            # Receive step outcomes & next states
            for wid in range(self.workers):
                msg = self._conns[wid].recv()
                if msg[0] != "stepped":
                    raise RuntimeError(f"V23 worker {wid} step error:\n{msg[1]}")
                _, step_info, next_feats = msg
                self._cur_feats[wid] = next_feats
                for s_i, (rew, bb, post_c, done_ep) in enumerate(step_info):
                    e_idx = wid * self.m_envs + s_i
                    feat = flat_feats[e_idx]
                    a_i = int(act_np[e_idx])
                    slim_feat, chosen_p_num = _strip_for_buffer(feat, a_i)
                    terminated = done_ep is not None
                    won = bool(done_ep["won"]) if done_ep is not None else False
                    if done_ep is not None:
                        completed_eps.append(done_ep)
                    env_trajs[e_idx].append(
                        V23StepRecord(
                            feature=slim_feat,
                            p_num=chosen_p_num,
                            action=a_i,
                            plan_idx=int(plan_np[e_idx]),
                            old_logp_a=float(lp_a_np[e_idx]),
                            old_logp_p=float(lp_p_np[e_idx]),
                            old_value=float(v_np[e_idx]),
                            phase_group=phase_groups[e_idx],
                            pre_max_ante_cleared=int(feat["max_ante_cleared"]),
                            post_max_ante_cleared=int(post_c),
                            reward=float(rew),
                            terminated=terminated,
                            won=won,
                            blind_boundary=bool(bb),
                            policy_version=int(policy_version),
                        )
                    )

        # Final bootstrap V(s_T) and S_k(s_T) using the SAME frozen critic version!
        final_feats = [self._cur_feats[w][s] for w in range(self.workers) for s in range(self.m_envs)]
        final_batch = collate_state_v23(final_feats, self.device)
        boot_v_t, boot_s_t, _ = critic(final_batch)
        boot_v = boot_v_t.cpu().numpy()
        boot_s = boot_s_t.cpu().numpy()

        trs = compute_v23_gae_and_targets(env_trajs, boot_v, boot_s)
        return trs, completed_eps, seed_cursor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        for c in self._conns:
            try:
                c.close()
            except Exception:
                pass
        self._conns.clear()
        self._procs.clear()


@torch.no_grad()
def run_eval_game_v23(
    seed_str: str,
    actor: BalatroV23Actor,
    fast_scorer: Any,
    *,
    device: torch.device = torch.device("cpu"),
    temp_shop: float = 0.0,
    temp_combat: float = 0.0,
    temp_other: float = 0.0,
    verify: bool = True,
    allow_lethal_bypass: bool = True,
) -> dict[str, Any]:
    """Run one deterministic or temperature-sampled evaluation game under V2.3 Actor."""
    d = hashlib.blake2b(f"v23eval:{seed_str}".encode(), digest_size=16).digest()
    rs = int.from_bytes(d[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    vk = int.from_bytes(d[8:], "little")
    random.seed(rs)
    np.random.seed(rs & 0xFFFF_FFFF)
    torch.manual_seed(rs)

    slot = V23EnvSlot(fast_scorer, allow_lethal_bypass=allow_lethal_bypass)
    slot.reset(seed_str, vk, game_id=0)
    actor.eval()

    done_ep = None
    while done_ep is None:
        feat, _, _, done_ep = slot.step_until_decision()
        if done_ep is not None:
            break
        assert feat is not None
        pg = PHASE_TO_GROUP.get(feat["phase"], PHASE_GROUP_OTHER)
        temp = temp_combat if pg == PHASE_GROUP_COMBAT else (temp_shop if pg == PHASE_GROUP_SHOP else temp_other)

        batch = collate_v23([feat], device)
        a_logits, cls_out, cand_emb = actor.forward_actions(batch)
        n_act = len(feat["c_kind"])
        if temp > 0.0:
            probs_a, _, _, _ = masked_categorical_stats(a_logits / temp, batch["c_mask"])
            act_idx = int(torch.multinomial(probs_a[0], num_samples=1).item())
        else:
            act_idx = int(a_logits[0, :n_act].argmax().item())

        p_num_arr = feat["p_feats"][act_idx]
        if len(p_num_arr) > 1:
            p_num_t = torch.as_tensor(p_num_arr, device=device).unsqueeze(0)
            p_mask_t = torch.ones((1, len(p_num_arr)), dtype=torch.bool, device=device)
            chosen_emb = cand_emb[:, act_idx, :]
            p_logits = actor.score_plans(cls_out, chosen_emb, p_num_t, p_mask_t)
            if temp > 0.0:
                probs_p, _, _, _ = masked_categorical_stats(p_logits / temp, p_mask_t)
                plan_idx = int(torch.multinomial(probs_p[0], num_samples=1).item())
            else:
                plan_idx = int(p_logits[0].argmax().item())
        else:
            plan_idx = 0

        _, _, _, done_ep = slot.apply_action(act_idx, plan_idx)

    assert slot.g is not None and done_ep is not None
    final_hash = slot.g.state_hash()
    verified = (
        verify_tape(seed_str, slot.tape, final_hash, back=BACK, stake=STAKE)
        if (verify and done_ep["end_reason"] != "error")
        else False
    )
    done_ep["final_state_hash"] = final_hash
    done_ep["verified"] = bool(verified)
    done_ep["tape"] = list(slot.tape)
    return done_ep
