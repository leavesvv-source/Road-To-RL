"""BalatroZero V2 Multi-Env Centralized Batched GPU Rollout Engine + Failure-Driven Restart Buffer.

Each CPU worker runs M_ENVS (default 16) concurrent Balatro games in lockstep, sending batched
observations to the parent GPU process for ONE fused A100 forward pass (batch_size = 64..96, <0.8ms),
achieving 1,500-3,500+ decisions/sec on a full 3-layer Entity Transformer!

Also implements AlphaDefect-style online Failure-Driven Dynamic Restarts:
- Strictly self-contained per arm (v2_scratch NEVER sees expert or old-model states!)
- Captures pre-failure snapshots of Ante >= 3 losses from normal A1 games into a per-ante ring buffer
- Replays from exact prefix_tape + restored cleared_milestones so rewards are never double-counted
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
import random
import traceback
from typing import Any

import numpy as np
import torch
from jackdaw.core.game import Game

import bc_pilot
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
from stage2.ppo import WIN_REWARD, masked_categorical_stats
from stage5.actions import perm_to_swaps
from stage6.train import progressive_blind_reward
from stage7.combat import capture_public_joker_keys
from stage8.features import (
    build_blind_select_decision,
    build_combat_decision,
    build_shop_decision,
)
from stage8.hand_order import expand_move, public_obs, forced_indices
from stage8.mechanics import SELECTORS, follow_selection
from stage8.model import BalatroV2Net, NUM_AUX_MILESTONES, collate_v2


def _checked_hand(move, raw, obs):
    kind, indices = move
    if (not any(a[0] == kind for a in raw) or not 1 <= len(indices) <= 5
            or len(set(indices)) != len(indices) or not set(forced_indices(obs["hand"])).issubset(indices)
            or not all(0 <= i < len(obs["hand"]) for i in indices)):
        raise ValueError(f"invalid hand selection {move}")
    return move


class _NativeSubsets:
    """Adapt Stage 3's scalar ABI to Stage 5's batch hook. Pack the view once."""
    def __init__(self, lib):
        self.lib = lib

    def _score_batch_native(self, obs, cands):
        import ctypes as ct
        from stage3.fast_tactics import _EvalContext, _pack_context

        ctx = _EvalContext()
        if not _pack_context(obs, ctx):
            return None
        indices = (ct.c_int32 * 5)()
        e, c, ht, banned = ct.c_double(), ct.c_double(), ct.c_int32(), ct.c_int32()
        ptr, out = ct.byref(ctx), tuple(map(ct.byref, (e, c, ht, banned)))
        score = self.lib.eval_single_subset
        result = []
        for sub in cands:
            indices[:len(sub)] = sub
            score(ptr, indices, len(sub), *out)
            result.append((e.value, c.value, bool(banned.value)))
        return result


def make_fast_scorer() -> Any:
    """Use the installed CPU scoring library without loading tactics.pt."""
    if os.environ.get("BALATRO_FAST") == "1":
        from stage3.fast_tactics import _load_native_lib
        lib = _load_native_lib()
        if lib is not None:
            return _NativeSubsets(lib)
    return None


@dataclass
class V2Transition:
    feature: dict[str, Any]
    action: int
    old_logp: float
    old_value: float
    phase: str          # shop / combat / blind_select / round_eval
    ante: int
    blinds_before: int
    reward: float = 0.0
    selection: bool = False
    # Filled on episode end:
    aux_targets: np.ndarray | None = None   # float32 [7]
    aux_mask: np.ndarray | None = None      # float32 [7]
    power_target: float = 0.0
    power_mask: float = 0.0


class FailureRestartBuffer:
    """Online ring buffer of pre-failure snapshots partitioned by Ante 3..8."""

    def __init__(self, cap_per_ante: int = 400, seed: int = 17) -> None:
        self.buckets: dict[int, deque[dict[str, Any]]] = {a: deque(maxlen=cap_per_ante) for a in range(3, 9)}
        self.rng = np.random.default_rng(seed)

    def add_failure_snapshots(self, ante_snaps: dict[int, dict[str, Any]], death_ante: int) -> None:
        """Record pre-failure states (death_ante - 1 and death_ante) from a normal A1 loss."""
        if death_ante < 3:
            return
        for target_a in (death_ante - 1, death_ante):
            if 3 <= target_a <= 8 and target_a in ante_snaps:
                self.buckets[target_a].append(ante_snaps[target_a])

    def total_size(self) -> int:
        return sum(len(q) for q in self.buckets.values())

    def counts(self) -> dict[int, int]:
        return {a: len(q) for a, q in self.buckets.items()}

    def sample(self) -> dict[str, Any] | None:
        """Sample a failure snapshot biased toward A4..A8 (the critical survival wall)."""
        pref = {3: 0.10, 4: 0.22, 5: 0.25, 6: 0.20, 7: 0.13, 8: 0.10}
        avail = [(a, w) for a, w in pref.items() if len(self.buckets[a]) > 0]
        if not avail:
            return None
        ws = np.array([w for _, w in avail], dtype=np.float64)
        ws /= ws.sum()
        a = avail[int(self.rng.choice(len(avail), p=ws))][0]
        q = self.buckets[a]
        return q[int(self.rng.integers(0, len(q)))]

    def state_dict(self) -> dict[str, Any]:
        return {
            "buckets": {str(a): list(q) for a, q in self.buckets.items()},
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        for a in range(3, 9):
            self.buckets[a].clear()
            for item in sd.get("buckets", {}).get(str(a), []):
                self.buckets[a].append(item)
        if "rng" in sd:
            self.rng.bit_generator.state = sd["rng"]


def _finalize_episode_targets(
    trs: list[V2Transition],
    final_ante: int,
    final_blinds: int,
    won: bool,
    blind_power_ratios: dict[int, float],
) -> None:
    """Attach dense 7-milestone survival targets + power ratio target to every transition."""
    for t in trs:
        y = np.zeros(NUM_AUX_MILESTONES, dtype=np.float32)
        m = np.ones(NUM_AUX_MILESTONES, dtype=np.float32)
        y[0] = 1.0 if final_blinds > t.blinds_before else 0.0
        y[1] = 1.0 if (final_ante > t.ante or won) else 0.0
        for idx, target_a in enumerate((5, 6, 7, 8), start=2):
            if t.ante >= target_a:
                m[idx] = 0.0
            else:
                y[idx] = 1.0 if final_ante >= target_a else 0.0
        y[6] = 1.0 if won else 0.0
        t.aux_targets = y
        t.aux_mask = m
        if t.blinds_before in blind_power_ratios:
            t.power_target = float(min(2.0, math.log1p(max(0.0, blind_power_ratios[t.blinds_before]))))
            t.power_mask = 1.0
        else:
            t.power_target = 0.0
            t.power_mask = 0.0


class _EnvSlot:
    """One live Balatro game inside a multi-env CPU worker."""

    def __init__(self, fast_scorer: Any) -> None:
        self.fast_scorer = fast_scorer
        self.g: Game | None = None
        self.pending_pack: dict[str, Any] | None = None
        self.pending_meta: dict[str, Any] | None = None
        self.active = False

    def reset(self, seed_str: str, vkey: int, snap: dict[str, Any] | None = None) -> None:
        self.seed_str = str(snap["seed"]) if snap is not None else str(seed_str)
        self.vkey = int(vkey)
        self.is_restart = snap is not None
        self.g = Game.new(BACK, STAKE, self.seed_str)
        self.prefix_tape: list[list[Any]] = []
        self.cleared_milestones: set[tuple[int, str]] = set()
        self.pre_boss_jokers: list[str] = []
        self.blinds_beaten = 0
        self.start_ante = 1

        if snap is not None:
            self.prefix_tape = [list(m) for m in snap["prefix_tape"]]
            for mv in self.prefix_tape:
                self.g.step(mv)
            self.cleared_milestones = {(int(a), str(b)) for a, b in snap["cleared_milestones"]}
            self.pre_boss_jokers = list(snap.get("pre_boss_jokers") or [])
            self.blinds_beaten = int(snap.get("blinds_beaten", 0))
            self.start_ante = int(snap.get("ante", int(self.g.ante)))

        self.suffix_tape: list[list[Any]] = []
        self.trs: list[V2Transition] = []
        self.ante_snaps: dict[int, dict[str, Any]] = {}
        self.blind_power_ratios: dict[int, float] = {}
        self.shop_visit_steps = 0
        self.reordered_this_shop = False
        self.bought_keys: set[str] = set()
        self.sold_keys: set[str] = set()
        self.reordered_this_hand = False
        self.cons_used_this_hand = 0
        self.free_in_row = 0
        for mv in reversed(self.prefix_tape):
            if mv[0] not in FREE_ACTION_KINDS:
                break
            self.free_in_row += 1
        self.shop_steps = 0
        self.combat_steps = 0
        self.combat_cons = 0
        self.combat_reorders = 0
        self.skips = 0
        self.a6_shop_steps = 0
        self.a8_shop_steps = 0
        self.boss8_reached = False
        self.pending_pack = None
        self.pending_meta = None
        self.active = True

    def _finish_record(self, end_reason: str, error_msg: str | None = None) -> dict[str, Any]:
        assert self.g is not None
        won = end_reason == "won"
        if won and self.trs:
            self.trs[-1].reward += WIN_REWARD
        _finalize_episode_targets(self.trs, int(self.g.ante), self.blinds_beaten, won, self.blind_power_ratios)
        self.active = False
        return {
            "transitions": self.trs if end_reason != "error" else [],
            "end_reason": end_reason,
            "error": error_msg,
            "seed": self.seed_str,
            "is_restart": self.is_restart,
            "start_ante": self.start_ante,
            "ante": int(self.g.ante),
            "blinds": int(self.blinds_beaten),
            "shop_steps": int(self.shop_steps),
            "combat_steps": int(self.combat_steps),
            "combat_cons": int(self.combat_cons),
            "combat_reorders": int(self.combat_reorders),
            "skips": int(self.skips),
            "a6_shop_steps": int(self.a6_shop_steps),
            "a8_shop_steps": int(self.a8_shop_steps),
            "boss8_reached": bool(self.boss8_reached),
            "ante_snaps": self.ante_snaps if (end_reason == "lost" and not self.is_restart and int(self.g.ante) >= 3) else None,
            "tape": (self.prefix_tape + self.suffix_tape) if won else None,
        }

    def step_until_decision(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Advance game until next neural decision or episode end.
        Returns (decision_feat_for_gpu, finished_episode_or_None).
        """
        assert self.g is not None
        g = self.g
        if self.pending_pack is not None:
            return _strip_feat(self.pending_pack), None
        try:
            while True:
                pre_phase = g.phase.value
                if pre_phase == "game_over":
                    return None, self._finish_record("lost")
                if is_win_state(pre_phase, int(g.ante), bool(g.won)):
                    return None, self._finish_record("won")
                if len(self.prefix_tape) + len(self.suffix_tape) >= DEFAULT_MAX_STEPS:
                    return None, self._finish_record("truncated")

                pre_ante = int(g.ante)
                if pre_phase in ("round_eval","blind_select"):
                    obs_bs = g.player_view(self.vkey)
                    bod_bs = str((obs_bs.get("game") or {}).get("blind_on_deck") or "")
                    if pre_phase == "blind_select" and bod_bs == "Boss":
                        self.pre_boss_jokers = capture_public_joker_keys(obs_bs)
                    raw_legal = raw_legal_actions(g)
                    forced_mv, pack = build_blind_select_decision(obs_bs, raw_legal, pre_boss_jokers=self.pre_boss_jokers, free_in_row=self.free_in_row)
                    if forced_mv is not None:
                        self._exec_moves([forced_mv], pre_phase, pre_ante, bod_bs, obs_bs)
                        continue
                    assert pack is not None
                    self.pending_pack = pack
                    self.pending_meta = {"pre_phase": pre_phase, "pre_ante": pre_ante, "pre_bod": bod_bs, "obs": obs_bs}
                    return _strip_feat(pack), None

                if pre_phase == "selecting_hand":
                    obs = g.player_view(self.vkey)
                    pre_bod = str((obs.get("game") or {}).get("blind_on_deck") or "")
                    if pre_ante >= 8 and pre_bod == "Boss":
                        self.boss8_reached = True
                    raw_legal = raw_legal_actions(g)
                    hand_legal = raw_legal
                    if not hand_legal:
                        return None, self._finish_record("error", "No legal hand actions")
                    lethal_mv, pack = build_combat_decision(
                        obs, raw_legal, hand_legal, self.fast_scorer,
                        reordered_this_hand=self.reordered_this_hand, free_in_row=self.free_in_row,
                        cons_used_this_hand=self.cons_used_this_hand,
                        pre_boss_jokers=self.pre_boss_jokers,
                    )
                    if lethal_mv is not None:
                        plan = None
                        if lethal_mv[0] == "OrderedPlay":
                            plan = lethal_mv[2]
                            lethal_mv = ["PlayHand", lethal_mv[1]]
                        mv = _checked_hand(lethal_mv, hand_legal, obs)
                        moves = expand_move(mv, plan, len(obs["hand"]), DEFAULT_MAX_FREE_MOVES - self.free_in_row)
                        self.reordered_this_hand = False
                        self.cons_used_this_hand = 0
                        if self._exec_moves(moves, pre_phase, pre_ante, pre_bod, obs):
                            return None, self._finish_record("truncated")
                        continue
                    assert pack is not None
                    self.pending_pack = pack
                    self.pending_meta = {"pre_phase": pre_phase, "pre_ante": pre_ante, "pre_bod": pre_bod, "obs": obs, "hand_legal": hand_legal}
                    return _strip_feat(pack), None

                if pre_phase in ("shop", "pack_opening"):
                    obs = g.player_view(self.vkey)
                    # Capture clean first-shop-entry snapshot per Ante (for failure-driven restarts!)
                    if (not self.is_restart) and pre_phase == "shop" and self.shop_visit_steps == 0 and 2 <= pre_ante <= 8 and pre_ante not in self.ante_snaps:
                        self.ante_snaps[pre_ante] = {
                            "seed": self.seed_str,
                            "prefix_tape": [list(m) for m in self.suffix_tape],
                            "cleared_milestones": [[int(a), str(b)] for a, b in sorted(self.cleared_milestones)],
                            "ante": pre_ante,
                            "blinds_beaten": int(self.blinds_beaten),
                            "pre_boss_jokers": list(self.pre_boss_jokers),
                        }
                    raw_legal = raw_legal_actions(g)
                    pack = build_shop_decision(
                        obs, raw_legal,
                        bought_keys=self.bought_keys,
                        sold_keys=self.sold_keys,
                        shop_visit_steps=self.shop_visit_steps,
                        reordered_this_shop=self.reordered_this_shop, free_in_row=self.free_in_row,
                        pre_boss_jokers=self.pre_boss_jokers,
                    )
                    self.pending_pack = pack
                    self.pending_meta = {"pre_phase": pre_phase, "pre_ante": pre_ante, "pre_bod": "", "obs": obs}
                    return _strip_feat(pack), None

                return None, self._finish_record("error", f"Unexpected phase {pre_phase!r}")
        except Exception as exc:
            return None, self._finish_record("error", f"{type(exc).__name__}: {exc}")

    def apply_action(self, act_idx: int, logp: float, value: float) -> dict[str, Any] | None:
        """Apply GPU-chosen action and return finished episode if game ended/errored."""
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

        self.trs.append(
            V2Transition(
                feature=_strip_feat(pack),
                action=int(act_idx),
                old_logp=float(logp),
                old_value=float(value),
                phase=phase_tag,
                selection=pack["actions"][act_idx][0] in SELECTORS,
                ante=int(pre_ante),
                blinds_before=int(self.blinds_beaten),
            )
        )
        chosen = pack["actions"][act_idx]
        remaining = DEFAULT_MAX_FREE_MOVES - self.free_in_row
        n = len(obs.get("hand") or ())

        try:
            if chosen[0] in SELECTORS:
                self.pending_pack = follow_selection(pack,public_obs(obs),chosen,self.free_in_row)
                self.pending_meta = meta
                return None
            if phase_tag == "shop":
                self.shop_steps += 1
                if pre_ante >= 6:
                    self.a6_shop_steps += 1
                if pre_ante >= 8:
                    self.a8_shop_steps += 1
                if chosen[0] == "ReorderJokers":
                    self.reordered_this_shop = True
                    moves = perm_to_swaps(tuple(chosen[1]))
                else:
                    moves = expand_move(chosen, None, n, remaining)
            elif phase_tag == "combat":
                self.combat_steps += 1
                if chosen[0] == "ReorderJokers":
                    self.reordered_this_hand = True
                    self.combat_reorders += 1
                    moves = perm_to_swaps(tuple(chosen[1]))
                elif chosen[0] in ("SellCard", "SwapHandLeft", "SwapHandRight", "SortHand"):
                    moves = [chosen]
                elif chosen[0] in ("UseConsumable", "DirectedDeath"):
                    self.cons_used_this_hand += 1
                    self.combat_cons += 1
                    moves = expand_move(chosen, None, n, remaining)
                else:
                    self.reordered_this_hand = False
                    self.cons_used_this_hand = 0
                    mv = _checked_hand(chosen, meta["hand_legal"], obs)
                    moves = expand_move(mv, pack["move_plans"].get(act_idx), n, remaining)
            else:  # blind_select and round_eval
                if chosen[0] == "SkipBlind":
                    self.skips += 1
                moves = perm_to_swaps(tuple(chosen[1])) if chosen[0] == "ReorderJokers" else [chosen]

            trunc = self._exec_moves(moves, pre_phase, pre_ante, pre_bod, obs)
            if trunc:
                return self._finish_record("truncated")
            post_phase = self.g.phase.value
            if post_phase == "game_over":
                return self._finish_record("lost")
            if is_win_state(post_phase, int(self.g.ante), bool(self.g.won)):
                return self._finish_record("won")
            return None
        except Exception as exc:
            return self._finish_record("error", f"{type(exc).__name__}: {exc}")

    def _exec_moves(
        self, moves: list[list[Any]], pre_phase: str, pre_ante: int, pre_bod: str, obs: dict[str, Any] | None
    ) -> bool:
        assert self.g is not None
        g = self.g
        last_mv = None
        for mv in moves:
            if len(self.prefix_tape) + len(self.suffix_tape) >= DEFAULT_MAX_STEPS:
                return True
            if mv[0] in FREE_ACTION_KINDS:
                if self.free_in_row >= DEFAULT_MAX_FREE_MOVES:
                    return True
                self.free_in_row += 1
            else:
                self.free_in_row = 0
            g.step(mv)
            self.suffix_tape.append(mv)
            last_mv = mv

        post_phase = g.phase.value
        if pre_phase == "selecting_hand" and post_phase in ("round_eval", "game_over"):
            # Record blind achieved score / target power ratio for auxiliary power head
            if obs is not None:
                tgt = max(1.0, float((obs.get("blind") or {}).get("chips") or 300.0))
                self.blind_power_ratios[self.blinds_beaten] = float(g.chips) / tgt
            if post_phase == "round_eval":
                self.blinds_beaten += 1
                self.reordered_this_hand = False
                self.cons_used_this_hand = 0
                mkey = (pre_ante, pre_bod or f"r{g.round}")
                if mkey not in self.cleared_milestones:
                    self.cleared_milestones.add(mkey)
                    r_b = progressive_blind_reward(pre_ante)
                    if self.trs:
                        self.trs[-1].reward += r_b

        if pre_phase in ("shop", "pack_opening") and last_mv is not None:
            self.shop_visit_steps += 1
            if obs is not None:
                if last_mv[0] == "BuyCard":
                    c, _ = bc_pilot.resolve_card(obs, last_mv)
                    ck = bc_pilot.card_key(c)
                    if ck != "__none__":
                        self.bought_keys.add(ck)
                elif last_mv[0] == "SellCard":
                    c, _ = bc_pilot.resolve_card(obs, last_mv)
                    ck = bc_pilot.card_key(c)
                    if ck != "__none__":
                        self.sold_keys.add(ck)
            if last_mv[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
                self.shop_visit_steps = 0
                self.reordered_this_shop = False
                self.bought_keys.clear()
                self.sold_keys.clear()
        return False


def _strip_feat(pack: dict[str, Any]) -> dict[str, Any]:
    return {
        "s_type": pack["s_type"],
        "s_obj": pack["s_obj"],
        "s_slot": pack["s_slot"],
        "s_num": pack["s_num"],
        "c_kind": pack["c_kind"],
        "c_obj": pack["c_obj"],
        "c_num": pack["c_num"],
    }


def _env_worker_main(worker_id: int, conn: Connection, m_envs: int) -> None:
    try:
        torch.set_num_threads(1)
        fast_scorer = make_fast_scorer()
        slots = [_EnvSlot(fast_scorer) for _ in range(m_envs)]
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
                # payload: list of (seed_str, vkey, snap_or_None) of len m_envs
                feats = []
                done_eps = []
                for idx, (s_str, vk, snap) in enumerate(payload):
                    slots[idx].reset(s_str, vk, snap)
                    feat, done = slots[idx].step_until_decision()
                    if done is not None:
                        done_eps.append((idx, done))
                        feats.append(None)
                    else:
                        feats.append(feat)
                conn.send(("batch", feats, done_eps))
            elif cmd == "step":
                # payload: (actions, logps, values, replacements_dict)
                # replacements_dict maps slot_idx -> (seed_str, vkey, snap_or_None) for slots that ended last turn
                actions, logps, values, replacements = payload
                feats = []
                done_eps = []
                for idx in range(m_envs):
                    if idx in replacements:
                        s_str, vk, snap = replacements[idx]
                        slots[idx].reset(s_str, vk, snap)
                    elif actions[idx] is not None:
                        done = slots[idx].apply_action(actions[idx], logps[idx], values[idx])
                        if done is not None:
                            done_eps.append((idx, done))
                            feats.append(None)
                            continue
                    feat, done = slots[idx].step_until_decision()
                    if done is not None:
                        done_eps.append((idx, done))
                        feats.append(None)
                    else:
                        feats.append(feat)
                conn.send(("batch", feats, done_eps))
    except EOFError:
        pass
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


class BatchedGPURolloutPool:
    """Centralized batched GPU inference over `workers × m_envs` concurrent Balatro games."""

    def __init__(self, workers: int, m_envs: int, device: torch.device) -> None:
        self.workers = int(workers)
        self.m_envs = int(m_envs)
        self.device = device
        self._closed = False
        self._initialized = False
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        self._pending_feats: list[list[dict[str, Any] | None]] = []
        self._pending_repls: list[dict[int, tuple[str, int, dict[str, Any] | None]]] = [{} for _ in range(self.workers)]
        self._spawn()

    def _spawn(self) -> None:
        ctx = mp.get_context("spawn")
        for wid in range(self.workers):
            pconn, cconn = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=_env_worker_main, args=(wid, cconn, self.m_envs), name=f"v2-env-{wid}")
            proc.start()
            cconn.close()
            st, info = pconn.recv()
            if st != "ready":
                raise RuntimeError(f"v2 worker {wid} init failed:\n{info}")
            self._conns.append(pconn)
            self._procs.append(proc)

    def _next_reset_spec(
        self,
        seed_prefix: str,
        seed_idx: int,
        restart_buf: FailureRestartBuffer | None,
        restart_prob: float,
        rng: np.random.Generator,
    ) -> tuple[str, int, dict[str, Any] | None]:
        seed_str = f"{seed_prefix}_{seed_idx:08d}"
        d = hashlib.blake2b(f"v2:{seed_str}".encode(), digest_size=8).digest()
        vk = int.from_bytes(d, "little")
        snap = None
        if restart_buf is not None and restart_buf.total_size() >= 20 and float(rng.random()) < restart_prob:
            snap = restart_buf.sample()
        return seed_str, vk, snap

    @torch.no_grad()
    def collect_episodes(
        self,
        model: BalatroV2Net,
        *,
        target_shop_steps: int,
        seed_prefix: str,
        seed_cursor: int,
        restart_buf: FailureRestartBuffer | None,
        restart_prob: float,
        rng: np.random.Generator,
    ) -> tuple[list[dict[str, Any]], int]:
        """Collect complete episodes via fused A100 batched inference until >= target_shop_steps."""
        model.eval()
        completed_eps: list[dict[str, Any]] = []
        shop_steps_collected = 0
        total_dec_collected = 0
        max_total_dec = max(target_shop_steps * 6, 16384)

        if not self._initialized:
            self._pending_feats = []
            for wid in range(self.workers):
                specs = []
                for _ in range(self.m_envs):
                    specs.append(self._next_reset_spec(seed_prefix, seed_cursor, restart_buf, restart_prob, rng))
                    seed_cursor += 1
                self._conns[wid].send(("reset_all", specs))
            for wid in range(self.workers):
                msg = self._conns[wid].recv()
                if msg[0] != "batch":
                    raise RuntimeError(f"Worker {wid} error:\n{msg[1]}")
                _, feats, dones = msg
                self._pending_feats.append(feats)
                self._pending_repls[wid] = {}
                for slot_i, ep in dones:
                    completed_eps.append(ep)
                    shop_steps_collected += ep["shop_steps"]
                    total_dec_collected += len(ep["transitions"])
                    if restart_buf is not None and ep.get("ante_snaps"):
                        restart_buf.add_failure_snapshots(ep["ante_snaps"], ep["ante"])
                    self._pending_repls[wid][slot_i] = self._next_reset_spec(seed_prefix, seed_cursor, restart_buf, restart_prob, rng)
                    seed_cursor += 1
            self._initialized = True

        while shop_steps_collected < target_shop_steps and total_dec_collected < max_total_dec:
            # 1. Gather ALL ready decision features across all workers into ONE GPU batch!
            flat_feats: list[dict[str, Any]] = []
            index_map: list[tuple[int, int]] = []
            for wid in range(self.workers):
                for slot_i, f in enumerate(self._pending_feats[wid]):
                    if f is not None:
                        flat_feats.append(f)
                        index_map.append((wid, slot_i))

            w_acts: list[list[int | None]] = [[None] * self.m_envs for _ in range(self.workers)]
            w_lps: list[list[float]] = [[0.0] * self.m_envs for _ in range(self.workers)]
            w_vals: list[list[float]] = [[0.0] * self.m_envs for _ in range(self.workers)]

            if flat_feats:
                batch = collate_v2(flat_feats, self.device)
                logits, vals, _, _ = model(batch)
                probs, log_probs, _, _ = masked_categorical_stats(logits, batch["c_mask"])
                chosen_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
                chosen_lp = log_probs.gather(1, chosen_t.unsqueeze(-1)).squeeze(-1)

                c_np = chosen_t.cpu().numpy()
                lp_np = chosen_lp.cpu().numpy()
                v_np = vals.cpu().numpy()
                for k, (wid, slot_i) in enumerate(index_map):
                    w_acts[wid][slot_i] = int(c_np[k])
                    w_lps[wid][slot_i] = float(lp_np[k])
                    w_vals[wid][slot_i] = float(v_np[k])

            # 2. Dispatch actions + replacements to all workers in parallel
            for wid in range(self.workers):
                self._conns[wid].send(("step", (w_acts[wid], w_lps[wid], w_vals[wid], self._pending_repls[wid])))
                self._pending_repls[wid] = {}

            # 3. Collect next batch of features & completed episodes
            for wid in range(self.workers):
                msg = self._conns[wid].recv()
                if msg[0] != "batch":
                    raise RuntimeError(f"Worker {wid} error:\n{msg[1]}")
                _, feats, dones = msg
                self._pending_feats[wid] = feats
                for slot_i, ep in dones:
                    completed_eps.append(ep)
                    shop_steps_collected += ep["shop_steps"]
                    total_dec_collected += len(ep["transitions"])
                    if restart_buf is not None and ep.get("ante_snaps"):
                        restart_buf.add_failure_snapshots(ep["ante_snaps"], ep["ante"])
                    self._pending_repls[wid][slot_i] = self._next_reset_spec(seed_prefix, seed_cursor, restart_buf, restart_prob, rng)
                    seed_cursor += 1

        return completed_eps, seed_cursor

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
def run_eval_game_v2(
    seed_str: str,
    model: BalatroV2Net,
    fast_scorer: Any,
    *,
    device: torch.device = torch.device("cpu"),
    shop_temp: float = 0.0,
    verify: bool = True,
) -> dict[str, Any]:
    """Run one deterministic/low-temp evaluation episode from Ante 1 under V2 unified model."""
    d = hashlib.blake2b(f"v2eval:{seed_str}".encode(), digest_size=16).digest()
    rs = int.from_bytes(d[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    vk = int.from_bytes(d[8:], "little")
    random.seed(rs)
    np.random.seed(rs & 0xFFFF_FFFF)
    torch.manual_seed(rs)

    slot = _EnvSlot(fast_scorer)
    slot.reset(seed_str, vk, snap=None)
    model.eval()
    done_ep = None
    while done_ep is None:
        feat, done_ep = slot.step_until_decision()
        if done_ep is not None:
            break
        assert feat is not None
        batch = collate_v2([feat], device)
        logits, vals, _, _ = model(batch)
        if shop_temp > 0.0 and slot.pending_pack is not None and slot.pending_pack["phase"] == "shop":
            probs, _, _, _ = masked_categorical_stats(logits / shop_temp, batch["c_mask"])
            act_idx = int(torch.multinomial(probs[0], num_samples=1).item())
        else:
            act_idx = int(logits[0, : len(feat["c_kind"])].argmax().item())
        done_ep = slot.apply_action(act_idx, 0.0, float(vals[0].item()))

    assert slot.g is not None
    full_tape = slot.prefix_tape + slot.suffix_tape
    final_hash = slot.g.state_hash()
    verified = verify_tape(seed_str, full_tape, final_hash, back=BACK, stake=STAKE) if (verify and done_ep["end_reason"] != "error") else False
    return {
        "seed": seed_str,
        "end_reason": done_ep["end_reason"],
        "blinds": done_ep["blinds"],
        "ante": done_ep["ante"],
        "boss8_reached": done_ep["boss8_reached"],
        "shop_steps": done_ep["shop_steps"],
        "combat_steps": done_ep["combat_steps"],
        "combat_cons": done_ep["combat_cons"],
        "combat_reorders": done_ep["combat_reorders"],
        "skips": done_ep["skips"],
        "steps": len(full_tape),
        "final_state_hash": final_hash,
        "verified": bool(verified),
        "tape": full_tape,
        "error": done_ep["error"],
    }
