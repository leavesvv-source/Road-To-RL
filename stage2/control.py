"""Safe full-game controller and BC shop policy for BalatroZero Blue Deck Gold Stake (blue-8)."""
from __future__ import annotations

from dataclasses import astuple
import importlib.metadata
from itertools import combinations
import json
from pathlib import Path
import secrets
import sys
import time
from typing import Any
import uuid

import torch
from jackdaw.core.game import Game

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import bc_pilot

try:
    from jackdaw.env.action_space import ACTION_VERSION as _ACTION_VERSION
except Exception:
    _ACTION_VERSION = 3

TRACK = "blue-8"
BACK = "b_blue"
STAKE = 8
TAPE_FORMAT = "jackdaw-arena.tape/1"
DEFAULT_BC_CHECKPOINT = Path("results/pilot17/bc_pilot_seed17_best.pt")
DEFAULT_MAX_STEPS = 2000
DEFAULT_MAX_FREE_MOVES = 10
DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT = 50

FREE_ACTION_KINDS = frozenset(
    {
        "SortHand",
        "SwapHandLeft",
        "SwapHandRight",
        "SwapJokersLeft",
        "SwapJokersRight",
    }
)

try:
    ENGINE_VERSION = importlib.metadata.version("jackdaw")
except Exception:
    ENGINE_VERSION = "1.3.0"


def raw_legal_actions(g: Game) -> list[list[Any]]:
    """Return raw legal tape-style actions via JSON roundtrip of dataclasses.astuple."""
    raw = [[type(a).__name__, *astuple(a)] for a in g.legal_actions()]
    return json.loads(json.dumps(raw, separators=(",", ":")))


def visible_joker_keys(obs: dict[str, Any]) -> list[str]:
    """Extract visible owned joker keys strictly from public player_view obs."""
    keys: list[str] = []
    for card in obs.get("jokers") or []:
        if not isinstance(card, dict):
            continue
        if card.get("face_down"):
            keys.append("__face_down__")
        else:
            keys.append(str(card.get("key") or "__unknown__"))
    return keys


def _forced_hand_index(obs: dict[str, Any]) -> int | None:
    """Detect Cerulean Bell's publicly highlighted forced card from player_view."""
    for i, card in enumerate(obs.get("hand") or []):
        if not isinstance(card, dict):
            continue
        if card.get("forced") or (card.get("ability") or {}).get("forced_selection"):
            return i
    return None


def enumerate_hand_legal(obs: dict[str, Any], raw_legal: list[list[Any]]) -> list[list[Any]]:
    """Expand placeholder PlayHand/Discard actions into concrete 0-based index sets."""
    hand = obs.get("hand") or []
    n = len(hand)
    if n == 0:
        return []
    kinds_present = {a[0] for a in raw_legal if a}
    forced = _forced_hand_index(obs)
    max_k = min(5, n)

    if forced is None:
        index_sets = [
            list(comb)
            for k in range(1, max_k + 1)
            for comb in combinations(range(n), k)
        ]
    else:
        others = [i for i in range(n) if i != forced]
        index_sets = [
            sorted((*comb, forced))
            for k in range(1, max_k + 1)
            for comb in combinations(others, k - 1)
        ]

    out: list[list[Any]] = []
    if "PlayHand" in kinds_present:
        out.extend(["PlayHand", idxs] for idxs in index_sets)
    if "Discard" in kinds_present:
        out.extend(["Discard", idxs] for idxs in index_sets)
    return out


def _validate_hand_move(move: Any, hand_legal: list[list[Any]]) -> list[Any]:
    """Validate that tactics returned a legal PlayHand or Discard tape move."""
    if not isinstance(move, (list, tuple)) or len(move) != 2:
        raise ValueError(f"Tactics move must be [kind, indices], got {move!r}")
    kind, raw_idxs = move[0], move[1]
    if kind not in ("PlayHand", "Discard"):
        raise ValueError(f"Tactics move kind must be PlayHand or Discard, got {kind!r}")
    if not isinstance(raw_idxs, (list, tuple)) or not raw_idxs:
        raise ValueError(f"Tactics move indices must be non-empty list, got {raw_idxs!r}")
    if any(isinstance(i, bool) or not isinstance(i, int) for i in raw_idxs):
        raise ValueError(f"Tactics move indices must be ints, got {raw_idxs!r}")
    idxs = [int(i) for i in raw_idxs]
    if len(set(idxs)) != len(idxs):
        raise ValueError(f"Tactics move has duplicate indices: {idxs!r}")
    target = (kind, tuple(sorted(idxs)))
    valid_keys = {(a[0], tuple(a[1])) for a in hand_legal}
    if target not in valid_keys:
        raise ValueError(f"Tactics move {move!r} is not in legal hand actions")
    return [kind, idxs]


def filter_shop_legal(
    obs: dict[str, Any],
    raw_legal: list[list[Any]],
    bought_keys: set[str],
    sold_keys: set[str],
    shop_visit_steps: int,
    max_shop_actions_per_visit: int = DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
) -> list[list[Any]]:
    """Filter raw shop/pack_opening actions to block free/rearrange and sell-rebuy loops."""
    phase = obs.get("phase")
    if shop_visit_steps >= max_shop_actions_per_visit:
        exit_kind = "NextRound" if phase == "shop" else "SkipPack"
        exits = [a for a in raw_legal if a and a[0] == exit_kind]
        if exits:
            return exits

    non_free = [a for a in raw_legal if a and a[0] not in FREE_ACTION_KINDS]
    filtered: list[list[Any]] = []
    for act in non_free:
        kind = act[0]
        if kind == "SellCard" and len(act) >= 3:
            card, _ = bc_pilot.resolve_card(obs, act)
            ck = bc_pilot.card_key(card)
            if ck != "__none__" and ck in bought_keys:
                continue
        elif kind in ("BuyCard", "BuyAndUse") and len(act) >= 2:
            card, _ = bc_pilot.resolve_card(obs, act)
            ck = bc_pilot.card_key(card)
            if ck != "__none__" and ck in sold_keys:
                continue
        filtered.append(act)

    if filtered:
        return filtered
    if non_free:
        return non_free
    return raw_legal


def feature_row(
    obs: dict[str, Any], allowed: list[list[Any]]
) -> tuple[tuple[Any, ...], list[int]]:
    """Featurize (obs, allowed) via bc_pilot with dummy label=0 and return dedup->raw map."""
    if not allowed:
        raise ValueError("allowed must be a non-empty list of raw legal actions")
    phase = obs.get("phase")
    row = {
        "phase": phase,
        "observation": obs,
        "legal": allowed,
        "label": 0,
    }
    feat_tuple, _dropped = bc_pilot.featurize(row)
    seen: set[tuple[Any, ...]] = set()
    raw_index_list: list[int] = []
    for raw_idx, act in enumerate(allowed):
        key = bc_pilot.canon_action(act)
        if key not in seen:
            seen.add(key)
            raw_index_list.append(raw_idx)
    if len(raw_index_list) != len(feat_tuple[4]):
        raise RuntimeError(
            f"Dedup length mismatch: raw_index_list={len(raw_index_list)} vs feat={len(feat_tuple[4])}"
        )
    return feat_tuple, raw_index_list


class BCShop:
    """CPU behavior-cloning shop/pack policy loaded from bc_pilot checkpoint."""

    def __init__(self, checkpoint: str | Path = DEFAULT_BC_CHECKPOINT) -> None:
        torch.set_num_threads(1)
        self.checkpoint = Path(checkpoint)
        self.device = torch.device("cpu")
        self.model = bc_pilot.CandidateScorer().to(self.device)
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def score(self, obs: dict[str, Any], allowed: list[list[Any]]) -> tuple[torch.Tensor, list[int]]:
        feat, raw_indices = feature_row(obs, allowed)
        *inp, _y = bc_pilot.collate([feat], self.device)
        logits = self.model(*inp)[0, : len(raw_indices)]
        return logits, raw_indices

    @torch.no_grad()
    def choose(self, obs: dict[str, Any], allowed: list[list[Any]]) -> int:
        if not allowed:
            raise ValueError("BCShop.choose received empty allowed list")
        logits, raw_indices = self.score(obs, allowed)
        best_dedup = int(logits.argmax().item())
        return int(raw_indices[best_dedup])


def verify_tape(
    seed: str,
    tape: list[list[Any]],
    expected_hash: str,
    *,
    back: str = BACK,
    stake: int = STAKE,
) -> bool:
    """Replay tape from scratch on a fresh Game and verify exact final_state_hash."""
    if not expected_hash:
        return False
    try:
        g = Game.new(back, stake, str(seed))
        for move in tape:
            g.step(move)
        return g.state_hash() == expected_hash
    except Exception:
        return False


def is_win_state(phase: str, ante: int, g_won: bool) -> bool:
    """True strictly after defeating Ante 8 Boss; game_over is ALWAYS a loss."""
    if phase == "game_over":
        return False
    return phase == "round_eval" and ante >= 9 and bool(g_won)


def run_game(
    seed: str,
    tactics: Any,
    shop: Any,
    *,
    run_id: str | None = None,
    view_key: int | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_free_moves: int = DEFAULT_MAX_FREE_MOVES,
    max_shop_actions_per_visit: int = DEFAULT_MAX_SHOP_ACTIONS_PER_VISIT,
    verify: bool = True,
) -> dict[str, Any]:
    """Run one complete Blue Deck Gold Stake (blue-8) episode using public observations only."""
    t0 = time.perf_counter()
    seed_str = str(seed)
    rid = str(run_id) if run_id is not None else str(uuid.uuid4())
    vkey = secrets.randbits(64) if view_key is None else int(view_key)

    has_on_step = callable(getattr(shop, "on_step", None))
    has_finish = callable(getattr(shop, "finish", None))

    g = Game.new(BACK, STAKE, seed_str)
    tape: list[list[Any]] = []
    attempted: list[Any] | None = None
    end_reason = "truncated"
    error_msg: str | None = None

    blinds_beaten = 0
    first_shop = False
    shop_decisions = 0
    pack_decisions = 0
    play_count = 0
    discard_count = 0
    free_actions = 0
    free_in_row = 0

    shop_visit_steps = 0
    bought_keys: set[str] = set()
    sold_keys: set[str] = set()
    cached_obs: dict[str, Any] | None = None

    try:
        while True:
            pre_phase = g.phase.value
            if pre_phase == "game_over":
                end_reason = "lost"
                break
            if is_win_state(pre_phase, int(g.ante), bool(g.won)):
                end_reason = "won"
                break
            if len(tape) >= max_steps:
                end_reason = "truncated"
                break

            obs_for_step: dict[str, Any] | None = None
            if pre_phase == "blind_select":
                move: list[Any] = ["SelectBlind"]
            elif pre_phase == "round_eval":
                move = ["CashOut"]
            elif pre_phase == "selecting_hand":
                obs_for_step = cached_obs if cached_obs is not None else g.player_view(vkey)
                raw_legal = raw_legal_actions(g)
                hand_legal = enumerate_hand_legal(obs_for_step, raw_legal)
                if not hand_legal:
                    raise RuntimeError("No PlayHand or Discard actions legal in selecting_hand")
                chosen = tactics.choose(obs_for_step, hand_legal)
                move = _validate_hand_move(chosen, hand_legal)
            elif pre_phase in ("shop", "pack_opening"):
                if pre_phase == "shop":
                    first_shop = True
                obs_for_step = cached_obs if cached_obs is not None else g.player_view(vkey)
                raw_legal = raw_legal_actions(g)
                allowed = filter_shop_legal(
                    obs_for_step,
                    raw_legal,
                    bought_keys,
                    sold_keys,
                    shop_visit_steps,
                    max_shop_actions_per_visit=max_shop_actions_per_visit,
                )
                idx = shop.choose(obs_for_step, allowed)
                if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(allowed)):
                    raise ValueError(f"shop.choose returned invalid index {idx!r} for len(allowed)={len(allowed)}")
                move = allowed[idx]
            else:
                raise RuntimeError(f"Unexpected game phase: {pre_phase!r}")

            if move[0] in FREE_ACTION_KINDS:
                if free_in_row >= max_free_moves:
                    end_reason = "truncated"
                    break
                free_in_row += 1
                free_actions += 1
            else:
                free_in_row = 0

            attempted = move
            g.step(move)
            tape.append(move)
            attempted = None
            cached_obs = None

            post_phase = g.phase.value
            post_ante = int(g.ante)

            if pre_phase == "selecting_hand" and post_phase == "round_eval":
                blinds_beaten += 1
            if move[0] == "PlayHand":
                play_count += 1
            elif move[0] == "Discard":
                discard_count += 1

            if pre_phase == "shop":
                shop_decisions += 1
            elif pre_phase == "pack_opening":
                pack_decisions += 1

            if pre_phase in ("shop", "pack_opening"):
                shop_visit_steps += 1
                if obs_for_step is not None:
                    if move[0] == "BuyCard":
                        card, _ = bc_pilot.resolve_card(obs_for_step, move)
                        ck = bc_pilot.card_key(card)
                        if ck != "__none__":
                            bought_keys.add(ck)
                    elif move[0] == "SellCard":
                        card, _ = bc_pilot.resolve_card(obs_for_step, move)
                        ck = bc_pilot.card_key(card)
                        if ck != "__none__":
                            sold_keys.add(ck)
                if move[0] == "NextRound" or post_phase not in ("shop", "pack_opening"):
                    shop_visit_steps = 0
                    bought_keys.clear()
                    sold_keys.clear()

            if has_on_step:
                if move[0] == "SelectBlind":
                    post_obs = g.player_view(vkey)
                    jkeys = visible_joker_keys(post_obs)
                    cached_obs = post_obs
                else:
                    jkeys = []
                shop.on_step(move, pre_phase, post_phase, post_ante, jkeys)

            if post_phase == "game_over":
                end_reason = "lost"
                break
            if is_win_state(post_phase, post_ante, bool(g.won)):
                end_reason = "won"
                break
    except Exception as exc:
        end_reason = "error"
        error_msg = f"{type(exc).__name__}: {exc}"

    if has_finish:
        try:
            shop.finish(end_reason)
        except Exception as exc:
            finish_err = f"shop.finish {type(exc).__name__}: {exc}"
            if error_msg is None:
                end_reason = "error"
                error_msg = finish_err
            else:
                error_msg = f"{error_msg} | {finish_err}"

    final_hash = g.state_hash()
    verified = (
        verify_tape(seed_str, tape, final_hash, back=BACK, stake=STAKE)
        if (verify and end_reason != "error")
        else False
    )

    return {
        "format": TAPE_FORMAT,
        "id": rid,
        "engine_version": ENGINE_VERSION,
        "action_version": int(_ACTION_VERSION),
        "track": TRACK,
        "back": BACK,
        "stake": STAKE,
        "seed": seed_str,
        "max_steps": int(max_steps),
        "end_on_win": True,
        "max_free_moves": int(max_free_moves),
        "tape": tape,
        "attempted": attempted,
        "final_state_hash": final_hash,
        "verified": bool(verified),
        "end_reason": end_reason,
        "blinds": int(blinds_beaten),
        "ante": int(g.ante),
        "round": int(g.round),
        "steps": len(tape),
        "first_shop": bool(first_shop),
        "shop_decisions": int(shop_decisions),
        "pack_decisions": int(pack_decisions),
        "play_count": int(play_count),
        "discard_count": int(discard_count),
        "free_actions": int(free_actions),
        "final_phase": g.phase.value,
        "g_won": bool(g.won),
        "error": error_msg,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
