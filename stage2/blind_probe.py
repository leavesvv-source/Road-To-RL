#!/usr/bin/env python3
"""Single-blind survival probe for the frozen Stage 2 play/discard controller.

Replays all 50 validation (gold-blue / blue-8) Zenith-3 expert tapes from
`data/blue-8/tapes.jsonl.gz` (selected strictly via `results/groups.json`
`val` split, never `imitation_test`), clones the Jackdaw `Game` state once
immediately after each expert `SelectBlind` (after initial hand deal), and
runs `stage2.tactics.Tactics.choose` using ONLY public `g.player_view(vkey)`
and `stage2.control` legal-action helpers (`raw_legal_actions`,
`enumerate_hand_legal`, `_validate_hand_move`) until that single blind ends
or hits a bounded step cap. No consumables, sells, or joker swaps are used by
our controller during the blind, matching the frozen autonomous controller.

The original expert game is never modified by the probe, continues untouched
to completion, and is verified against its recorded `final_state_hash`.

Descriptive diagnostic only: validation games are expert Zenith-3 runs
(subject to expert build & survival selection at later antes); single-blind
clearance rates here do NOT imply full-game autonomous win rate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import secrets
import sys
import time
from typing import Any

import torch

torch.set_num_threads(1)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from jackdaw.core.game import Game
from stage2.control import (
    BACK,
    ENGINE_VERSION,
    STAKE,
    TRACK,
    _validate_hand_move,
    enumerate_hand_legal,
    raw_legal_actions,
)
from stage2.tactics import Tactics

DEFAULT_GROUPS_PATH = Path("results/groups.json")
DEFAULT_TAPES_PATH = Path("data/blue-8/tapes.jsonl.gz")
DEFAULT_TACTICS_CKPT = Path("results/stage2/tactics.pt")
DEFAULT_OUT_PATH = Path("results/stage2/blind_probe.json")
DEFAULT_MAX_BLIND_STEPS = 100

EXPERT_EXTRA_ACTION_KINDS = frozenset(
    {
        "UseConsumable",
        "SellCard",
        "SwapJokersLeft",
        "SwapJokersRight",
    }
)


def probe_single_blind(
    clone_g: Game,
    tactics: Tactics,
    *,
    max_steps: int = DEFAULT_MAX_BLIND_STEPS,
) -> dict[str, Any]:
    """Run frozen Tactics on a single cloned blind using public observations only.

    Receives ONLY the cloned Game right after SelectBlind and the Tactics policy.
    Never reads tape, seed, outcome, or any future expert state.
    """
    vkey = secrets.randbits(64)
    init_obs = clone_g.player_view(vkey)
    game_info = init_obs.get("game") or {}
    blind_info = init_obs.get("blind") or {}

    meta = {
        "ante": int(game_info.get("ante", 0)),
        "round": int(game_info.get("round", 0)),
        "is_boss": bool(blind_info.get("boss", False)),
        "blind_key": str(blind_info.get("key") or ""),
        "blind_name": str(blind_info.get("name") or ""),
        "blind_on_deck": str(game_info.get("blind_on_deck") or ""),
        "blind_chips": float(blind_info.get("chips") or 0.0),
    }

    steps = 0
    plays = 0
    discards = 0
    legal_error = False
    other_error = False
    error_stage: str | None = None
    error_msg: str | None = None
    capped = False

    cached_obs: dict[str, Any] | None = init_obs

    while clone_g.phase.value == "selecting_hand":
        if steps >= max_steps:
            capped = True
            break

        obs = cached_obs if cached_obs is not None else clone_g.player_view(vkey)
        cached_obs = None

        raw_legal = raw_legal_actions(clone_g)
        hand_legal = enumerate_hand_legal(obs, raw_legal)
        if not hand_legal:
            legal_error = True
            error_stage = "enumerate_hand_legal"
            error_msg = "No PlayHand or Discard actions legal in selecting_hand"
            break

        try:
            chosen = tactics.choose(obs, hand_legal)
        except Exception as exc:
            other_error = True
            error_stage = "tactics.choose"
            error_msg = f"{type(exc).__name__}: {exc}"
            break

        try:
            move = _validate_hand_move(chosen, hand_legal)
        except Exception as exc:
            legal_error = True
            error_stage = "validate_hand_move"
            error_msg = f"{type(exc).__name__}: {exc}"
            break

        try:
            clone_g.step(move)
        except Exception as exc:
            legal_error = True
            error_stage = "game.step"
            error_msg = f"{type(exc).__name__}: {exc} | move={move!r}"
            break

        steps += 1
        if move[0] == "PlayHand":
            plays += 1
        elif move[0] == "Discard":
            discards += 1

    end_phase = clone_g.phase.value
    if legal_error:
        ours_cleared = False
        ours_outcome = "legal_error"
    elif other_error:
        ours_cleared = False
        ours_outcome = "other_error"
    elif capped:
        ours_cleared = False
        ours_outcome = "capped"
    elif end_phase == "round_eval":
        # Note: in Jackdaw, clearing any blind (including Ante 8 Boss win) transitions
        # selecting_hand -> round_eval; game_over is ALWAYS a loss.
        ours_cleared = True
        ours_outcome = "cleared"
    elif end_phase == "game_over":
        ours_cleared = False
        ours_outcome = "lost"
    else:
        ours_cleared = False
        ours_outcome = f"unexpected_phase:{end_phase}"
        other_error = True
        error_stage = "post_loop"
        error_msg = f"Unexpected end phase {end_phase!r}"

    return {
        **meta,
        "ours_cleared": bool(ours_cleared),
        "ours_outcome": ours_outcome,
        "ours_end_phase": end_phase,
        "ours_steps": int(steps),
        "ours_plays": int(plays),
        "ours_discards": int(discards),
        "ours_legal_error": bool(legal_error),
        "ours_other_error": bool(other_error),
        "ours_capped": bool(capped),
        "error_stage": error_stage,
        "error_msg": error_msg,
    }


def _aggregate_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    both = 0
    expert_only = 0
    ours_only = 0
    neither = 0
    legal_errors = 0
    capped = 0
    other_errors = 0
    ours_plays = 0
    ours_discards = 0

    for r in records:
        exp_c = bool(r["expert_cleared"])
        our_c = bool(r["ours_cleared"])
        if exp_c and our_c:
            both += 1
        elif exp_c and not our_c:
            expert_only += 1
        elif (not exp_c) and our_c:
            ours_only += 1
        else:
            neither += 1

        if r["ours_legal_error"]:
            legal_errors += 1
        if r["ours_capped"]:
            capped += 1
        if r["ours_other_error"]:
            other_errors += 1
        ours_plays += int(r["ours_plays"])
        ours_discards += int(r["ours_discards"])

    expert_cleared = both + expert_only
    ours_cleared = both + ours_only

    return {
        "total_blinds": total,
        "both_cleared": both,
        "expert_only": expert_only,
        "ours_only": ours_only,
        "neither": neither,
        "expert_cleared": expert_cleared,
        "ours_cleared": ours_cleared,
        "expert_clear_rate": round(expert_cleared / total, 6) if total else None,
        "ours_clear_rate": round(ours_cleared / total, 6) if total else None,
        "ours_survival_given_expert_cleared": (
            round(both / expert_cleared, 6) if expert_cleared else None
        ),
        "ours_legal_errors": legal_errors,
        "ours_capped": capped,
        "ours_other_errors": other_errors,
        "ours_total_plays": ours_plays,
        "ours_total_discards": ours_discards,
    }


def run_probe(
    *,
    groups_path: Path = DEFAULT_GROUPS_PATH,
    tapes_path: Path = DEFAULT_TAPES_PATH,
    tactics_ckpt: Path = DEFAULT_TACTICS_CKPT,
    max_blind_steps: int = DEFAULT_MAX_BLIND_STEPS,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    groups: dict[str, str] = json.loads(groups_path.read_text(encoding="utf-8"))
    val_ids = {gid for gid, split in groups.items() if split == "val"}
    test_ids = {gid for gid, split in groups.items() if split == "imitation_test"}
    if not val_ids:
        raise ValueError(f"No 'val' games found in {groups_path}")

    val_rows: list[dict[str, Any]] = []
    skipped_non_gold_blue = 0
    with gzip.open(tapes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rid = row.get("id")
            if rid not in val_ids:
                continue
            if rid in test_ids:
                raise RuntimeError(f"Overlap between val and imitation_test for {rid}")
            if (
                row.get("back") != BACK
                or int(row.get("stake", -1)) != STAKE
                or row.get("track") != TRACK
            ):
                skipped_non_gold_blue += 1
                continue
            val_rows.append(row)

    if len(val_rows) != len(val_ids):
        missing = sorted(val_ids - {r["id"] for r in val_rows})
        raise RuntimeError(
            f"Expected {len(val_ids)} gold-blue val games, found {len(val_rows)} "
            f"(skipped_non_gold_blue={skipped_non_gold_blue}, missing={missing[:5]})"
        )

    tactics = Tactics(ckpt_path=tactics_ckpt)

    all_blinds: list[dict[str, Any]] = []
    per_game: list[dict[str, Any]] = []
    legal_error_examples: list[dict[str, Any]] = []
    other_error_examples: list[dict[str, Any]] = []

    hash_verified_count = 0
    hash_mismatches: list[dict[str, Any]] = []
    clone_isolation_failures = 0
    expert_skips_total = 0

    for row in val_rows:
        gid = str(row["id"])
        seed = str(row["seed"])
        expected_hash = str(row["final_state_hash"])
        g = Game.new(BACK, STAKE, seed)

        active_blind: dict[str, Any] | None = None
        game_blinds: list[dict[str, Any]] = []
        game_skips = 0
        blind_seq_idx = 0

        for step_idx, move in enumerate(row["tape"]):
            pre_phase = g.phase.value
            move_kind = move[0] if move else ""

            if move_kind == "SkipBlind":
                game_skips += 1

            if active_blind is not None:
                active_blind["expert_action_counts"][move_kind] += 1

            g.step(move)
            post_phase = g.phase.value

            if move_kind == "SelectBlind":
                if pre_phase != "blind_select" or post_phase != "selecting_hand":
                    raise RuntimeError(
                        f"Unexpected SelectBlind transition in {gid} step {step_idx}: "
                        f"{pre_phase!r} -> {post_phase!r}"
                    )
                if active_blind is not None:
                    raise RuntimeError(
                        f"SelectBlind encountered while prior blind still active in {gid}"
                    )

                pre_clone_hash = g.state_hash()
                clone_g = g.clone()
                probe_res = probe_single_blind(
                    clone_g,
                    tactics,
                    max_steps=max_blind_steps,
                )
                del clone_g

                if g.state_hash() != pre_clone_hash:
                    clone_isolation_failures += 1

                active_blind = {
                    "game_id": gid,
                    "seed": seed,
                    "blind_index_in_game": blind_seq_idx,
                    "select_blind_step_idx": step_idx,
                    "expert_action_counts": Counter(),
                    **probe_res,
                }
                blind_seq_idx += 1

            elif active_blind is not None and post_phase != "selecting_hand":
                if post_phase == "round_eval":
                    expert_cleared = True
                elif post_phase == "game_over":
                    expert_cleared = False
                else:
                    raise RuntimeError(
                        f"Unexpected expert blind end phase in {gid} step {step_idx}: {post_phase!r}"
                    )

                action_counts: Counter[str] = active_blind.pop("expert_action_counts")
                extra_actions = {
                    k: int(v) for k, v in action_counts.items() if k in EXPERT_EXTRA_ACTION_KINDS
                }
                active_blind["expert_cleared"] = expert_cleared
                active_blind["expert_end_phase"] = post_phase
                active_blind["expert_used_extra_action"] = bool(extra_actions)
                active_blind["expert_used_consumable"] = bool(action_counts.get("UseConsumable", 0))
                active_blind["expert_sold_card"] = bool(action_counts.get("SellCard", 0))
                active_blind["expert_swapped_jokers"] = bool(
                    action_counts.get("SwapJokersLeft", 0)
                    or action_counts.get("SwapJokersRight", 0)
                )

                if active_blind["ours_legal_error"] and len(legal_error_examples) < 50:
                    legal_error_examples.append(
                        {
                            "game_id": gid,
                            "seed": seed,
                            "ante": active_blind["ante"],
                            "is_boss": active_blind["is_boss"],
                            "blind_key": active_blind["blind_key"],
                            "error_stage": active_blind["error_stage"],
                            "error_msg": active_blind["error_msg"],
                        }
                    )
                if active_blind["ours_other_error"] and len(other_error_examples) < 50:
                    other_error_examples.append(
                        {
                            "game_id": gid,
                            "seed": seed,
                            "ante": active_blind["ante"],
                            "is_boss": active_blind["is_boss"],
                            "blind_key": active_blind["blind_key"],
                            "error_stage": active_blind["error_stage"],
                            "error_msg": active_blind["error_msg"],
                        }
                    )

                game_blinds.append(active_blind)
                all_blinds.append(active_blind)
                active_blind = None

        if active_blind is not None:
            raise RuntimeError(f"Game {gid} ended with an unresolved active blind")

        actual_hash = g.state_hash()
        hash_ok = actual_hash == expected_hash
        if hash_ok:
            hash_verified_count += 1
        else:
            hash_mismatches.append(
                {
                    "game_id": gid,
                    "seed": seed,
                    "expected_hash": expected_hash,
                    "actual_hash": actual_hash,
                }
            )

        expert_skips_total += game_skips
        game_agg = _aggregate_bucket(game_blinds)
        per_game.append(
            {
                "id": gid,
                "seed": seed,
                "expert_end_reason": str(row.get("end_reason") or ""),
                "final_hash_verified": hash_ok,
                "expert_skips": game_skips,
                "total_blinds": game_agg["total_blinds"],
                "both_cleared": game_agg["both_cleared"],
                "expert_only": game_agg["expert_only"],
                "ours_only": game_agg["ours_only"],
                "neither": game_agg["neither"],
                "ours_legal_errors": game_agg["ours_legal_errors"],
                "ours_capped": game_agg["ours_capped"],
            }
        )

    # Aggregate overall, by boss/nonboss, by ante, and by (ante, boss/nonboss)
    overall = _aggregate_bucket(all_blinds)
    by_boss_type = {
        "nonboss": _aggregate_bucket([b for b in all_blinds if not b["is_boss"]]),
        "boss": _aggregate_bucket([b for b in all_blinds if b["is_boss"]]),
    }

    antes = sorted({int(b["ante"]) for b in all_blinds})
    by_ante: dict[str, Any] = {}
    by_ante_and_boss: list[dict[str, Any]] = []
    for ante in antes:
        ante_recs = [b for b in all_blinds if int(b["ante"]) == ante]
        nonboss_recs = [b for b in ante_recs if not b["is_boss"]]
        boss_recs = [b for b in ante_recs if b["is_boss"]]
        by_ante[str(ante)] = {
            "all": _aggregate_bucket(ante_recs),
            "nonboss": _aggregate_bucket(nonboss_recs),
            "boss": _aggregate_bucket(boss_recs),
        }
        if nonboss_recs:
            by_ante_and_boss.append(
                {"ante": ante, "boss_type": "nonboss", **_aggregate_bucket(nonboss_recs)}
            )
        if boss_recs:
            by_ante_and_boss.append(
                {"ante": ante, "boss_type": "boss", **_aggregate_bucket(boss_recs)}
            )

    boss_by_key_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in all_blinds:
        if b["is_boss"]:
            boss_by_key_groups[b["blind_key"] or "__unknown__"].append(b)
    by_boss_key = {
        k: _aggregate_bucket(recs)
        for k, recs in sorted(
            boss_by_key_groups.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
    }

    # Diagnostic breakdown by whether the expert used in-blind actions unavailable to our
    # frozen play/discard-only controller (consumables, selling cards, swapping jokers).
    by_expert_in_blind_actions = {
        "play_discard_only": _aggregate_bucket(
            [b for b in all_blinds if not b["expert_used_extra_action"]]
        ),
        "with_consumable_sell_or_joker_swap": _aggregate_bucket(
            [b for b in all_blinds if b["expert_used_extra_action"]]
        ),
        "with_consumable": _aggregate_bucket(
            [b for b in all_blinds if b["expert_used_consumable"]]
        ),
        "with_sell_card": _aggregate_bucket(
            [b for b in all_blinds if b["expert_sold_card"]]
        ),
        "with_joker_swap": _aggregate_bucket(
            [b for b in all_blinds if b["expert_swapped_jokers"]]
        ),
    }

    elapsed_s = round(time.perf_counter() - t0, 4)

    return {
        "study": "stage2_blind_probe",
        "config": {
            "groups_path": str(groups_path),
            "tapes_path": str(tapes_path),
            "tactics_ckpt": str(tactics_ckpt),
            "split": "val",
            "track": TRACK,
            "back": BACK,
            "stake": STAKE,
            "engine_version": ENGINE_VERSION,
            "max_blind_steps": int(max_blind_steps),
            "torch_num_threads": int(torch.get_num_threads()),
            "elapsed_s": elapsed_s,
        },
        "verification": {
            "val_games_expected": len(val_ids),
            "val_games_replayed": len(val_rows),
            "skipped_non_gold_blue": skipped_non_gold_blue,
            "expert_wins_in_val": sum(1 for r in val_rows if r.get("end_reason") == "won"),
            "expert_losses_in_val": sum(1 for r in val_rows if r.get("end_reason") == "lost"),
            "expert_skips_total": expert_skips_total,
            "final_hash_verified": hash_verified_count,
            "final_hash_mismatches": len(hash_mismatches),
            "hash_mismatch_details": hash_mismatches,
            "clone_isolation_failures": clone_isolation_failures,
            "clone_isolation_verified": clone_isolation_failures == 0,
        },
        "notes": {
            "descriptive_only": (
                "Paired single-blind probe starting from expert Zenith-3 states immediately "
                "after SelectBlind deal. Results are strictly descriptive."
            ),
            "survival_selection": (
                "Later-ante blinds are conditioned on the expert's shop/build decisions and "
                "survival up to that blind (35/50 val runs won, 15/50 lost). Ante 0 reflects "
                "expert Hieroglyph/Petroglyph voucher usage."
            ),
            "no_win_rate_implication": (
                "Single-blind survival on expert-built hands does NOT imply full-game "
                "autonomous win rate (full games require autonomous shop/pack decisions, "
                "carry-over state across blinds, and compounded survival over ~24 blinds)."
            ),
            "controller_parity": (
                "Probe matches stage2.control.run_game in selecting_hand: public "
                "g.player_view(vkey) + raw_legal_actions + enumerate_hand_legal + "
                "Tactics.choose + _validate_hand_move, with no consumables, sells, or joker "
                "swaps during play."
            ),
        },
        "overall": overall,
        "by_boss_type": by_boss_type,
        "by_ante": by_ante,
        "by_ante_and_boss": by_ante_and_boss,
        "by_boss_key": by_boss_key,
        "by_expert_in_blind_actions": by_expert_in_blind_actions,
        "legal_error_examples": legal_error_examples,
        "other_error_examples": other_error_examples,
        "per_game": per_game,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Single-blind survival probe of frozen Stage 2 Tactics on 50 val Zenith-3 tapes."
    )
    ap.add_argument("--groups", type=Path, default=DEFAULT_GROUPS_PATH)
    ap.add_argument("--tapes", type=Path, default=DEFAULT_TAPES_PATH)
    ap.add_argument("--tactics-ckpt", type=Path, default=DEFAULT_TACTICS_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--max-blind-steps", type=int, default=DEFAULT_MAX_BLIND_STEPS)
    args = ap.parse_args(argv)

    result = run_probe(
        groups_path=args.groups,
        tapes_path=args.tapes,
        tactics_ckpt=args.tactics_ckpt,
        max_blind_steps=args.max_blind_steps,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    ver = result["verification"]
    ov = result["overall"]
    print(
        f"Verified {ver['final_hash_verified']}/{ver['val_games_replayed']} val games "
        f"(clone_isolation_verified={ver['clone_isolation_verified']}) "
        f"in {result['config']['elapsed_s']}s"
    )
    print(
        f"Overall ({ov['total_blinds']} blinds): "
        f"both={ov['both_cleared']}, expert_only={ov['expert_only']}, "
        f"ours_only={ov['ours_only']}, neither={ov['neither']}, "
        f"legal_errors={ov['ours_legal_errors']}, capped={ov['ours_capped']}"
    )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
