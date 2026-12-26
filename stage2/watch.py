#!/usr/bin/env python3
"""Build a standalone Chinese interactive analytics report for autonomous BalatroZero runs.

CLI:
    .venv/bin/python -m stage2.watch \\
        --games results/stage2/baseline/games.jsonl.gz \\
        --out replay/autonomous.html

Reuses ``replay_export.py`` for state/action formatting without modifying shared originals,
and adapts the ``replay/view.html`` visual layout for pure autonomous-agent analytics.
Fixes the Jackdaw Ante-8 loss bug where ``game.phase.value == "game_over"`` can coexist
with ``game.won == True`` (always treated as a loss).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from jackdaw.core.game import Game
from jackdaw.engine.actions import decode_action

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import replay_export  # noqa: E402

DEFAULT_SEEDS_DIR = ROOT / "results" / "stage2"
DEFAULT_TITLE = "蓝牌金注 · 自主对局回放与分析"

SEED_POOL_PRIORITY: tuple[str, ...] = (
    "smoke_seeds",
    "dev_seeds",
    "rl_seeds",
    "test_seeds",
)

SEED_POOL_LABELS: dict[str, str] = {
    "smoke_seeds": "smoke_seeds",
    "dev_seeds": "dev_seeds",
    "rl_seeds": "rl_seeds",
    "test_seeds": "test_seeds",
}


def safe_js_json(obj: Any) -> str:
    """Serialize JSON safely for inline embedding inside a <script> tag."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    escaped = (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    if re.search(r"</script", escaped, flags=re.IGNORECASE):
        raise ValueError("Unsafe </script sequence detected in embedded JSON")
    return escaped


def load_available_seed_lists(
    explicit_seeds_path: Path | None = None,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
) -> list[tuple[str, list[str]]]:
    """Load available seed lists in deterministic priority order."""
    pools: list[tuple[str, list[str]]] = []
    seen_paths: set[Path] = set()

    def _try_add(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen_paths or not resolved.is_file():
            return
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data, list) and all(isinstance(s, str) for s in data):
            seen_paths.add(resolved)
            pools.append((resolved.stem, data))

    if explicit_seeds_path is not None:
        if not explicit_seeds_path.is_file():
            raise FileNotFoundError(f"Seed list file not found: {explicit_seeds_path}")
        _try_add(explicit_seeds_path)

    if seeds_dir.is_dir():
        for name in SEED_POOL_PRIORITY:
            _try_add(seeds_dir / f"{name}.json")
        for extra in sorted(seeds_dir.glob("*_seeds.json")):
            _try_add(extra)

    return pools


def build_seed_index(
    seed_lists: list[tuple[str, list[str]]],
) -> dict[str, tuple[int, str, int]]:
    """Map seed -> (pool_rank, pool_name, zero_based_index_in_pool)."""
    index: dict[str, tuple[int, str, int]] = {}
    for pool_rank, (pool_name, seeds) in enumerate(seed_lists):
        for seed_idx, seed in enumerate(seeds):
            if seed not in index:
                index[seed] = (pool_rank, pool_name, seed_idx)
    return index


def _is_metadata_valid(rec: Any) -> tuple[bool, str | None]:
    """Validate arena tape metadata without replaying the engine."""
    if not isinstance(rec, dict):
        return False, "record is not a JSON object"
    if rec.get("error"):
        return False, f"record contains error: {rec.get('error')!r}"
    if not isinstance(rec.get("id"), str) or not rec["id"]:
        return False, "missing run id"
    if not isinstance(rec.get("seed"), str) or not rec["seed"]:
        return False, "missing seed"
    try:
        replay_export.validate_blue8_record(rec)
    except ValueError as exc:
        return False, str(exc)
    return True, None


def load_game_records(
    games_path: Path,
    seed_index: dict[str, tuple[int, str, int]],
) -> list[dict[str, Any]]:
    """Load all rows from JSONL(.gz), tagging metadata validity and seed-list order."""
    if not games_path.is_file():
        raise FileNotFoundError(f"Games file not found: {games_path}")

    opener = gzip.open if games_path.suffix == ".gz" else open
    entries: list[dict[str, Any]] = []

    with opener(games_path, "rt", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                entries.append(
                    {
                        "raw": None,
                        "valid": False,
                        "error_reason": f"JSON parse error at line {line_idx + 1}: {exc}",
                        "seed": "",
                        "pool_rank": 999,
                        "pool_name": None,
                        "seed_idx": None,
                        "orig_idx": line_idx,
                        "steps": 0,
                        "end_reason": "error",
                    }
                )
                continue

            valid, err_reason = _is_metadata_valid(rec)
            seed = rec.get("seed") if isinstance(rec, dict) and isinstance(rec.get("seed"), str) else ""
            match = seed_index.get(seed)
            if match is not None:
                pool_rank, pool_name, seed_idx = match
            else:
                pool_rank, pool_name, seed_idx = 999, None, None

            tape = rec.get("tape") if isinstance(rec, dict) and isinstance(rec.get("tape"), list) else []
            entries.append(
                {
                    "raw": rec,
                    "valid": valid,
                    "error_reason": err_reason,
                    "seed": seed,
                    "pool_rank": pool_rank,
                    "pool_name": pool_name,
                    "seed_idx": seed_idx,
                    "orig_idx": line_idx,
                    "steps": len(tape),
                    "end_reason": rec.get("end_reason") if isinstance(rec, dict) else "error",
                }
            )

    entries.sort(
        key=lambda e: (
            e["pool_rank"],
            e["seed_idx"] if e["seed_idx"] is not None else 10**9,
            e["orig_idx"],
        )
    )
    for sorted_pos, entry in enumerate(entries):
        entry["sorted_pos"] = sorted_pos
    return entries


def export_autonomous_replay(rec: dict[str, Any]) -> dict[str, Any]:
    """Replay a verified autonomous arena tape into frame-by-frame Chinese analytics.

    Reuses ``replay_export.py`` helpers and fixes the Ante-8 loss bug around
    ``replay_export.py`` line 524: ``game.phase.value == 'game_over'`` is always
    a loss even when ``game.won`` is ``True``.
    """
    valid, err = _is_metadata_valid(rec)
    if not valid:
        raise ValueError(f"Invalid autonomous tape record: {err}")

    game = Game.new(back=rec["back"], stake=int(rec["stake"]), seed=str(rec["seed"]))
    view_key = 0
    frames: list[dict[str, Any]] = []

    pre_pv = game.player_view(view_key)
    max_ante = 1
    max_round = 0
    max_hand_score: int | float = 0
    shops_visited = 0
    hands_played = 0
    discards_used = 0
    buys = 0
    sells = 0
    rerolls = 0
    packs_opened = 0
    blinds_skipped = 0
    prev_phase: str | None = None

    for step, raw_action in enumerate(rec["tape"]):
        if not isinstance(raw_action, list) or not raw_action:
            raise ValueError(f"Invalid tape action at step {step}: {raw_action!r}")

        game_state = pre_pv.get("game") or {}
        cr_state = pre_pv.get("current_round") or {}
        phase = str(pre_pv.get("phase") or "")
        ante = replay_export._num(game_state.get("ante", 1))
        round_num = replay_export._num(game_state.get("round", 0))
        cash = replay_export._num(game_state.get("dollars", 0))
        hands = replay_export._num(cr_state.get("hands_left", 0))
        discards = replay_export._num(cr_state.get("discards_left", 0))
        score = replay_export._num(game_state.get("chips", 0))
        target = replay_export.extract_target(pre_pv)

        if ante > max_ante:
            max_ante = int(ante)
        if round_num > max_round:
            max_round = int(round_num)
        if phase == "shop" and prev_phase not in ("shop", "pack_opening"):
            shops_visited += 1
        prev_phase = phase

        hand = [replay_export.format_playing_card(c) for c in (pre_pv.get("hand") or [])]
        jokers = [
            replay_export.format_item_card(j, fallback_hidden="??(暗置小丑)")
            for j in (pre_pv.get("jokers") or [])
        ]
        consumables = [
            replay_export.format_item_card(c, fallback_hidden="??(暗置消耗牌)")
            for c in (pre_pv.get("consumables") or [])
        ]
        offers = replay_export.extract_offers(pre_pv)

        blind_name = ""
        if phase in ("blind_select", "selecting_hand", "round_eval"):
            bname, _, _ = replay_export._active_blind_info(pre_pv)
            blind_name = bname

        kind = str(raw_action[0])
        if kind in ("PlayHand", "Discard") and len(raw_action) > 1 and isinstance(raw_action[1], list):
            selected = [int(i) for i in raw_action[1]]
        else:
            selected = []

        game.step(decode_action(raw_action))
        post_pv = game.player_view(view_key)
        post_game = post_pv.get("game") or {}
        after_score = replay_export._num(post_game.get("chips", 0))
        after_cash = replay_export._num(post_game.get("dollars", 0))

        hand_type_zh = ""
        if kind == "PlayHand":
            hands_played += 1
            delta = replay_export._num(after_score - score)
            if delta > max_hand_score:
                max_hand_score = delta
            last_score = post_pv.get("last_score")
            if isinstance(last_score, dict) and last_score.get("hand_type"):
                ht_raw = str(last_score["hand_type"])
                hand_type_zh = replay_export.HAND_TYPE_ZH.get(ht_raw, ht_raw)
        elif kind == "Discard":
            discards_used += 1
        elif kind in ("BuyCard", "BuyAndUse", "RedeemVoucher"):
            buys += 1
        elif kind == "SellCard":
            sells += 1
        elif kind in ("Reroll", "RerollBoss"):
            rerolls += 1
        elif kind == "OpenBooster":
            packs_opened += 1
        elif kind == "SkipBlind":
            blinds_skipped += 1

        description = replay_export.describe_action(
            pre_pv=pre_pv,
            post_pv=post_pv,
            action=raw_action,
            score_before=score,
            score_after=after_score,
            cash_before=cash,
            cash_after=after_cash,
        )

        frames.append(
            {
                "step": step,
                "phase": phase,
                "ante": ante,
                "round": round_num,
                "cash": cash,
                "hands": hands,
                "discards": discards,
                "score": score,
                "target": target,
                "blind": blind_name,
                "hand_type": hand_type_zh,
                "hand": hand,
                "jokers": jokers,
                "consumables": consumables,
                "offers": offers,
                "action": raw_action,
                "description": description,
                "after_score": after_score,
                "after_cash": after_cash,
                "selected": selected,
            }
        )
        pre_pv = post_pv

    actual_hash = game.state_hash()
    expected_hash = rec["final_state_hash"]
    if actual_hash != expected_hash:
        raise ValueError(
            f"Final state hash mismatch for run {rec['id']}: "
            f"actual={actual_hash} != expected={expected_hash}"
        )

    # Ante-8 loss fix: game_over is always a loss even if jackdaw reports game.won == True.
    phase_value = getattr(game.phase, "value", str(game.phase))
    won = bool(game.won) and (phase_value != "game_over")
    expected_won = rec.get("end_reason") == "won"
    if won != expected_won:
        raise ValueError(
            f"Win status mismatch for run {rec['id']}: "
            f"won={won} (game.won={bool(game.won)}, phase={phase_value!r}) "
            f"!= end_reason={rec.get('end_reason')!r}"
        )

    final_ante = max_ante
    final_round = max_round
    final_jokers = [
        replay_export.format_item_card(j, fallback_hidden="??(暗置小丑)")
        for j in (pre_pv.get("jokers") or [])
    ]

    return {
        "id": str(rec["id"]),
        "seed": str(rec["seed"]),
        "won": won,
        "end_reason": "won" if won else "lost",
        "final_phase": str(phase_value),
        "frames": frames,
        "summary": {
            "steps": len(frames),
            "final_ante": final_ante,
            "final_round": final_round,
            "final_cash": frames[-1]["after_cash"] if frames else 0,
            "max_hand_score": max_hand_score,
            "shops_visited": shops_visited,
            "hands_played": hands_played,
            "discards_used": discards_used,
            "buys": buys,
            "sells": sells,
            "rerolls": rerolls,
            "packs_opened": packs_opened,
            "blinds_skipped": blinds_skipped,
            "final_jokers": len(final_jokers),
        },
    }


def _replay_entry_or_mark_error(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Replay a single entry; if verification fails, mark it as an error entry."""
    if not entry["valid"] or entry["raw"] is None:
        return None
    try:
        replayed = export_autonomous_replay(entry["raw"])
    except Exception as exc:
        entry["valid"] = False
        entry["error_reason"] = f"Replay verification failed: {exc}"
        entry["end_reason"] = "error"
        return None

    replayed["pool_name"] = entry["pool_name"]
    replayed["seed_rank"] = (entry["seed_idx"] + 1) if entry["seed_idx"] is not None else None
    return replayed


def select_and_export_examples(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select default autonomous examples and replay them with error fallback.

    Default curated set (all distinct, errors excluded):
      1. First win (in seed-list sorted order), if any win exists.
      2. Longest loss (most steps), if any loss exists.
      3. Typical median-length loss (closest to median loss steps), if >= 3 losses exist.
      4. Early loss (fewest steps), if >= 2 losses exist.
    Handles zero wins, only 1 valid run, or 0 valid runs cleanly.
    """
    chosen_ids: set[int] = set()
    slots: dict[str, dict[str, Any]] = {}

    def _valid_wins() -> list[dict[str, Any]]:
        return [
            e
            for e in entries
            if e["valid"] and e["end_reason"] == "won" and e["sorted_pos"] not in chosen_ids
        ]

    def _valid_losses() -> list[dict[str, Any]]:
        return [
            e
            for e in entries
            if e["valid"] and e["end_reason"] == "lost" and e["sorted_pos"] not in chosen_ids
        ]

    # 1. First win
    while True:
        wins = _valid_wins()
        if not wins:
            break
        cand = wins[0]
        replayed = _replay_entry_or_mark_error(cand)
        if replayed is not None:
            chosen_ids.add(cand["sorted_pos"])
            replayed["role_key"] = "first_win"
            replayed["role_label"] = "首场通关"
            slots["first_win"] = replayed
            break

    # 2. Longest loss
    while True:
        losses = _valid_losses()
        if not losses:
            break
        cand = max(losses, key=lambda e: (e["steps"], -e["sorted_pos"]))
        replayed = _replay_entry_or_mark_error(cand)
        if replayed is not None:
            chosen_ids.add(cand["sorted_pos"])
            replayed["role_key"] = "longest_loss"
            slots["longest_loss"] = replayed
            break

    # 3. Early (shortest) loss — selected before median so 2-loss pools label longest + early accurately
    while True:
        losses = _valid_losses()
        if not losses:
            break
        cand = min(losses, key=lambda e: (e["steps"], e["sorted_pos"]))
        replayed = _replay_entry_or_mark_error(cand)
        if replayed is not None:
            chosen_ids.add(cand["sorted_pos"])
            replayed["role_key"] = "early_loss"
            replayed["role_label"] = "早期败局"
            slots["early_loss"] = replayed
            break

    # 4. Typical median-length loss
    while True:
        losses = _valid_losses()
        if not losses:
            break
        all_valid_loss_steps = [
            e["steps"] for e in entries if e["valid"] and e["end_reason"] == "lost"
        ]
        median_steps = statistics.median(all_valid_loss_steps)
        cand = min(losses, key=lambda e: (abs(e["steps"] - median_steps), e["sorted_pos"]))
        replayed = _replay_entry_or_mark_error(cand)
        if replayed is not None:
            chosen_ids.add(cand["sorted_pos"])
            replayed["role_key"] = "median_loss"
            replayed["role_label"] = "典型败局"
            slots["median_loss"] = replayed
            break

    total_valid_losses = sum(1 for e in entries if e["valid"] and e["end_reason"] == "lost")
    if "longest_loss" in slots:
        slots["longest_loss"]["role_label"] = "最长败局" if total_valid_losses >= 2 else "败局样本"

    ordered_keys = ("first_win", "longest_loss", "median_loss", "early_loss")
    return [slots[k] for k in ordered_keys if k in slots]


def compute_overall_stats(
    entries: list[dict[str, Any]],
    source_name: str,
) -> dict[str, Any]:
    """Compute overall and per-seed-list summary statistics (errors counted in total)."""
    total = len(entries)
    wins = sum(1 for e in entries if e["valid"] and e["end_reason"] == "won")
    losses = sum(1 for e in entries if e["valid"] and e["end_reason"] == "lost")
    errors = total - wins - losses
    win_rate = (wins / total) if total > 0 else 0.0

    valid_steps = [e["steps"] for e in entries if e["valid"]]
    step_stats: dict[str, int | float] | None = None
    if valid_steps:
        step_stats = {
            "min": min(valid_steps),
            "median": replay_export._num(statistics.median(valid_steps)),
            "max": max(valid_steps),
        }

    # Breakdown grouped and sorted by available seed list
    groups_map: dict[tuple[int, str], dict[str, Any]] = {}
    for e in entries:
        key = (e["pool_rank"], e["pool_name"] or "未匹配种子表")
        if key not in groups_map:
            groups_map[key] = {
                "pool": key[1],
                "matched": e["pool_name"] is not None,
                "total": 0,
                "wins": 0,
                "losses": 0,
                "errors": 0,
            }
        g = groups_map[key]
        g["total"] += 1
        if e["valid"] and e["end_reason"] == "won":
            g["wins"] += 1
        elif e["valid"] and e["end_reason"] == "lost":
            g["losses"] += 1
        else:
            g["errors"] += 1

    seed_groups: list[dict[str, Any]] = []
    for key in sorted(groups_map.keys()):
        g = groups_map[key]
        g["win_rate"] = (g["wins"] / g["total"]) if g["total"] > 0 else 0.0
        seed_groups.append(g)

    matched_pools = [g["pool"] for g in seed_groups if g["matched"]]

    return {
        "source": source_name,
        "total": total,
        "valid": wins + losses,
        "wins": wins,
        "losses": losses,
        "errors": errors,
        "win_rate": win_rate,
        "step_stats": step_stats,
        "matched_pools": matched_pools,
        "seed_groups": seed_groups,
    }


HTML_TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC",sans-serif;margin:0;background:#f1f4f8;color:#152741}
main{margin:24px auto;max-width:1060px;padding:0 18px}
header,.row,nav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1{font-size:27px;margin:4px 0 8px}
b,button{font-weight:600}
small,.tag{font:600 12px/1.6 ui-monospace,monospace;letter-spacing:.6px;color:#456585}
button,select{border-radius:8px;padding:9px 13px;border:1px solid #c7d1dd;color:#174174;background:white;cursor:pointer;font:inherit}
button:hover{background:#e4eefc}
button:disabled{opacity:.4;cursor:default}
button.primary{background:#174da3;color:white;border-color:transparent}
button.primary:hover{background:#133f86}
section,nav{background:white;border:1px solid #d9e0ea;padding:18px;border-radius:14px;margin:12px 0}
.header-meta{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:4px}
.pill{display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;font-size:13px;font-weight:600;background:#e7eef8;color:#173d6b;font-variant-numeric:tabular-nums}
.pill.win{background:#dff5ec;color:#0d6a52}
.pill.loss{background:#fdece6;color:#9f3d16}
.pill.err{background:#f7ead9;color:#8a4f08}
.pill.pool{background:#eef2f7;color:#415b78;font-weight:500}
.sub-pools{display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;font-size:12px;color:#516882}
.sub-pools span{background:#ffffff;border:1px solid #d9e0ea;border-radius:6px;padding:2px 8px;font-variant-numeric:tabular-nums}
.main{background:#102c50;color:white;border:none}
.main small{color:#a6c8ee}
.main b{font-size:22px;display:block;font-variant-numeric:tabular-nums}
.bar{height:5px;background:#35516e;margin:12px 0;border-radius:5px;overflow:hidden}
.bar div{height:100%;background:#eac574;border-radius:5px;transition:width .18s ease}
#hand,#offers,#jokers,#consumables{display:flex;gap:7px;flex-wrap:wrap;align-items:center;min-height:38px;margin:5px 0}
span.chip{display:inline-block;padding:6px 10px;border-radius:6px;background:#25476e;color:white}
.chip.sel{background:#f6d28a;color:#132b47;font-weight:700}
.chip.cons{background:#2d567d;color:#eef6ff}
#hand .chip{font-size:19px;min-width:49px;text-align:center}
#offers .chip{background:#eef3fa;color:#19385e}
.split{display:grid;grid-template-columns:1.15fr .85fr;gap:14px}
.split section{margin:0}
h2{font-size:18px;margin:7px 0;overflow-wrap:anywhere}
#info,footer,p{color:#566c85;font-size:13px;margin:5px 0}
.status-win{color:#0f765b;font-weight:700}
.status-loss{color:#a84617;font-weight:700}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:10px}
.metric{background:#f5f8fc;border:1px solid #e2e9f2;border-radius:9px;padding:8px 10px}
.metric small{display:block;font-size:11px;color:#5c7490;letter-spacing:.3px}
.metric strong{display:block;font-size:16px;color:#152741;font-variant-numeric:tabular-nums;margin-top:2px}
#range{width:100%;accent-color:#245faf}
nav{display:block}
#step{font:14px ui-monospace,monospace}
.empty{text-align:center;padding:42px 20px;color:#516882}
footer{margin-bottom:24px;line-height:1.7}
@media(max-width:680px){.split{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.main b{font-size:17px}main{margin:10px auto;padding:0 10px}button,select{padding:6px 9px}h1{font-size:22px}section,nav{padding:13px}}
</style>
<main>
<header>
  <div>
    <small>BALATROZERO　/　BLUE–8　·　自主对局分析</small>
    <h1 id="pageTitle"></h1>
    <div class="header-meta" id="overallBar"></div>
    <div class="sub-pools" id="poolBar" hidden></div>
  </div>
  <select id="game" aria-label="选择对局样本"></select>
</header>
<div id="emptyBox" class="empty" hidden>
  <section>
    <h2>暂无可回放的有效自主对局</h2>
    <p id="emptyDesc"></p>
  </section>
</div>
<div id="viewer">
  <div class="row">
    <span id="info"></span>
    <div class="row">
      <button id="topShop">下一家商店 ↗</button>
    </div>
  </div>
  <section class="main">
    <div class="row" id="stats"></div>
    <div class="bar"><div id="fill"></div></div>
    <small>持有的小丑牌</small>
    <div id="jokers"></div>
    <div id="consBox" hidden><small>持有的消耗牌</small><div id="consumables"></div></div>
    <div id="handBox"><small>手牌　·　金色为本次选择</small><div id="hand"></div></div>
  </section>
  <section id="offerBox"><small id="offerTitle">商店货架</small><div id="offers"></div></section>
  <div class="split">
    <section>
      <small>自主模型　/　当前动作</small>
      <h2 id="action"></h2>
      <p id="delta"></p>
      <p id="actionMeta"></p>
    </section>
    <section>
      <small>本局分析　/　实时统计</small>
      <div class="metrics" id="metrics"></div>
    </section>
  </div>
  <nav>
    <div class="row"><b id="phase"></b><span id="step"></span></div>
    <input type="range" id="range" min="0" value="0" aria-label="决策进度">
    <div class="row">
      <div class="row">
        <button id="prev" aria-label="上一步">←</button>
        <button class="primary" id="play">播放</button>
        <button id="next" aria-label="下一步">→</button>
        <select id="speed" aria-label="播放速度">
          <option value="2000">0.5×</option>
          <option selected value="1000">1×</option>
          <option value="500">2×</option>
          <option value="250">4×</option>
          <option value="125">8×</option>
        </select>
      </div>
      <div class="row">
        <button id="home">回到开局</button>
        <button id="shop">下一家商店</button>
        <button id="endBtn">跳到终局</button>
      </div>
    </div>
  </nav>
</div>
<footer id="footer"></footer>
</main>
<script>
const REPORT=__REPORT__,$=id=>document.getElementById(id);
const games=REPORT.games||[],overall=REPORT.overall||{};
const txt=(id,v)=>{$(id).textContent=v};
const fmt=n=>Number(n||0).toLocaleString('zh-CN');
const pct=v=>(Number(v||0)*100).toFixed(1)+'%';
const phases={blind_select:'盲注选择',selecting_hand:'出牌与弃牌',shop:'商店',pack_opening:'开包选牌',round_eval:'回合结算',game_over:'对局结束'};
let g=games[0]||null,i=0,timer=null;

function pill(text,cls=''){const s=document.createElement('span');s.className='pill'+(cls?' '+cls:'');s.textContent=text;return s}
function renderHeader(){
  txt('pageTitle',REPORT.title||'蓝牌金注 · 自主对局回放与分析');
  const bar=$('overallBar');bar.replaceChildren();
  bar.append(
    pill('总计 '+fmt(overall.total)+' 局'),
    pill('胜率 '+pct(overall.win_rate),overall.wins>0?'win':''),
    pill('通关 '+fmt(overall.wins)+' 局',overall.wins>0?'win':'')
  );
  if(overall.losses>0)bar.append(pill('失败 '+fmt(overall.losses)+' 局','loss'));
  if(overall.errors>0)bar.append(pill('异常 '+fmt(overall.errors)+' 局','err'));
  if(overall.matched_pools&&overall.matched_pools.length===1){
    bar.append(pill('种子表 '+overall.matched_pools[0],'pool'));
  }
  const poolBar=$('poolBar');poolBar.replaceChildren();
  const groups=overall.seed_groups||[];
  if(groups.length>1){
    groups.forEach(sg=>{
      const el=document.createElement('span');
      el.textContent=sg.pool+'：'+sg.total+' 局 / 通关 '+sg.wins+' / 胜率 '+pct(sg.win_rate)+(sg.errors?' / 异常 '+sg.errors:'');
      poolBar.append(el);
    });
    poolBar.hidden=false;
  }else{
    poolBar.hidden=true;
  }

  const sel=$('game');sel.replaceChildren();
  if(!games.length){
    sel.hidden=true;
    return;
  }
  sel.hidden=false;
  games.forEach((item,idx)=>{
    const opt=document.createElement('option');
    opt.value=String(idx);
    const num=String(idx+1).padStart(2,'0');
    const outcome=item.won?'通关':'失败';
    const rankTag=item.seed_rank?' #'+item.seed_rank:'';
    opt.textContent=num+'　'+item.role_label+' · '+outcome+' · 底注 '+item.summary.final_ante+'/8 · '+item.summary.steps+' 步'+rankTag;
    sel.append(opt);
  });
}

function renderFooter(){
  const parts=['全部对局均为自主模型完整实盘轨迹，并经引擎状态哈希校验。'];
  if(overall.step_stats){
    parts.push('有效对局步数分布：最短 '+fmt(overall.step_stats.min)+' 步 / 中位 '+fmt(overall.step_stats.median)+' 步 / 最长 '+fmt(overall.step_stats.max)+' 步。');
  }
  if(overall.errors>0){
    parts.push('共 '+fmt(overall.errors)+' 局异常记录已计入总计与胜率分母，但不纳入可选回放样本。');
  }
  parts.push('默认样本涵盖首场通关、最长败局、典型败局与早期败局（按可用种子表顺序选取，自动适配零通关或单局数据）。快捷键：← → 逐步查看，空格播放/暂停，Home 回到开局，End 跳到终局。');
  txt('footer',parts.join(' '));
}

function chips(id,values,sel=[],extraCls=''){
  const el=$(id);el.replaceChildren();
  (values||[]).forEach((s,n)=>{
    const tag=document.createElement('span');
    tag.className='chip'+(extraCls?' '+extraCls:'')+(sel.includes(n)?' sel':'');
    tag.textContent=s;
    el.append(tag);
  });
  if(!values||!values.length)el.textContent='暂无';
}

function isShopEntryAt(gameObj,j){
  const f=gameObj.frames[j];
  if(!f||f.phase!=='shop')return false;
  if(j===0)return true;
  const prev=gameObj.frames[j-1].phase;
  return prev!=='shop'&&prev!=='pack_opening';
}

function hasShop(gameObj){
  return !!gameObj&&gameObj.frames.some((_,j)=>isShopEntryAt(gameObj,j));
}

function computeProgressMetrics(gameObj,idx){
  let plays=0,discards=0,buys=0,rerolls=0,shops=0,peak=0;
  for(let k=0;k<=idx;k++){
    const f=gameObj.frames[k];
    if(isShopEntryAt(gameObj,k))shops++;
    const act=f.action&&f.action[0];
    if(act==='PlayHand'){plays++;const d=Number(f.after_score||0)-Number(f.score||0);if(d>peak)peak=d}
    else if(act==='Discard')discards++;
    else if(act==='BuyCard'||act==='BuyAndUse'||act==='RedeemVoucher')buys++;
    else if(act==='Reroll'||act==='RerollBoss')rerolls++;
  }
  return {plays,discards,buys,rerolls,shops,peak};
}

function show(k){
  if(!g||!g.frames.length)return;
  i=Math.min(g.frames.length-1,Math.max(0,k));
  const f=g.frames[i],end=i===g.frames.length-1;
  const rankStr=g.seed_rank?(g.pool_name?g.pool_name+' #'+g.seed_rank:'#'+g.seed_rank)+'　/　':'';
  const infoEl=$('info');infoEl.replaceChildren();
  const badge=document.createElement('span');
  badge.className=g.won?'status-win':'status-loss';
  badge.textContent=g.won?'通关':'失败';
  infoEl.append(
    badge,
    document.createTextNode('　/　'+g.role_label+'　/　'+rankStr+'种子 '+g.seed+'　/　底注 '+g.summary.final_ante+'/8　/　'+g.frames.length+' 步')
  );

  $('stats').replaceChildren();
  for(const [label,val] of [
    ['底注',f.ante+' / 8'],
    ['回合',String(f.round)],
    ['资金','$'+fmt(f.cash)],
    ['出牌 · 弃牌',f.hands+' · '+f.discards],
    ['得分 / 目标',f.target?fmt(f.score)+' / '+fmt(f.target):'—']
  ]){
    const box=document.createElement('div');
    const sm=document.createElement('small');sm.textContent=label;
    const b=document.createElement('b');b.textContent=val;
    box.append(sm,b);
    $('stats').append(box);
  }
  $('fill').style.width=(f.target?Math.min(100,100*f.score/f.target):0)+'%';

  chips('jokers',f.jokers);
  chips('consumables',f.consumables,[],'cons');
  $('consBox').hidden=!f.consumables||!f.consumables.length;
  chips('hand',f.hand,f.selected);
  $('handBox').hidden=!f.hand.length;
  chips('offers',f.offers);
  $('offerBox').hidden=!f.offers.length;
  txt('offerTitle',f.phase==='shop'?'商店货架':'卡包候选');

  txt('action',f.description);
  const deltaEl=$('delta');deltaEl.replaceChildren();
  const deltaText='余额 $'+fmt(f.cash)+' → $'+fmt(f.after_cash)+(f.action[0]==='PlayHand'?'　·　得分 '+fmt(f.score)+' → '+fmt(f.after_score):'');
  deltaEl.append(document.createTextNode(deltaText));
  if(end){
    deltaEl.append(document.createTextNode('　·　'));
    const endSpan=document.createElement('span');
    endSpan.className=g.won?'status-win':'status-loss';
    endSpan.textContent=g.won?'终局：已通关':'终局：对局失败';
    deltaEl.append(endSpan);
  }

  const metaParts=[];
  if(f.blind)metaParts.push('当前盲注：'+f.blind);
  if(f.hand_type)metaParts.push('出牌牌型：'+f.hand_type);
  metaParts.push('原始动作：'+JSON.stringify(f.action));
  txt('actionMeta',metaParts.join('　·　'));

  const prog=computeProgressMetrics(g,i);
  const metricsEl=$('metrics');metricsEl.replaceChildren();
  for(const [kLabel,vVal,cls] of [
    ['本局结果',g.won?'通关':'失败',g.won?'status-win':'status-loss'],
    ['最终进度','底注 '+g.summary.final_ante+'/8 · 回合 '+g.summary.final_round,''],
    ['单手最高分',fmt(prog.peak)+' / '+fmt(g.summary.max_hand_score),''],
    ['访问商店',prog.shops+' / '+g.summary.shops_visited,''],
    ['出牌 · 弃牌',prog.plays+' · '+prog.discards,''],
    ['购买 · 刷新',prog.buys+' · '+prog.rerolls,'']
  ]){
    const card=document.createElement('div');card.className='metric';
    const sm=document.createElement('small');sm.textContent=kLabel;
    const st=document.createElement('strong');if(cls)st.className=cls;st.textContent=vVal;
    card.append(sm,st);
    metricsEl.append(card);
  }

  txt('step',(i+1)+' / '+g.frames.length);
  txt('phase',phases[f.phase]||f.phase);
  $('range').max=Math.max(0,g.frames.length-1);
  $('range').value=i;
  $('prev').disabled=i===0;
  $('next').disabled=end;
  const shopAvailable=hasShop(g);
  $('shop').disabled=!shopAvailable;
  $('topShop').disabled=!shopAvailable;
  if(end)stop();
}

function stop(){clearInterval(timer);timer=null;txt('play','播放')}
function go(x){stop();show(x)}
function toggle(){
  if(!g||!g.frames.length)return;
  if(timer){stop();return}
  if(i>=g.frames.length-1)show(0);
  if(g.frames.length<=1)return;
  timer=setInterval(()=>show(i+1),+$('speed').value);
  txt('play','暂停');
}
function jumpShop(){
  if(!g)return;
  let k=g.frames.findIndex((_,j)=>j>i&&isShopEntryAt(g,j));
  if(k<0)k=g.frames.findIndex((_,j)=>isShopEntryAt(g,j));
  if(k>=0)go(k);
}

renderHeader();
renderFooter();

if(!games.length){
  $('viewer').hidden=true;
  $('emptyBox').hidden=false;
  txt('emptyDesc','输入文件共记录 '+fmt(overall.total)+' 局，其中异常/未校验记录 '+fmt(overall.errors)+' 局，暂无可回放样本。');
}else{
  $('game').onchange=()=>{g=games[+$('game').value];go(0)};
  $('speed').onchange=()=>{if(timer){stop();toggle()}};
  $('range').oninput=e=>go(+e.target.value);
  $('next').onclick=()=>go(i+1);
  $('prev').onclick=()=>go(i-1);
  $('play').onclick=toggle;
  $('home').onclick=()=>go(0);
  $('endBtn').onclick=()=>go(g.frames.length-1);
  $('shop').onclick=jumpShop;
  $('topShop').onclick=jumpShop;
  document.onkeydown=e=>{
    if(['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
    if(e.key==='ArrowRight')go(i+1);
    else if(e.key==='ArrowLeft')go(i-1);
    else if(e.key==='Home')go(0);
    else if(e.key==='End')go(g.frames.length-1);
    else if(e.code==='Space'){e.preventDefault();toggle()}
  };
  show(0);
}
</script></html>
"""


def render_report_html(report_payload: dict[str, Any]) -> str:
    """Render the standalone offline HTML analytics report and validate invariants."""
    title = str(report_payload.get("title") or DEFAULT_TITLE)
    title_safe = (
        title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    report_js = safe_js_json(report_payload)
    # Round-trip sanity check on embedded JSON
    if json.loads(report_js) != report_payload:
        raise ValueError("JSON round-trip mismatch while serializing report payload")

    html = HTML_TEMPLATE.replace("__TITLE__", title_safe, 1).replace("__REPORT__", report_js, 1)

    if "__TITLE__" in html or "__REPORT__" in html:
        raise ValueError("Unreplaced placeholder remained in rendered HTML")
    if len(re.findall(r"<script\b", html, flags=re.IGNORECASE)) != 1:
        raise ValueError("Expected exactly 1 <script> tag in rendered HTML")
    if len(re.findall(r"</script\b", html, flags=re.IGNORECASE)) != 1:
        raise ValueError("Expected exactly 1 </script> tag in rendered HTML")
    if re.search(r"https?://", html, flags=re.IGNORECASE):
        raise ValueError("External URL detected in standalone HTML")

    return html


def build_autonomous_report(
    games_path: Path,
    out_path: Path,
    *,
    seeds_path: Path | None = None,
    seeds_dir: Path = DEFAULT_SEEDS_DIR,
    title: str = DEFAULT_TITLE,
) -> dict[str, Any]:
    """Load autonomous runs, select curated examples, replay & verify, and write HTML."""
    seed_lists = load_available_seed_lists(explicit_seeds_path=seeds_path, seeds_dir=seeds_dir)
    seed_index = build_seed_index(seed_lists)
    entries = load_game_records(games_path, seed_index)
    selected_games = select_and_export_examples(entries)
    overall = compute_overall_stats(entries, source_name=games_path.name)

    report_payload = {
        "title": title,
        "overall": overall,
        "games": selected_games,
    }
    html = render_report_html(report_payload)

    if str(out_path) != "/dev/null":
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return report_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a standalone Chinese interactive analytics report for autonomous BalatroZero runs."
    )
    parser.add_argument(
        "--games",
        type=Path,
        required=True,
        help="Path to autonomous arena tapes JSONL(.gz) file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output standalone HTML report path.",
    )
    parser.add_argument(
        "--seeds",
        type=Path,
        default=None,
        help="Optional explicit seed list JSON file for ordering.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=DEFAULT_TITLE,
        help="Custom report page title.",
    )
    args = parser.parse_args(argv)

    payload = build_autonomous_report(
        games_path=args.games,
        out_path=args.out,
        seeds_path=args.seeds,
        title=args.title,
    )
    ov = payload["overall"]
    games = payload["games"]
    print(
        f"[OK] Wrote {args.out} ({args.out.stat().st_size} bytes) | "
        f"total={ov['total']} wins={ov['wins']} losses={ov['losses']} errors={ov['errors']} "
        f"win_rate={ov['win_rate'] * 100:.1f}% | examples={len(games)}"
    )
    for idx, g in enumerate(games, 1):
        print(
            f"  [{idx}] {g['role_label']}: id={g['id']} seed={g['seed']} "
            f"won={g['won']} ante={g['summary']['final_ante']}/8 steps={g['summary']['steps']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
