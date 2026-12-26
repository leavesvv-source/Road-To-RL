#!/usr/bin/env python3
"""Build offline Chinese replay reports and independently audit stage4 panel tapes.

Usage:
    .venv/bin/python -m stage4.replays --root results/stage4
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from jackdaw.core.game import Game

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage2.watch import build_autonomous_report  # noqa: E402

ARMS: tuple[str, ...] = ("base", "econ", "build", "both")
ARM_TITLES: dict[str, str] = {
    "base": "蓝牌金注 · 消融组：原版输入 · 自主对局回放",
    "econ": "蓝牌金注 · 消融组：经济特征 · 自主对局回放",
    "build": "蓝牌金注 · 消融组：构筑特征 · 自主对局回放",
    "both": "蓝牌金注 · 消融组：经济＋构筑 · 自主对局回放",
}
DEFAULT_SEEDS_PATH = ROOT / "results" / "stage2" / "pilot_seeds.json"
DEFAULT_REPLAY_DIR = ROOT / "replay"
CHECK_AUTONOMOUS = ROOT / ".checks" / "check_autonomous.py"
VIEW_KEY = 17
FIRST_EXIT_ANTES: tuple[int, ...] = (2, 3, 4, 5)
PAIRED_EXIT_INDICES: tuple[int, ...] = (1, 3, 6, 9)
SHOP_ACTION_KEYS: tuple[str, ...] = ("OpenBooster", "RedeemVoucher", "Reroll")


def _load_pilot_seeds(seeds_path: Path) -> list[str]:
    if not seeds_path.is_file():
        raise FileNotFoundError(f"Pilot seeds file not found: {seeds_path}")
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, str) for s in seeds):
        raise ValueError(f"Invalid seed list in {seeds_path}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds found in {seeds_path}")
    return seeds


def _summarize_exit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "mean_cash": None,
            "prop_ge25": None,
            "prop_eternal": None,
            "prop_rental": None,
            "prop_perishable": None,
            "mean_ante": None,
        }
    return {
        "n": n,
        "mean_cash": round(statistics.mean(r["cash"] for r in rows), 4),
        "prop_ge25": round(statistics.mean(r["ge25"] for r in rows), 4),
        "prop_eternal": round(statistics.mean(r["eternal"] for r in rows), 4),
        "prop_rental": round(statistics.mean(r["rental"] for r in rows), 4),
        "prop_perishable": round(statistics.mean(r["perishable"] for r in rows), 4),
        "mean_ante": round(statistics.mean(r["ante"] for r in rows), 4),
    }


def _audit_arm_tapes(
    arm: str,
    games_path: Path,
    summary_path: Path,
    pilot_seed_set: set[str],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    if not games_path.is_file():
        raise FileNotFoundError(f"[{arm}] Missing games file: {games_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"[{arm}] Missing summary file: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"[{arm}] Invalid summary.json: {summary_path}")

    t0 = time.monotonic()
    exits_by_seed: dict[str, list[dict[str, Any]]] = {}
    all_exit_rows: list[dict[str, Any]] = []
    first_exit_by_ante: dict[int, list[dict[str, Any]]] = {a: [] for a in FIRST_EXIT_ANTES}
    shop_action_counts = {k: 0 for k in SHOP_ACTION_KEYS}

    n = 0
    wins = 0
    losses = 0
    blinds_vals: list[int] = []
    non_shop_next_round = 0
    games_with_exit = 0

    with gzip.open(games_path, "rt", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"[{arm}] Line {line_idx} is not a JSON object")
            if rec.get("error") is not None:
                raise ValueError(f"[{arm}] Record {rec.get('id')} has error: {rec.get('error')!r}")

            seed = str(rec.get("seed", ""))
            if not seed:
                raise ValueError(f"[{arm}] Line {line_idx} missing seed")
            if seed not in pilot_seed_set:
                raise ValueError(f"[{arm}] Seed {seed!r} is not in allowed pilot seeds")
            if seed in exits_by_seed:
                raise ValueError(f"[{arm}] Duplicate seed {seed!r} in {games_path}")

            tape = rec.get("tape")
            if not isinstance(tape, list):
                raise ValueError(f"[{arm}] Record {rec.get('id')} missing tape list")

            back = rec["back"]
            stake = int(rec["stake"])
            g = Game.new(back, stake, seed)
            rows: list[dict[str, Any]] = []
            seen_first_ante: set[int] = set()

            for step_idx, action in enumerate(tape):
                if not isinstance(action, list) or not action:
                    raise ValueError(f"[{arm}] Invalid action at seed={seed} step={step_idx}: {action!r}")
                kind = action[0]
                if kind in shop_action_counts:
                    shop_action_counts[kind] += 1
                if kind == "NextRound":
                    phase_now = getattr(g.phase, "value", str(g.phase))
                    if phase_now != "shop":
                        non_shop_next_round += 1
                    pv = g.player_view(VIEW_KEY)
                    jokers = pv.get("jokers") or []
                    cash = int(g.dollars)
                    ante = int(g.ante)
                    row = {
                        "cash": cash,
                        "ge25": int(cash >= 25),
                        "eternal": int(any(bool(j["stickers"]["eternal"]) for j in jokers)),
                        "rental": int(any(bool(j["stickers"]["rental"]) for j in jokers)),
                        "perishable": int(any(bool(j["stickers"]["perishable"]) for j in jokers)),
                        "ante": ante,
                    }
                    rows.append(row)
                    all_exit_rows.append(row)
                    if ante in first_exit_by_ante and ante not in seen_first_ante:
                        seen_first_ante.add(ante)
                        first_exit_by_ante[ante].append(row)
                g.step(action)

            actual_hash = g.state_hash()
            expected_hash = rec.get("final_state_hash")
            if actual_hash != expected_hash:
                raise ValueError(
                    f"[{arm}] final_state_hash mismatch seed={seed} id={rec.get('id')}: "
                    f"actual={actual_hash} != expected={expected_hash}"
                )

            final_phase = getattr(g.phase, "value", str(g.phase))
            real_win = (final_phase == "round_eval") and (int(g.ante) >= 9) and bool(g.won)
            end_reason = rec.get("end_reason")
            if end_reason == "won":
                if not real_win:
                    raise ValueError(
                        f"[{arm}] False win seed={seed} id={rec.get('id')}: "
                        f"phase={final_phase!r} ante={g.ante} g.won={bool(g.won)}"
                    )
                wins += 1
            elif end_reason == "lost":
                if real_win or final_phase != "game_over":
                    raise ValueError(
                        f"[{arm}] Loss status mismatch seed={seed} id={rec.get('id')}: "
                        f"phase={final_phase!r} ante={g.ante} g.won={bool(g.won)}"
                    )
                losses += 1
            else:
                raise ValueError(f"[{arm}] Unexpected end_reason={end_reason!r} seed={seed} id={rec.get('id')}")

            if "g_won" in rec and bool(rec["g_won"]) != bool(g.won):
                raise ValueError(f"[{arm}] g_won mismatch seed={seed}: rec={rec['g_won']} != {bool(g.won)}")
            if "final_phase" in rec and rec["final_phase"] != final_phase:
                raise ValueError(
                    f"[{arm}] final_phase mismatch seed={seed}: rec={rec['final_phase']!r} != {final_phase!r}"
                )

            blinds_beaten = int(g.round) if real_win else max(0, int(g.round) - 1)
            rec_blinds = int(rec["blinds"])
            if blinds_beaten != rec_blinds:
                raise ValueError(
                    f"[{arm}] blinds mismatch seed={seed} id={rec.get('id')}: "
                    f"replayed={blinds_beaten} != recorded={rec_blinds} (g.round={g.round}, phase={final_phase!r})"
                )
            blinds_vals.append(blinds_beaten)

            exits_by_seed[seed] = rows
            if rows:
                games_with_exit += 1
            n += 1

    if set(exits_by_seed) != pilot_seed_set:
        missing = len(pilot_seed_set - set(exits_by_seed))
        raise ValueError(f"[{arm}] Seed set mismatch vs pilot_seeds: n={n}, expected={len(pilot_seed_set)}, missing={missing}")

    mean_blinds = round(sum(blinds_vals) / n, 6) if n else 0.0

    # Verify summary.json counts / wins / mean_blinds exactly.
    if summary.get("n") != n:
        raise ValueError(f"[{arm}] summary.json n mismatch: summary={summary.get('n')} != replayed={n}")
    if summary.get("wins") != wins:
        raise ValueError(f"[{arm}] summary.json wins mismatch: summary={summary.get('wins')} != replayed={wins}")
    if summary.get("losses") != losses:
        raise ValueError(f"[{arm}] summary.json losses mismatch: summary={summary.get('losses')} != replayed={losses}")
    if summary.get("errors", 0) != 0:
        raise ValueError(f"[{arm}] summary.json errors != 0: {summary.get('errors')}")
    if summary.get("truncations", 0) != 0:
        raise ValueError(f"[{arm}] summary.json truncations != 0: {summary.get('truncations')}")
    if "verified_count" in summary and summary["verified_count"] != n:
        raise ValueError(
            f"[{arm}] summary.json verified_count mismatch: summary={summary['verified_count']} != {n}"
        )
    if float(summary.get("mean_blinds")) != mean_blinds:
        raise ValueError(
            f"[{arm}] summary.json mean_blinds mismatch: summary={summary.get('mean_blinds')} != replayed={mean_blinds}"
        )

    shop_departures = len(all_exit_rows)
    per_100_shop = {
        k: round(100.0 * shop_action_counts[k] / shop_departures, 4) if shop_departures else 0.0
        for k in SHOP_ACTION_KEYS
    }

    arm_audit: dict[str, Any] = {
        "games_path": str(games_path),
        "summary_path": str(summary_path),
        "n": n,
        "wins": wins,
        "losses": losses,
        "errors": 0,
        "truncations": 0,
        "real_wins": wins,
        "hash_verified": n,
        "hash_mismatches": 0,
        "win_mismatches": 0,
        "blinds_mismatches": 0,
        "win_rate": round(wins / n, 6) if n else 0.0,
        "mean_blinds": mean_blinds,
        "summary_mean_blinds": summary["mean_blinds"],
        "games_with_exit": games_with_exit,
        "shop_departures": shop_departures,
        "non_shop_next_round": non_shop_next_round,
        "shop_actions": {
            "counts": shop_action_counts,
            "per_100_shop": per_100_shop,
        },
        "all_exits": _summarize_exit_rows(all_exit_rows),
        "first_exit_ante": {
            str(ante): _summarize_exit_rows(first_exit_by_ante[ante]) for ante in FIRST_EXIT_ANTES
        },
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    return arm_audit, exits_by_seed


def _build_and_check_html(
    arm: str,
    games_path: Path,
    out_html: Path,
    seeds_path: Path,
    expected_n: int,
    expected_wins: int,
    expected_losses: int,
) -> dict[str, Any]:
    title = ARM_TITLES[arm]
    # Pass an empty seeds_dir so stage2.watch never touches results/stage2/test_seeds.json.
    with tempfile.TemporaryDirectory() as empty_dir:
        payload = build_autonomous_report(
            games_path=games_path,
            out_path=out_html,
            seeds_path=seeds_path,
            seeds_dir=Path(empty_dir),
            title=title,
        )

    ov = payload["overall"]
    if (
        ov["total"] != expected_n
        or ov["wins"] != expected_wins
        or ov["losses"] != expected_losses
        or ov["errors"] != 0
    ):
        raise RuntimeError(
            f"[{arm}] HTML report overall mismatch: {ov} != "
            f"(n={expected_n}, wins={expected_wins}, losses={expected_losses}, errors=0)"
        )

    if not CHECK_AUTONOMOUS.is_file():
        raise FileNotFoundError(f"Missing check script: {CHECK_AUTONOMOUS}")
    proc = subprocess.run(
        [sys.executable, str(CHECK_AUTONOMOUS), str(out_html)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    check_line = (proc.stdout or "").strip()
    if proc.returncode != 0 or "PASS " not in check_line:
        raise RuntimeError(
            f"[{arm}] check_autonomous.py FAILED for {out_html} (rc={proc.returncode}): "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )

    examples = [
        {
            "role_label": g["role_label"],
            "id": g["id"],
            "seed": g["seed"],
            "won": g["won"],
            "final_ante": g["summary"]["final_ante"],
            "steps": g["summary"]["steps"],
        }
        for g in payload["games"]
    ]
    return {
        "html_path": str(out_html),
        "html_title": title,
        "html_bytes": out_html.stat().st_size,
        "check_autonomous": check_line,
        "html_examples": examples,
    }


def _summarize_paired_common(
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    arms: tuple[str, ...],
) -> dict[str, Any]:
    def _group(items: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
        common = sorted(set.intersection(*(set(items[a]) for a in arms)))
        res: dict[str, Any] = {"n": len(common)}
        for a in arms:
            res[a] = _summarize_exit_rows([items[a][s] for s in common])
            res[a].pop("n", None)
        return res

    out: dict[str, Any] = {}
    for ante in FIRST_EXIT_ANTES:
        per_arm = {
            a: {
                s: next(row for row in exits if row["ante"] == ante)
                for s, exits in pools[a].items()
                if any(row["ante"] == ante for row in exits)
            }
            for a in arms
        }
        out[f"first_exit_ante{ante}"] = _group(per_arm)

    for idx in PAIRED_EXIT_INDICES:
        per_arm = {
            a: {s: exits[idx - 1] for s, exits in pools[a].items() if len(exits) >= idx}
            for a in arms
        }
        out[f"exit{idx}"] = _group(per_arm)
    return out


def run(root: Path, replay_dir: Path, seeds_path: Path) -> dict[str, Any]:
    t_start = time.monotonic()
    pilot_seeds = _load_pilot_seeds(seeds_path)
    pilot_seed_set = set(pilot_seeds)

    by_arm: dict[str, Any] = {}
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for arm in ARMS:
        panel_dir = root / arm / "panel"
        games_path = panel_dir / "games.jsonl.gz"
        summary_path = panel_dir / "summary.json"
        out_html = replay_dir / f"ablation-{arm}.html"

        arm_audit, exits_by_seed = _audit_arm_tapes(arm, games_path, summary_path, pilot_seed_set)
        html_info = _build_and_check_html(
            arm=arm,
            games_path=games_path,
            out_html=out_html,
            seeds_path=seeds_path,
            expected_n=arm_audit["n"],
            expected_wins=arm_audit["wins"],
            expected_losses=arm_audit["losses"],
        )
        arm_audit.update(html_info)
        by_arm[arm] = arm_audit
        pools[arm] = exits_by_seed

        ps = arm_audit["shop_actions"]["per_100_shop"]
        print(
            f"[OK] {arm}: n={arm_audit['n']} wins={arm_audit['wins']} "
            f"mean_blinds={arm_audit['mean_blinds']:.6f} "
            f"per100(B/V/R)={ps['OpenBooster']:.2f}/{ps['RedeemVoucher']:.2f}/{ps['Reroll']:.2f} "
            f"check={html_info['check_autonomous']} out={out_html}"
        )

    paired_common = _summarize_paired_common(pools, ARMS)

    audit = {
        "root": str(root),
        "arms": list(ARMS),
        "view_key": VIEW_KEY,
        "pilot_seeds_path": str(seeds_path),
        "pilot_seeds_count": len(pilot_seeds),
        "all_verified": True,
        "total_elapsed_s": round(time.monotonic() - t_start, 3),
        "by_arm": by_arm,
        "paired_common": paired_common,
    }

    audit_path = root / "replay_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {audit_path} ({audit_path.stat().st_size} bytes) in {audit['total_elapsed_s']:.2f}s")
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build offline Chinese replay HTMLs and independently audit stage4 panel tapes."
    )
    parser.add_argument("--root", type=Path, required=True, help="Stage4 results root (e.g. results/stage4).")
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=DEFAULT_REPLAY_DIR,
        help="Output directory for ablation-{arm}.html reports (default: replay/).",
    )
    parser.add_argument(
        "--seeds",
        type=Path,
        default=DEFAULT_SEEDS_PATH,
        help="Allowed pilot seed list JSON (default: results/stage2/pilot_seeds.json).",
    )
    args = parser.parse_args(argv)
    run(args.root, args.replay_dir, args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
