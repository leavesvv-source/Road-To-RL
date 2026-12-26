#!/usr/bin/env python3
"""Read-only QA for Stage 4 1M-step checkpoints, evals, and panels under results/stage4/{base,econ,build,both}."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

import torch

ROOT = Path("results/stage4")
DEV_SEEDS_PATH = Path("results/stage2/dev_seeds.json")
PILOT_SEEDS_PATH = Path("results/stage2/pilot_seeds.json")
ARMS = ("base", "econ", "build", "both")
STEP_EVERY = 50_000
TARGET_STEPS = 1_000_000
EXPECTED_STEPS = [STEP_EVERY * i for i in range(1, TARGET_STEPS // STEP_EVERY + 1)]

RESUME_RE = re.compile(r"^resume_(\d{7})\.pt$")
POLICY_RE = re.compile(r"^policy_(\d{7})\.pt$")
EVAL_RE = re.compile(r"^eval_(\d{7})$")

REQUIRED_RESUME_KEYS = {
    "version",
    "step",
    "model_state",
    "optimizer_state",
    "rng_state",
    "novelty_counts",
    "novelty_init_meta",
    "counters",
    "seed_cursor",
    "config",
}
REQUIRED_COUNTERS = {
    "training_steps",
    "collected_steps",
    "updates",
    "episodes",
    "wins",
    "losses",
    "truncated",
    "blinds",
    "ante_sum",
    "reward",
    "env_reward",
    "blind_reward",
    "win_reward",
    "explore_bonus",
    "elapsed_sec",
    "last_checkpoint_step",
}
MONO_COUNTERS = (
    "training_steps",
    "collected_steps",
    "updates",
    "episodes",
    "blinds",
    "ante_sum",
    "elapsed_sec",
)
REQUIRED_RNG_KEYS = ("python", "numpy", "torch_cpu", "torch_cuda", "torch_cuda_all", "update_rng")


def fail(msg: str) -> None:
    raise AssertionError(msg)


def load_ordered_seeds(path: Path, label: str) -> list[str]:
    if not path.is_file():
        fail(f"{label}: missing seed file {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        fail(f"{label}: expected non-empty list in {path}")
    if not all(isinstance(s, str) and s for s in data):
        fail(f"{label}: all seeds in {path} must be non-empty strings")
    if len(set(data)) != len(data):
        fail(f"{label}: duplicate seeds in {path}")
    return data


def check_finite_state(state: dict, label: str) -> None:
    if not isinstance(state, dict) or not state:
        fail(f"{label}: empty or non-dict state")
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            fail(f"{label}[{k}]: expected Tensor, got {type(v).__name__}")
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):
            fail(f"{label}[{k}]: contains non-finite values")


def state_signature(state: dict) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    return {k: (tuple(v.shape), v.dtype) for k, v in state.items()}


def format_widths(sig: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> str:
    parts = []
    for k in sorted(sig):
        shape, _dtype = sig[k]
        if k.endswith(".weight") and (k.startswith("scorer.mlp.0.") or k.startswith("value_head.0.") or k.endswith("_emb.weight")):
            parts.append(f"{k}={shape}")
    return ", ".join(parts) if parts else f"{len(sig)} tensors"


def check_game_dir(
    game_dir: Path,
    label: str,
    expected_seeds: list[str],
    expected_seeds_name: str,
    expected_policy_name: str,
) -> str:
    games_path = game_dir / "games.jsonl.gz"
    summary_path = game_dir / "summary.json"
    if not games_path.is_file():
        fail(f"{label}: missing {games_path}")
    if not summary_path.is_file():
        fail(f"{label}: missing {summary_path}")

    try:
        with gzip.open(games_path, "rt", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    except (OSError, gzip.BadGzipFile, json.JSONDecodeError) as exc:
        fail(f"{label}: failed reading {games_path}: {exc}")

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"{label}: failed reading {summary_path}: {exc}")

    if not isinstance(summary, dict):
        fail(f"{label}: summary.json is not a dict")

    expected_n = len(expected_seeds)
    if len(rows) != expected_n:
        fail(f"{label}: game count {len(rows)} != expected {expected_n}")

    seeds: list[str] = []
    verified_count = 0
    error_count = 0
    wins = 0
    losses = 0
    truncations = 0
    blinds_vals: list[float] = []
    ante_vals: list[float] = []

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            fail(f"{label}: row {idx} is not a dict")
        seed = row.get("seed")
        if not isinstance(seed, str) or not seed:
            fail(f"{label}: row {idx} has invalid seed {seed!r}")
        seeds.append(seed)
        if row.get("verified") is True:
            verified_count += 1
        if row.get("error") is not None:
            error_count += 1
        end_reason = row.get("end_reason")
        if end_reason == "won":
            wins += 1
        elif end_reason == "lost":
            losses += 1
        elif end_reason == "truncated":
            truncations += 1
        blinds = row.get("blinds")
        ante = row.get("ante")
        if isinstance(blinds, (int, float)) and not isinstance(blinds, bool):
            blinds_vals.append(float(blinds))
        if isinstance(ante, (int, float)) and not isinstance(ante, bool):
            ante_vals.append(float(ante))

    if len(set(seeds)) != len(seeds):
        fail(f"{label}: duplicate seeds in games.jsonl.gz")
    if set(seeds) != set(expected_seeds):
        missing = sorted(set(expected_seeds) - set(seeds))
        extra = sorted(set(seeds) - set(expected_seeds))
        fail(f"{label}: seed set mismatch (missing={len(missing)}, extra={len(extra)})")
    if seeds != expected_seeds:
        fail(f"{label}: seed order mismatch vs {expected_seeds_name}")
    if verified_count != expected_n:
        fail(f"{label}: verified games {verified_count} != expected {expected_n}")
    if error_count != 0:
        fail(f"{label}: found {error_count} games with non-null error")

    if summary.get("n") != expected_n:
        fail(f"{label}: summary.n={summary.get('n')!r} != {expected_n}")
    if summary.get("verified_count") != expected_n:
        fail(f"{label}: summary.verified_count={summary.get('verified_count')!r} != {expected_n}")
    if summary.get("unverified_count") != 0:
        fail(f"{label}: summary.unverified_count={summary.get('unverified_count')!r} != 0")
    if summary.get("errors") != 0:
        fail(f"{label}: summary.errors={summary.get('errors')!r} != 0")
    error_records = summary.get("error_records")
    if error_records is not None and error_records != []:
        fail(f"{label}: summary.error_records is non-empty ({len(error_records)})")

    sum_wins = summary.get("wins")
    sum_losses = summary.get("losses")
    sum_trunc = summary.get("truncations")
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (sum_wins, sum_losses, sum_trunc)):
        fail(f"{label}: summary wins/losses/truncations must be ints")
    if sum_wins + sum_losses + sum_trunc != expected_n:
        fail(f"{label}: summary outcome counts {sum_wins}+{sum_losses}+{sum_trunc} != {expected_n}")
    if sum_wins != wins:
        fail(f"{label}: summary.wins={sum_wins} != games wins={wins}")
    if sum_losses != losses:
        fail(f"{label}: summary.losses={sum_losses} != games losses={losses}")
    if sum_trunc != truncations:
        fail(f"{label}: summary.truncations={sum_trunc} != games truncations={truncations}")

    if len(blinds_vals) == expected_n and "mean_blinds" in summary:
        mean_blinds = sum(blinds_vals) / expected_n
        if not math.isclose(float(summary["mean_blinds"]), mean_blinds, rel_tol=1e-6, abs_tol=1e-6):
            fail(f"{label}: summary.mean_blinds={summary['mean_blinds']} != {mean_blinds:.6f}")
    if len(ante_vals) == expected_n and "mean_ante" in summary:
        mean_ante = sum(ante_vals) / expected_n
        if not math.isclose(float(summary["mean_ante"]), mean_ante, rel_tol=1e-6, abs_tol=1e-6):
            fail(f"{label}: summary.mean_ante={summary['mean_ante']} != {mean_ante:.6f}")

    scfg = summary.get("config")
    if not isinstance(scfg, dict):
        fail(f"{label}: summary.config is not a dict")
    if scfg.get("verify") is not True:
        fail(f"{label}: summary.config.verify={scfg.get('verify')!r} != True")
    seeds_cfg = scfg.get("seeds")
    if not isinstance(seeds_cfg, str) or Path(seeds_cfg).name != expected_seeds_name:
        fail(f"{label}: summary.config.seeds={seeds_cfg!r} does not reference {expected_seeds_name!r}")
    bc_cfg = scfg.get("bc_checkpoint")
    if not isinstance(bc_cfg, str) or Path(bc_cfg).name != expected_policy_name:
        fail(f"{label}: summary.config.bc_checkpoint={bc_cfg!r} does not reference {expected_policy_name!r}")

    return f"{label}: n={expected_n}, verified={verified_count}, W/L/T={wins}/{losses}/{truncations}"


def check_arm(
    arm: str,
    root: Path,
    final: bool,
    dev_seeds: list[str],
    dev_seeds_name: str,
    pilot_seeds: list[str],
    pilot_seeds_name: str,
) -> tuple[dict[str, tuple[tuple[int, ...], torch.dtype]] | None, int, int, int, list[str]]:
    arm_dir = root / arm
    if not arm_dir.is_dir():
        if final:
            fail(f"{arm}: missing directory {arm_dir}")
        return None, 0, 0, 0, [f"{arm}: pending (missing directory)"]

    resumes = {int(m.group(1)): p for p in arm_dir.iterdir() if p.is_file() and (m := RESUME_RE.match(p.name))}
    policies = {int(m.group(1)): p for p in arm_dir.iterdir() if p.is_file() and (m := POLICY_RE.match(p.name))}
    evals = {int(m.group(1)): p for p in arm_dir.iterdir() if p.is_dir() and (m := EVAL_RE.match(p.name))}
    panel_dir = arm_dir / "panel"
    has_panel = panel_dir.is_dir()

    if set(resumes) != set(policies):
        fail(
            f"{arm}: mismatched resume/policy steps: "
            f"resume_only={sorted(set(resumes) - set(policies))}, "
            f"policy_only={sorted(set(policies) - set(resumes))}"
        )

    steps = sorted(resumes)
    eval_steps = sorted(evals)

    if final:
        if steps != EXPECTED_STEPS:
            fail(f"{arm}: --final requires {len(EXPECTED_STEPS)} checkpoints {EXPECTED_STEPS}, got {steps}")
        if eval_steps != EXPECTED_STEPS:
            fail(f"{arm}: --final requires {len(EXPECTED_STEPS)} eval dirs {EXPECTED_STEPS}, got {eval_steps}")
        if not has_panel:
            fail(f"{arm}: --final requires panel directory {panel_dir}")
    else:
        for s in steps:
            if s not in EXPECTED_STEPS:
                fail(f"{arm}: unexpected checkpoint step {s} (expected multiples of {STEP_EVERY} up to {TARGET_STEPS})")
        expected_prefix = EXPECTED_STEPS[: len(steps)]
        if steps != expected_prefix:
            fail(f"{arm}: non-contiguous checkpoint steps {steps}, expected prefix {expected_prefix}")
        for s in eval_steps:
            if s not in EXPECTED_STEPS:
                fail(f"{arm}: unexpected eval step {s} (expected multiples of {STEP_EVERY} up to {TARGET_STEPS})")
            if s not in resumes:
                fail(f"{arm}: eval_{s:07d} present without matching checkpoint")
        if has_panel and TARGET_STEPS not in resumes:
            fail(f"{arm}: panel directory present without final {TARGET_STEPS:07d} checkpoint")
        if not steps:
            return None, 0, 0, 0, [f"{arm}: pending (no checkpoints)"]

    prev_cursor = -1
    prev_counters: dict | None = None
    arm_sig: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None
    notes: list[str] = []

    for step in steps:
        rp, pp = resumes[step], policies[step]
        tag = f"{arm}@{step:07d}"
        ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        pol = torch.load(pp, map_location="cpu", weights_only=False)

        if not isinstance(ckpt, dict):
            fail(f"{tag}: resume checkpoint is not a dict")
        missing = REQUIRED_RESUME_KEYS - set(ckpt)
        if missing:
            fail(f"{tag}: resume missing keys {sorted(missing)}")
        if ckpt["version"] != 1:
            fail(f"{tag}: unexpected version {ckpt['version']!r}")
        if ckpt["step"] != step:
            fail(f"{tag}: step mismatch ({ckpt['step']} != {step})")

        if not isinstance(pol, dict) or "model_state" not in pol:
            fail(f"{tag}: policy checkpoint must be a dict containing 'model_state'")

        # Config: internal config.arm is always 'plain' for Stage 4 variants.
        cfg = ckpt["config"]
        if not isinstance(cfg, dict):
            fail(f"{tag}: config is not a dict")
        if cfg.get("arm") != "plain":
            fail(f"{tag}: config.arm={cfg.get('arm')!r} != 'plain'")
        if cfg.get("steps") != TARGET_STEPS:
            fail(f"{tag}: config.steps={cfg.get('steps')!r} != {TARGET_STEPS}")
        if cfg.get("checkpoint_every") != STEP_EVERY:
            fail(f"{tag}: config.checkpoint_every={cfg.get('checkpoint_every')!r} != {STEP_EVERY}")
        if "out" in cfg and (not isinstance(cfg["out"], str) or not cfg["out"]):
            fail(f"{tag}: invalid config.out={cfg.get('out')!r}")

        # Counters.
        ctr = ckpt["counters"]
        if not isinstance(ctr, dict):
            fail(f"{tag}: counters is not a dict")
        missing_ctr = REQUIRED_COUNTERS - set(ctr)
        if missing_ctr:
            fail(f"{tag}: counters missing keys {sorted(missing_ctr)}")
        if ctr["training_steps"] != step or ctr["last_checkpoint_step"] != step:
            fail(f"{tag}: counter step mismatch: {ctr['training_steps']}, {ctr['last_checkpoint_step']} vs {step}")
        if ctr["collected_steps"] < step:
            fail(f"{tag}: collected_steps {ctr['collected_steps']} < {step}")
        if ctr["updates"] <= 0:
            fail(f"{tag}: updates={ctr['updates']} <= 0")
        if ctr["episodes"] != ctr["wins"] + ctr["losses"] + ctr["truncated"]:
            fail(f"{tag}: episode count mismatch {ctr['episodes']} vs {ctr['wins']}+{ctr['losses']}+{ctr['truncated']}")
        if ctr["elapsed_sec"] <= 0:
            fail(f"{tag}: elapsed_sec={ctr['elapsed_sec']} <= 0")
        if not math.isclose(ctr["env_reward"], ctr["blind_reward"] + ctr["win_reward"], rel_tol=1e-9, abs_tol=1e-9):
            fail(f"{tag}: env_reward != blind_reward + win_reward")
        if not math.isclose(ctr["reward"], ctr["env_reward"] + ctr["explore_bonus"], rel_tol=1e-9, abs_tol=1e-9):
            fail(f"{tag}: reward != env_reward + explore_bonus")
        if ctr["explore_bonus"] != 0.0:
            fail(f"{tag}: explore_bonus={ctr['explore_bonus']} != 0.0 (no explore allowed in Stage 4)")
        if prev_counters is not None:
            for k in MONO_COUNTERS:
                if ctr[k] < prev_counters[k]:
                    fail(f"{tag}: counter {k} decreased ({prev_counters[k]} -> {ctr[k]})")
        prev_counters = ctr

        # Monotonic seed cursor.
        cursor = ckpt["seed_cursor"]
        if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
            fail(f"{tag}: invalid seed_cursor={cursor!r}")
        if cursor <= prev_cursor:
            fail(f"{tag}: seed_cursor not strictly monotonic ({prev_cursor} -> {cursor})")
        if cursor < ctr["episodes"]:
            fail(f"{tag}: seed_cursor {cursor} < episodes {ctr['episodes']}")
        prev_cursor = cursor

        # Finite model params, critic presence, exact policy == scorer match.
        ms = ckpt["model_state"]
        ps = pol["model_state"]
        check_finite_state(ms, f"{tag}.model_state")
        check_finite_state(ps, f"{tag}.policy.model_state")

        critic_keys = [k for k in ms if k.startswith("value_head.")]
        if not critic_keys:
            fail(f"{tag}: missing critic parameters (value_head.*)")
        scorer_map = {k[len("scorer.") :]: v for k, v in ms.items() if k.startswith("scorer.")}
        if not scorer_map:
            fail(f"{tag}: missing scorer parameters (scorer.*)")
        if set(scorer_map) != set(ps):
            fail(f"{tag}: policy/scorer keys mismatch: {sorted(set(scorer_map) ^ set(ps))}")
        for k, sv in scorer_map.items():
            pv = ps[k]
            if sv.dtype != pv.dtype or sv.shape != pv.shape or not torch.equal(sv, pv):
                fail(f"{tag}: policy[{k}] != scorer[{k}]")

        # Track shape/dtype signature across steps within this arm (any width allowed).
        curr_sig = state_signature(ms)
        if arm_sig is None:
            arm_sig = curr_sig
        elif curr_sig != arm_sig:
            diffs = [
                f"{k}: {arm_sig.get(k)} != {curr_sig.get(k)}"
                for k in sorted(set(arm_sig) | set(curr_sig))
                if arm_sig.get(k) != curr_sig.get(k)
            ]
            fail(f"{tag}: model_state shape/dtype changed within arm {arm}: {', '.join(diffs[:5])}")

        # Optimizer state matches all model params (including critic) and is finite.
        opt = ckpt["optimizer_state"]
        if not isinstance(opt, dict) or "state" not in opt or "param_groups" not in opt:
            fail(f"{tag}: malformed optimizer_state")
        groups = opt["param_groups"]
        if not isinstance(groups, list) or not groups:
            fail(f"{tag}: empty optimizer param_groups")
        param_ids = [pid for g in groups for pid in g.get("params", [])]
        if len(param_ids) != len(ms):
            fail(f"{tag}: optimizer param count {len(param_ids)} != model_state count {len(ms)}")
        if len(set(param_ids)) != len(param_ids):
            fail(f"{tag}: duplicate parameter ids in optimizer param_groups")
        opt_state = opt["state"]
        if len(opt_state) != len(ms):
            fail(f"{tag}: optimizer state entries {len(opt_state)} != model_state count {len(ms)}")
        for pid, param in zip(param_ids, ms.values()):
            st = opt_state.get(pid)
            if not isinstance(st, dict):
                fail(f"{tag}: optimizer missing state for param id {pid}")
            for field in ("step", "exp_avg", "exp_avg_sq"):
                t = st.get(field)
                if not isinstance(t, torch.Tensor):
                    fail(f"{tag}: optimizer[{pid}].{field} is not a Tensor")
                if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                    fail(f"{tag}: optimizer[{pid}].{field} has non-finite values")
            if float(st["step"].item()) <= 0:
                fail(f"{tag}: optimizer[{pid}].step={st['step'].item()} <= 0")
            if st["exp_avg"].shape != param.shape or st["exp_avg_sq"].shape != param.shape:
                fail(f"{tag}: optimizer[{pid}] moment shape mismatch vs {tuple(param.shape)}")

        # RNG state including CUDA RNG.
        rng = ckpt["rng_state"]
        if not isinstance(rng, dict):
            fail(f"{tag}: rng_state is not a dict")
        missing_rng = [k for k in REQUIRED_RNG_KEYS if k not in rng]
        if missing_rng:
            fail(f"{tag}: rng_state missing keys {missing_rng}")
        cuda_rng = rng["torch_cuda"]
        cuda_all = rng["torch_cuda_all"]
        if not (isinstance(cuda_rng, torch.Tensor) and cuda_rng.dtype == torch.uint8 and cuda_rng.numel() > 0):
            fail(f"{tag}: invalid rng_state.torch_cuda")
        if not (isinstance(cuda_all, list) and cuda_all):
            fail(f"{tag}: invalid rng_state.torch_cuda_all")
        for i, t in enumerate(cuda_all):
            if not (isinstance(t, torch.Tensor) and t.dtype == torch.uint8 and t.numel() > 0):
                fail(f"{tag}: invalid rng_state.torch_cuda_all[{i}]")
        if not torch.equal(cuda_rng, cuda_all[0]):
            fail(f"{tag}: rng_state.torch_cuda != torch_cuda_all[0]")

        # No explore allowed in Stage 4.
        nc = ckpt["novelty_counts"]
        meta = ckpt["novelty_init_meta"]
        if not isinstance(meta, dict):
            fail(f"{tag}: novelty_init_meta is not a dict")
        if meta.get("mode") != "disabled":
            fail(f"{tag}: novelty_init_meta.mode={meta.get('mode')!r} != 'disabled'")
        if not isinstance(nc, list) or len(nc) != 0:
            fail(f"{tag}: expected empty novelty_counts, got {type(nc).__name__} len={len(nc) if hasattr(nc, '__len__') else '?'}")

        notes.append(
            f"{tag}: cursor={cursor}, ep={ctr['episodes']}, upd={ctr['updates']}, "
            f"opt_step={int(opt_state[param_ids[0]]['step'].item())}, novelty=disabled"
        )

    for step in eval_steps:
        notes.append(
            check_game_dir(
                evals[step],
                f"{arm}@eval_{step:07d}",
                dev_seeds,
                dev_seeds_name,
                f"policy_{step:07d}.pt",
            )
        )

    panel_count = 0
    if has_panel:
        notes.append(
            check_game_dir(
                panel_dir,
                f"{arm}@panel",
                pilot_seeds,
                pilot_seeds_name,
                f"policy_{TARGET_STEPS:07d}.pt",
            )
        )
        panel_count = 1

    return arm_sig, len(steps), len(eval_steps), panel_count, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Require all 4*20 checkpoints, 4*20 evals, and 4 panels.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Stage 4 directory (default: results/stage4).")
    parser.add_argument("--dev-seeds", type=Path, default=DEV_SEEDS_PATH, help="Ordered dev seeds JSON.")
    parser.add_argument("--pilot-seeds", type=Path, default=PILOT_SEEDS_PATH, help="Ordered pilot seeds JSON.")
    args = parser.parse_args()

    mode = "final" if args.final else "partial"
    try:
        if not args.root.is_dir():
            fail(f"missing root directory {args.root}")
        dev_seeds = load_ordered_seeds(args.dev_seeds, "dev_seeds")
        pilot_seeds = load_ordered_seeds(args.pilot_seeds, "pilot_seeds")

        arm_sigs: dict[str, dict[str, tuple[tuple[int, ...], torch.dtype]]] = {}
        total_ckpts = 0
        total_evals = 0
        total_panels = 0
        all_notes: list[str] = []

        for arm in ARMS:
            sig, n_ckpt, n_eval, n_panel, notes = check_arm(
                arm,
                args.root,
                args.final,
                dev_seeds,
                args.dev_seeds.name,
                pilot_seeds,
                args.pilot_seeds.name,
            )
            if sig is not None:
                arm_sigs[arm] = sig
            total_ckpts += n_ckpt
            total_evals += n_eval
            total_panels += n_panel
            all_notes.extend(notes)

        # All populated arms must share identical parameter names, shapes, and dtypes.
        if len(arm_sigs) > 1:
            ref_arm = next(iter(arm_sigs))
            ref_sig = arm_sigs[ref_arm]
            for arm, sig in arm_sigs.items():
                if sig != ref_sig:
                    diffs = [
                        f"{k}: {ref_arm}={ref_sig.get(k)} != {arm}={sig.get(k)}"
                        for k in sorted(set(ref_sig) | set(sig))
                        if ref_sig.get(k) != sig.get(k)
                    ]
                    fail(f"model width/shape mismatch across arms: {', '.join(diffs[:5])}")

        width_summary = format_widths(next(iter(arm_sigs.values()))) if arm_sigs else "none"
    except AssertionError as exc:
        print(f"FAIL [{mode}]: {exc}", file=sys.stderr)
        return 1

    print(
        f"PASS [{mode}]: {total_ckpts} checkpoint pairs, {total_evals} evals, "
        f"{total_panels} panels verified across {', '.join(ARMS)} (widths: {width_summary})"
    )
    for line in all_notes:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
