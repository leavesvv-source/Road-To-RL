"""Deterministic parallel synchronous CPU rollout pool for Stage 3 PPO."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import random
import sys
import traceback
from typing import Any, Callable

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stage2.control import feature_row, run_game
from stage2.ppo import (
    ActorCritic,
    MAX_CONSECUTIVE_ZERO_CHOICE_GAMES,
    PPOShop,
    Transition,
    ante_bucket,
    extract_joker_pairs,
)

__all__ = ["RolloutPool", "RolloutShop"]

_INITIAL_CHOICES_PER_GAME = 64.0
_PRIOR_GAMES = 2.0
_PRIOR_CHOICES_PER_GAME = 32.0


def _episode_seeds(seed_base: int, game_seed: str) -> tuple[int, int]:
    """Derive deterministic per-episode RNG seed and player_view key."""
    digest = hashlib.blake2b(
        f"{int(seed_base)}:{game_seed}".encode("utf-8"),
        digest_size=16,
    ).digest()
    rng_seed = int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    view_key = int.from_bytes(digest[8:], "little")
    return rng_seed, view_key


def _load_tactics(use_fast: bool) -> Any:
    from stage2.tactics import Tactics

    if use_fast:
        from stage3.fast_tactics import FastTactics

        if not issubclass(FastTactics, Tactics):
            raise TypeError(
                f"stage3.fast_tactics.FastTactics must subclass stage2.tactics.Tactics, got {FastTactics!r}"
            )
        return FastTactics()
    return Tactics()


def _serialize_cpu_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bytes:
    """Serialize ActorCritic CPU weights once via numpy views (avoids /dev/shm FD passing)."""
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("state_dict must be a non-empty mapping of parameter tensors")
    payload: dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"state_dict[{k!r}] must be a torch.Tensor, got {type(v).__name__}")
        t = v.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        payload[str(k)] = t.contiguous().numpy()
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def _load_serialized_state_dict(model: ActorCritic, weights_bytes: bytes) -> None:
    payload: dict[str, np.ndarray] = pickle.loads(weights_bytes)
    sd = {k: torch.from_numpy(arr) for k, arr in payload.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()


class RolloutShop(PPOShop):
    """Plain-mode PPOShop that also records first-per-episode (bucket, joker_pair) events."""

    def __init__(
        self,
        model: ActorCritic,
        feature_row_fn: Callable[[dict[str, Any], list[Any]], tuple[tuple[Any, ...], list[int]]] = feature_row,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            model=model,
            feature_row_fn=feature_row_fn,
            arm="plain",
            total_steps=1,
            novelty_counts=None,
            device=device or torch.device("cpu"),
        )
        self.ep_pairs: list[tuple[int, str, tuple[str, str]]] = []

    def reset_episode(self, global_steps_base: int = 0) -> None:
        super().reset_episode(global_steps_base)
        self.ep_pairs = []

    def on_step(
        self,
        move: Any,
        pre_phase: str,
        post_phase: str,
        post_ante: int,
        joker_keys: Sequence[Any] | None = None,
    ) -> None:
        super().on_step(move, pre_phase, post_phase, post_ante, joker_keys)
        move_kind = move[0] if isinstance(move, (list, tuple)) and move else None
        if move_kind == "SelectBlind":
            pairs = extract_joker_pairs(joker_keys)
            if pairs:
                if isinstance(post_ante, bool):
                    raise ValueError(f"post_ante must be an int, got {post_ante!r}")
                bucket = ante_bucket(int(post_ante))
                tr_idx = len(self.ep_transitions) - 1
                for pair in sorted(pairs):
                    bp = (bucket, pair)
                    if bp not in self.ep_seen_bucket_pairs:
                        self.ep_seen_bucket_pairs.add(bp)
                        self.ep_pairs.append((tr_idx, bucket, (str(pair[0]), str(pair[1]))))


def _run_one_episode(
    tactics: Any,
    shop: RolloutShop,
    ep_idx: int,
    game_seed: str,
    seed_base: int,
    run_game_fn: Callable[..., dict[str, Any]] = run_game,
) -> dict[str, Any]:
    rng_seed, view_key = _episode_seeds(seed_base, game_seed)
    random.seed(rng_seed)
    np.random.seed(rng_seed & 0xFFFF_FFFF)
    torch.manual_seed(rng_seed)

    shop.reset_episode(0)
    record = run_game_fn(
        game_seed,
        tactics,
        shop,
        run_id=f"s3-{seed_base}-{game_seed}",
        view_key=view_key,
        verify=False,
    )
    if not isinstance(record, dict):
        raise RuntimeError(f"run_game returned non-dict on seed={game_seed!r}: {type(record).__name__}")
    if record.get("end_reason") == "error":
        raise RuntimeError(
            f"Game error on seed={game_seed!r} phase={record.get('final_phase')!r} "
            f"steps={record.get('steps')} attempted={record.get('attempted')!r}: "
            f"{record.get('error')}"
        )

    ep_stat = shop.finalize_episode(record)
    transitions: list[Transition] = shop.ep_transitions
    return {
        "transitions": transitions,
        "pairs": shop.ep_pairs,
        "end_reason": str(ep_stat["end_reason"]),
        "blinds": int(ep_stat["blinds"]),
        "ante": int(ep_stat["ante"]),
    }


def _worker_main(worker_id: int, conn: Connection, use_fast_tactics: bool) -> None:
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tactics = _load_tactics(use_fast_tactics)
        model = ActorCritic()
        model.eval()
        shop = RolloutShop(model=model, feature_row_fn=feature_row, device=torch.device("cpu"))
        conn.send(("ready", None))
    except BaseException:
        try:
            conn.send(("init_error", traceback.format_exc()))
        except Exception:
            pass
        return

    try:
        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break

            if cmd == "close":
                break

            if cmd != "run_batch":
                conn.send(("error", None, f"Unknown worker command: {cmd!r}"))
                continue

            weights_bytes, jobs, seed_base = payload
            current_seed: str | None = None
            try:
                if weights_bytes is not None:
                    _load_serialized_state_dict(model, weights_bytes)
                results: list[tuple[int, dict[str, Any]]] = []
                for ep_idx, game_seed in jobs:
                    current_seed = game_seed
                    ep = _run_one_episode(tactics, shop, ep_idx, game_seed, seed_base)
                    results.append((ep_idx, ep))
                conn.send(("ok", results))
            except BaseException:
                conn.send(("error", current_seed, traceback.format_exc()))
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _plan_wave_games(
    remaining_choices: int,
    collected_choices: int,
    completed_games: int,
    workers: int,
    remaining_seeds: int,
) -> int:
    """Deterministic wave size balancing worker parallelism and low overshoot."""
    if remaining_choices <= 0 or remaining_seeds <= 0:
        return 0
    if completed_games == 0 or collected_choices == 0:
        est_games = remaining_choices / _INITIAL_CHOICES_PER_GAME
        raw = int(est_games * 0.65)
        if raw >= workers:
            wave = (raw // workers) * workers
        else:
            wave = min(workers, max(1, int(math.ceil(est_games))))
    else:
        est_cpg = (collected_choices + _PRIOR_GAMES * _PRIOR_CHOICES_PER_GAME) / (
            completed_games + _PRIOR_GAMES
        )
        est_cpg = max(1.0, est_cpg)
        est_games = remaining_choices / est_cpg
        if est_games >= 2.0 * workers:
            raw = int(est_games * 0.75)
            wave = max(workers, (raw // workers) * workers)
        elif est_games >= 1.5:
            wave = min(workers, max(1, int(est_games * 0.65)))
        else:
            wave = 1
    return max(1, min(wave, remaining_seeds))


def _partition_jobs(
    jobs: list[tuple[int, str]], n_workers: int
) -> list[list[tuple[int, str]]]:
    """Split wave jobs into contiguous non-empty slices across up to n_workers."""
    n = len(jobs)
    active = min(n, n_workers)
    base, rem = divmod(n, active)
    chunks: list[list[tuple[int, str]]] = []
    pos = 0
    for w in range(active):
        sz = base + (1 if w < rem else 0)
        chunks.append(jobs[pos : pos + sz])
        pos += sz
    return chunks


class RolloutPool:
    """Synchronous spawn-based CPU actor pool for deterministic Balatro PPO rollouts."""

    def __init__(self, workers: int) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be an int >= 1, got {workers!r}")
        self.workers = workers
        self.use_fast_tactics = os.environ.get("BALATRO_FAST") == "1"
        self._closed = False
        self._batch_id = 0
        self._worker_synced_batch: list[int] = [0] * workers
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []

        ctx = mp.get_context("spawn")
        try:
            for wid in range(workers):
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                proc = ctx.Process(
                    target=_worker_main,
                    args=(wid, child_conn, self.use_fast_tactics),
                    name=f"rollout-worker-{wid}",
                )
                proc.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)

            for wid, conn in enumerate(self._conns):
                try:
                    status, info = conn.recv()
                except EOFError as exc:
                    raise RuntimeError(
                        f"Rollout worker {wid} exited during initialization"
                    ) from exc
                if status != "ready":
                    raise RuntimeError(
                        f"Rollout worker {wid} failed during initialization:\n{info}"
                    )
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> RolloutPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def collect(
        self,
        state_dict: Mapping[str, torch.Tensor],
        seeds: Sequence[str],
        seed_base: int,
        target: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Collect complete episodes in seed order until >= target transitions are gathered."""
        if self._closed:
            raise RuntimeError("RolloutPool is closed")
        if isinstance(target, bool) or not isinstance(target, int) or target < 0:
            raise ValueError(f"target must be an int >= 0, got {target!r}")
        if isinstance(seed_base, bool) or not isinstance(seed_base, int):
            raise ValueError(f"seed_base must be an int, got {seed_base!r}")
        if target == 0:
            return [], 0

        total_seeds = len(seeds)
        if total_seeds == 0:
            raise RuntimeError(f"Insufficient seeds: need target={target} transitions, got 0 seeds")

        weights_bytes = _serialize_cpu_state_dict(state_dict)
        self._batch_id += 1
        batch_id = self._batch_id

        episodes: list[dict[str, Any]] = []
        seen_seeds: set[str] = set()
        collected = 0
        consumed = 0
        consecutive_zero_choice = 0

        while collected < target:
            remaining_seeds = total_seeds - consumed
            if remaining_seeds <= 0:
                raise RuntimeError(
                    f"Exhausted all {total_seeds} seeds before reaching target={target} "
                    f"(collected={collected}, consumed={consumed}); seed wrap is disabled"
                )

            wave_n = _plan_wave_games(
                remaining_choices=target - collected,
                collected_choices=collected,
                completed_games=consumed,
                workers=self.workers,
                remaining_seeds=remaining_seeds,
            )

            wave_jobs: list[tuple[int, str]] = []
            for offset in range(wave_n):
                ep_idx = consumed + offset
                raw_seed = seeds[ep_idx]
                if isinstance(raw_seed, bool) or not isinstance(raw_seed, (str, int)):
                    raise ValueError(f"Invalid seed at index {ep_idx}: {raw_seed!r}")
                s_str = str(raw_seed)
                if s_str in seen_seeds:
                    raise ValueError(
                        f"Duplicate seed {s_str!r} at index {ep_idx}; seeds must be unique"
                    )
                seen_seeds.add(s_str)
                wave_jobs.append((ep_idx, s_str))

            chunks = _partition_jobs(wave_jobs, self.workers)
            for wid, chunk in enumerate(chunks):
                w_bytes = weights_bytes if self._worker_synced_batch[wid] != batch_id else None
                self._worker_synced_batch[wid] = batch_id
                self._conns[wid].send(("run_batch", (w_bytes, chunk, seed_base)))

            wave_results: list[tuple[int, dict[str, Any]]] = []
            first_error: str | None = None
            pool_broken = False

            for wid in range(len(chunks)):
                try:
                    msg = self._conns[wid].recv()
                except EOFError:
                    pool_broken = True
                    if first_error is None:
                        first_error = f"Rollout worker {wid} crashed unexpectedly (EOF)"
                    continue

                status = msg[0]
                if status == "ok":
                    wave_results.extend(msg[1])
                else:
                    _, err_seed, tb_str = msg
                    if first_error is None:
                        first_error = (
                            f"Rollout worker {wid} failed on seed={err_seed!r}:\n{tb_str}"
                        )

            if pool_broken:
                self.close()
            if first_error is not None:
                raise RuntimeError(first_error)

            if len(wave_results) != wave_n:
                raise RuntimeError(
                    f"Wave result count mismatch: expected {wave_n}, got {len(wave_results)}"
                )

            for expected_idx, (got_idx, ep) in enumerate(wave_results, start=consumed):
                if got_idx != expected_idx:
                    raise RuntimeError(
                        f"Episode ordering mismatch: expected index {expected_idx}, got {got_idx}"
                    )
                episodes.append(ep)
                n_tr = len(ep["transitions"])
                if n_tr > 0:
                    collected += n_tr
                    consecutive_zero_choice = 0
                else:
                    consecutive_zero_choice += 1
                    if consecutive_zero_choice >= MAX_CONSECUTIVE_ZERO_CHOICE_GAMES:
                        raise RuntimeError(
                            f"Collected 0 shop/pack choices across {consecutive_zero_choice} consecutive games"
                        )

            consumed += wave_n

        return episodes, consumed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for proc in self._procs:
            try:
                proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            except Exception:
                pass
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()
        self._procs.clear()
