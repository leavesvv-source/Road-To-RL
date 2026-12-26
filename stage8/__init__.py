"""Stage 8: BalatroZero V2 — Unified Entity Transformer, Engine Consequences, Multi-Stage Value & Batched GPU RL."""
from __future__ import annotations

VALID_ARMS = ("v2_warm", "v2_scratch")


def make_s8_seeds(prefix: str, count: int, start_idx: int = 0) -> list[str]:
    return [f"{prefix}_{i:07d}" for i in range(start_idx, start_idx + int(count))]
