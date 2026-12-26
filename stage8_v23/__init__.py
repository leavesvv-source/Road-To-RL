"""Stage 8 V2.3: Direct All-Subset Scorer, Conditional Joker Arrangement, Independent Survival Critic & Sync-Horizon PPO."""
from __future__ import annotations

VALID_ARMS = ("v23_anchor", "v23_free")

# Ante-clear-only rewards (A1..A8; A8 clear = Win). SkipBlind neutral; gated by max_ante_cleared.
ANTE_CLEAR_REWARDS: tuple[float, ...] = (0.015, 0.015, 0.015, 0.015, 0.10, 0.15, 0.25, 1.50)
NUM_ANTE_MILESTONES = 8

PHASE_GROUP_COMBAT = 0
PHASE_GROUP_SHOP = 1
PHASE_GROUP_OTHER = 2  # blind_select / round_eval

PHASE_TO_GROUP: dict[str, int] = {
    "combat": PHASE_GROUP_COMBAT,
    "shop": PHASE_GROUP_SHOP,
    "pack_opening": PHASE_GROUP_SHOP,
    "blind_select": PHASE_GROUP_OTHER,
    "round_eval": PHASE_GROUP_OTHER,
}


def make_v23_seeds(prefix: str, count: int, start_idx: int = 0) -> list[str]:
    return [f"{prefix}_{i:07d}" for i in range(start_idx, start_idx + int(count))]
