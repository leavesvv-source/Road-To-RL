"""Stage 7: Midgame State-Reset Curriculum + A6+ Residual Combat Enhancement (2x2 Ablation)."""
from __future__ import annotations

VALID_ARMS = ("s7a_base", "s7b_curr", "s7c_full", "s7d_combat")

ARM_SPECS: dict[str, dict[str, bool]] = {
    "s7a_base": {"curriculum": False, "combat_enhance": False},
    "s7b_curr": {"curriculum": True, "combat_enhance": False},
    "s7c_full": {"curriculum": True, "combat_enhance": True},
    "s7d_combat": {"curriculum": False, "combat_enhance": True},
}


def make_disjoint_seeds(prefix: str, count: int, start_idx: int = 0) -> list[str]:
    """Deterministic seed list with unique prefix guaranteed disjoint from rl/dev/pilot/test seeds."""
    return [f"{prefix}_{i:07d}" for i in range(start_idx, start_idx + int(count))]
