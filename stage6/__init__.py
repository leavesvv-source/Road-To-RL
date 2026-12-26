"""Stage 6: Pure-build + Top-K joker reorder + tarot targets, cosine LR, progressive blind rewards."""
from __future__ import annotations

VALID_ARMS: tuple[str, ...] = ("s6a_fixed", "s6b_cosine", "s6c_prog")
