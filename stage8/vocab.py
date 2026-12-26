"""Versioned, collision-free object vocabulary directly from Jackdaw 1.3.0 catalogs."""
from __future__ import annotations

from jackdaw.engine import data as jd

PAD_ID = 0
UNK_ID = 1
FACE_DOWN_ID = 2

ACTION_KINDS = (
    "PAD",
    "BuyCard",
    "BuyAndUse",
    "SellCard",
    "RedeemVoucher",
    "OpenBooster",
    "PickPackCard",
    "SkipPack",
    "UseConsumable",
    "Reroll",
    "NextRound",
    "ReorderJokers",
    "PlayHand",
    "Discard",
    "SelectBlind",
    "SkipBlind",
    "RerollBoss", "CashOut", "SortHand", "SwapHandLeft", "SwapHandRight",
    "SwapJokersLeft", "SwapJokersRight", "ChooseCards", "Extend", "ArrangeHand",
)
ACTION_KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ACTION_KINDS)}
NUM_ACTION_KINDS = len(ACTION_KINDS)

TOKEN_TYPES = (
    "GLOBAL",
    "JOKER",
    "PRE_BOSS_JOKER",
    "CONSUMABLE",
    "VOUCHER",
    "HAND_TYPE",
    "PLAYING_CARD",
    "CANDIDATE",
    "BLIND", "TAG", "LAST_TAROT", "REWARD", "PACK", "DECK",
)
TOKEN_TYPE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(TOKEN_TYPES)}
NUM_TOKEN_TYPES = len(TOKEN_TYPES)

PACK_KINDS = (
    "Arcana", "Celestial", "Spectral", "Standard", "Buffoon",
    "p_arcana_normal_1", "p_arcana_normal_2", "p_arcana_normal_3", "p_arcana_normal_4",
    "p_arcana_jumbo_1", "p_arcana_jumbo_2", "p_arcana_mega_1", "p_arcana_mega_2",
    "p_celestial_normal_1", "p_celestial_normal_2", "p_celestial_normal_3", "p_celestial_normal_4",
    "p_celestial_jumbo_1", "p_celestial_jumbo_2", "p_celestial_mega_1", "p_celestial_mega_2",
    "p_spectral_normal_1", "p_spectral_normal_2", "p_spectral_jumbo_1", "p_spectral_mega_1",
    "p_standard_normal_1", "p_standard_normal_2", "p_standard_normal_3", "p_standard_normal_4",
    "p_standard_jumbo_1", "p_standard_jumbo_2", "p_standard_mega_1", "p_standard_mega_2",
    "p_buffoon_normal_1", "p_buffoon_normal_2", "p_buffoon_jumbo_1", "p_buffoon_mega_1",
)


def _build_vocab() -> tuple[dict[str, int], list[str]]:
    keys: set[str] = set()
    for name in ("centers", "blinds", "tags", "hands", "seals"):
        d = jd.load(name)
        if isinstance(d, dict):
            keys.update(str(k) for k in d.keys())
    keys.update(PACK_KINDS)
    keys.update(("foil", "holo", "polychrome", "negative", "Small", "Big", "Boss", "c_base"))
    ordered = ["<PAD>", "<UNK>", "<FACE_DOWN>"] + sorted(keys)
    return {k: i for i, k in enumerate(ordered)}, ordered


OBJ_TO_ID, ID_TO_OBJ = _build_vocab()
VOCAB_SIZE = len(ID_TO_OBJ)


def obj_id(key: str | None, *, face_down: bool = False) -> int:
    if face_down:
        return FACE_DOWN_ID
    if not key:
        return PAD_ID
    return OBJ_TO_ID.get(str(key), UNK_ID)
