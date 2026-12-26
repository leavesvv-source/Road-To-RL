#!/usr/bin/env python3
"""Export a verified Blue Deck Gold Stake (blue-8) Balatro tape to frame-by-frame UTF-8 JSON."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any

from jackdaw.core.game import Game
from jackdaw.engine import data as jackdaw_data
from jackdaw.engine.actions import decode_action

RANK_MAP: dict[str, str] = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
    "10": "10",
    "9": "9",
    "8": "8",
    "7": "7",
    "6": "6",
    "5": "5",
    "4": "4",
    "3": "3",
    "2": "2",
}

SUIT_MAP: dict[str, str] = {
    "Spades": "♠",
    "Hearts": "♥",
    "Diamonds": "♦",
    "Clubs": "♣",
}

ENHANCEMENT_MAP: dict[str, str] = {
    "m_bonus": "奖励",
    "m_mult": "倍率",
    "m_wild": "万能",
    "m_glass": "玻璃",
    "m_steel": "钢铁",
    "m_stone": "石头",
    "m_gold": "黄金",
    "m_lucky": "幸运",
}

EDITION_MAP: dict[str, str] = {
    "foil": "闪箔",
    "holo": "全息",
    "polychrome": "多彩",
    "negative": "负片",
}

SEAL_MAP: dict[str, str] = {
    "Red": "红封",
    "Blue": "蓝封",
    "Gold": "金封",
    "Purple": "紫封",
}

HAND_TYPE_ZH: dict[str, str] = {
    "High Card": "高牌",
    "Pair": "对子",
    "Two Pair": "两对",
    "Three of a Kind": "三条",
    "Straight": "顺子",
    "Flush": "同花",
    "Full House": "葫芦",
    "Four of a Kind": "四条",
    "Straight Flush": "同花顺",
    "Royal Flush": "皇家同花顺",
    "Five of a Kind": "五条",
    "Flush House": "同花葫芦",
    "Flush Five": "同花五条",
}

PACK_KIND_ZH: dict[str, str] = {
    "Arcana": "秘术包",
    "Celestial": "天体包",
    "Standard": "标准包",
    "Buffoon": "小丑包",
    "Spectral": "幻灵包",
}

PLAYING_CARD_KEYS = frozenset({"c_base", *ENHANCEMENT_MAP.keys()})

CENTERS: dict[str, dict[str, Any]] = jackdaw_data.load("centers")
BLINDS: dict[str, dict[str, Any]] = jackdaw_data.load("blinds")
TAGS: dict[str, dict[str, Any]] = jackdaw_data.load("tags")


def _num(value: Any, default: int | float = 0) -> int | float:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite numeric value in replay state: {value!r}")
        return int(value) if value.is_integer() else value
    return default


def _fmt_num(value: int | float) -> str:
    v = _num(value)
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def _at(seq: Any, idx: Any) -> dict[str, Any] | None:
    if isinstance(seq, list) and isinstance(idx, int) and 0 <= idx < len(seq):
        item = seq[idx]
        if isinstance(item, dict):
            return item
    return None


def _card_tags(card: dict[str, Any], *, include_enhancement: bool) -> list[str]:
    tags: list[str] = []
    key = card.get("key")
    if include_enhancement and isinstance(key, str) and key in ENHANCEMENT_MAP and key != "m_stone":
        tags.append(ENHANCEMENT_MAP[key])
    edition = card.get("edition")
    if isinstance(edition, str) and edition:
        tags.append(EDITION_MAP.get(edition.lower(), edition))
    seal = card.get("seal")
    if isinstance(seal, str) and seal:
        tags.append(SEAL_MAP.get(seal, seal))
    stickers = card.get("stickers")
    if isinstance(stickers, dict):
        if stickers.get("eternal"):
            tags.append("永恒")
        if stickers.get("perishable"):
            tally = stickers.get("perish_tally")
            if isinstance(tally, (int, float)) and not isinstance(tally, bool):
                tags.append(f"易腐({int(tally)})")
            else:
                tags.append("易腐")
        if stickers.get("rental"):
            tags.append("租用")
        if stickers.get("pinned"):
            tags.append("固定")
    if card.get("debuff"):
        tags.append("失效")
    return tags


def format_playing_card(card: dict[str, Any] | None) -> str:
    if not card or card.get("face_down"):
        return "??"
    key = card.get("key")
    if key == "m_stone":
        base = "石头牌"
    else:
        rank = card.get("rank")
        suit = card.get("suit")
        if not rank and not suit:
            return "??"
        rank_str = RANK_MAP.get(str(rank), str(rank)) if rank else "?"
        suit_str = SUIT_MAP.get(str(suit), "") if suit else ""
        base = f"{rank_str}{suit_str}"
    tags = _card_tags(card, include_enhancement=True)
    return f"{base}[{'/'.join(tags)}]" if tags else base


def _is_playing_card(card: dict[str, Any]) -> bool:
    if card.get("rank") is not None or card.get("suit") is not None or card.get("front") is not None:
        return True
    return card.get("key") in PLAYING_CARD_KEYS


def format_item_card(card: dict[str, Any] | None, *, fallback_hidden: str = "??(暗置)") -> str:
    if not card or card.get("face_down"):
        return fallback_hidden
    if _is_playing_card(card):
        return format_playing_card(card)
    key = str(card.get("key") or "")
    center = CENTERS.get(key)
    name = (center.get("name") if isinstance(center, dict) else None) or key or "未知卡牌"
    tags = _card_tags(card, include_enhancement=False)
    return f"{name} [{'/'.join(tags)}]" if tags else str(name)


def _active_blind_info(pv: dict[str, Any]) -> tuple[str, int | float, str | None]:
    blind = pv.get("blind")
    if isinstance(blind, dict):
        key = str(blind.get("key") or "")
        name = _format_blind_name(key, blind.get("name"))
        return name, _num(blind.get("chips", 0)), None

    blinds = pv.get("blinds")
    game = pv.get("game") or {}
    if isinstance(blinds, dict):
        slot = game.get("blind_on_deck")
        entry = blinds.get(slot) if isinstance(slot, str) else None
        if not isinstance(entry, dict):
            for candidate in blinds.values():
                if isinstance(candidate, dict) and candidate.get("state") in ("Select", "Current"):
                    entry = candidate
                    break
        if isinstance(entry, dict):
            key = str(entry.get("key") or "")
            name = _format_blind_name(key, None)
            tag_key = entry.get("tag")
            tag_name = _format_tag_name(tag_key) if isinstance(tag_key, str) else None
            return name, _num(entry.get("chips", 0)), tag_name
    return "盲注", 0, None


def _format_blind_name(key: str, raw_name: Any) -> str:
    if key == "bl_small":
        return "小盲注"
    if key == "bl_big":
        return "大盲注"
    info = BLINDS.get(key)
    name = (info.get("name") if isinstance(info, dict) else None) or raw_name or key or "未知盲注"
    return f"Boss盲注({name})"


def _format_tag_name(tag_key: str) -> str:
    info = TAGS.get(tag_key)
    if isinstance(info, dict) and info.get("name"):
        return str(info["name"])
    return tag_key


def extract_target(pv: dict[str, Any]) -> int | float:
    blind = pv.get("blind")
    if isinstance(blind, dict) and blind.get("chips") is not None:
        return _num(blind.get("chips", 0))
    phase = pv.get("phase")
    if phase in ("blind_select", "round_eval"):
        _, chips, _ = _active_blind_info(pv)
        return chips
    return 0


def extract_offers(pv: dict[str, Any]) -> list[str]:
    phase = pv.get("phase")
    offers: list[str] = []
    if phase == "shop":
        shop = pv.get("shop") or {}
        for card in shop.get("jokers") or []:
            cost = _num(card.get("cost", 0))
            offers.append(f"[商店] {format_item_card(card)} (${_fmt_num(cost)})")
        for card in shop.get("vouchers") or []:
            cost = _num(card.get("cost", 0))
            offers.append(f"[优惠券] {format_item_card(card)} (${_fmt_num(cost)})")
        for card in shop.get("boosters") or []:
            cost = _num(card.get("cost", 0))
            offers.append(f"[补充包] {format_item_card(card)} (${_fmt_num(cost)})")
    elif phase == "pack_opening":
        pack = pv.get("pack") or {}
        kind = str(pack.get("kind") or "")
        kind_label = PACK_KIND_ZH.get(kind, kind or "卡包")
        for card in pack.get("cards") or []:
            offers.append(f"[{kind_label}] {format_item_card(card)} ($0)")
    return offers


def _hand_target_str(pv: dict[str, Any], indices: Any) -> str:
    if not isinstance(indices, list) or not indices:
        return ""
    hand = pv.get("hand") or []
    return "、".join(format_playing_card(_at(hand, idx)) for idx in indices)


def describe_action(
    pre_pv: dict[str, Any],
    post_pv: dict[str, Any],
    action: list[Any],
    score_before: int | float,
    score_after: int | float,
    cash_before: int | float,
    cash_after: int | float,
) -> str:
    kind = str(action[0]) if action else ""
    shop = pre_pv.get("shop") or {}
    pack = pre_pv.get("pack") or {}
    cr = pre_pv.get("current_round") or {}

    if kind == "PlayHand":
        cards_str = _hand_target_str(pre_pv, action[1] if len(action) > 1 else [])
        delta = _num(score_after - score_before)
        last_score = post_pv.get("last_score")
        if isinstance(last_score, dict) and last_score.get("hand_type"):
            ht_raw = str(last_score["hand_type"])
            ht = HAND_TYPE_ZH.get(ht_raw, ht_raw)
            if last_score.get("debuffed"):
                return f"出牌：{cards_str}（{ht}，盲注限制失效，+0分）"
            return f"出牌：{cards_str}（{ht}，+{_fmt_num(delta)}分）"
        return f"出牌：{cards_str}（+{_fmt_num(delta)}分）"

    if kind == "Discard":
        cards_str = _hand_target_str(pre_pv, action[1] if len(action) > 1 else [])
        return f"弃牌：{cards_str}"

    if kind == "SelectBlind":
        blind_name, blind_chips, _ = _active_blind_info(pre_pv)
        return f"选择{blind_name}（目标 {_fmt_num(blind_chips)} 分）"

    if kind == "SkipBlind":
        blind_name, _, tag_name = _active_blind_info(pre_pv)
        if tag_name:
            return f"跳过{blind_name}，获得标签 {tag_name}"
        return f"跳过{blind_name}"

    if kind == "RerollBoss":
        cost = _num(max(0, cash_before - cash_after))
        return f"重随Boss盲注（花费 ${_fmt_num(cost)}）"

    if kind == "BuyCard":
        card = _at(shop.get("jokers"), action[1] if len(action) > 1 else None)
        cost = _num(card.get("cost")) if card and card.get("cost") is not None else _num(max(0, cash_before - cash_after))
        return f"购买 {format_item_card(card)}（花费 ${_fmt_num(cost)}）"

    if kind == "BuyAndUse":
        card = _at(shop.get("jokers"), action[1] if len(action) > 1 else None)
        cost = _num(card.get("cost")) if card and card.get("cost") is not None else _num(max(0, cash_before - cash_after))
        targets = _hand_target_str(pre_pv, action[2] if len(action) > 2 else None)
        if targets:
            return f"购买并使用 {format_item_card(card)}，目标：{targets}（花费 ${_fmt_num(cost)}）"
        return f"购买并使用 {format_item_card(card)}（花费 ${_fmt_num(cost)}）"

    if kind == "SellCard":
        area = str(action[1]) if len(action) > 1 else ""
        idx = action[2] if len(action) > 2 else None
        card = _at(pre_pv.get(area), idx)
        area_zh = "小丑牌" if area == "jokers" else "消耗牌" if area == "consumables" else "卡牌"
        gain = (
            _num(card.get("sell_cost"))
            if card and card.get("sell_cost") is not None
            else _num(max(0, cash_after - cash_before))
        )
        return f"出售{area_zh} {format_item_card(card)}（获得 ${_fmt_num(gain)}）"

    if kind == "UseConsumable":
        card = _at(pre_pv.get("consumables"), action[1] if len(action) > 1 else None)
        targets = _hand_target_str(pre_pv, action[2] if len(action) > 2 else None)
        if targets:
            return f"使用消耗牌 {format_item_card(card)}，目标：{targets}"
        return f"使用消耗牌 {format_item_card(card)}"

    if kind == "RedeemVoucher":
        card = _at(shop.get("vouchers"), action[1] if len(action) > 1 else None)
        cost = _num(card.get("cost")) if card and card.get("cost") is not None else _num(max(0, cash_before - cash_after))
        return f"兑换优惠券 {format_item_card(card)}（花费 ${_fmt_num(cost)}）"

    if kind == "OpenBooster":
        card = _at(shop.get("boosters"), action[1] if len(action) > 1 else None)
        cost = _num(card.get("cost")) if card and card.get("cost") is not None else _num(max(0, cash_before - cash_after))
        return f"打开补充包 {format_item_card(card)}（花费 ${_fmt_num(cost)}）"

    if kind == "PickPackCard":
        card = _at(pack.get("cards"), action[1] if len(action) > 1 else None)
        targets = _hand_target_str(pre_pv, action[2] if len(action) > 2 else None)
        if targets:
            return f"从卡包选择 {format_item_card(card)}，目标：{targets}"
        return f"从卡包选择 {format_item_card(card)}"

    if kind == "SkipPack":
        return "跳过补充包"

    if kind == "Reroll":
        free_rerolls = _num(cr.get("free_rerolls", 0))
        if free_rerolls > 0:
            return "免费刷新商店（花费 $0）"
        cost = _num(cr.get("reroll_cost", max(0, cash_before - cash_after)))
        return f"刷新商店（花费 ${_fmt_num(cost)}）"

    if kind == "NextRound":
        return "离开商店，进入下一回合"

    if kind == "CashOut":
        gain = _num(cash_after - cash_before)
        if gain == 0 and cr.get("cash_out"):
            gain = _num(cr.get("cash_out", 0))
        return f"结算回合奖励（获得 ${_fmt_num(gain)}）"

    if kind == "SortHand":
        mode = str(action[1]) if len(action) > 1 else ""
        mode_zh = "点数" if mode == "rank" else "花色" if mode == "suit" else mode
        return f"按{mode_zh}整理手牌"

    if kind in ("SwapHandLeft", "SwapHandRight"):
        idx = action[1] if len(action) > 1 else None
        hand = pre_pv.get("hand") or []
        other = (idx - 1) if (kind == "SwapHandLeft" and isinstance(idx, int)) else (idx + 1 if isinstance(idx, int) else None)
        c1 = format_playing_card(_at(hand, idx))
        c2 = format_playing_card(_at(hand, other))
        direction = "左移" if kind == "SwapHandLeft" else "右移"
        return f"手牌{direction}：交换 {c1} 与 {c2}"

    if kind in ("SwapJokersLeft", "SwapJokersRight"):
        idx = action[1] if len(action) > 1 else None
        jokers = pre_pv.get("jokers") or []
        other = (idx - 1) if (kind == "SwapJokersLeft" and isinstance(idx, int)) else (idx + 1 if isinstance(idx, int) else None)
        j1 = format_item_card(_at(jokers, idx), fallback_hidden="??(暗置小丑)")
        j2 = format_item_card(_at(jokers, other), fallback_hidden="??(暗置小丑)")
        direction = "左移" if kind == "SwapJokersLeft" else "右移"
        return f"小丑{direction}：交换 {j1} 与 {j2}"

    return f"执行操作：{json.dumps(action, ensure_ascii=False)}"


def load_tape_record(raw_path: Path, run_id: str) -> dict[str, Any]:
    opener = gzip.open if raw_path.suffix == ".gz" else open
    with opener(raw_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if run_id not in line:
                continue
            rec = json.loads(line)
            if rec.get("id") == run_id:
                return rec
    raise ValueError(f"Run id {run_id!r} not found in {raw_path}")


def validate_blue8_record(rec: dict[str, Any]) -> None:
    if rec.get("track") != "blue-8" or rec.get("back") != "b_blue" or rec.get("stake") != 8:
        raise ValueError(
            f"Run {rec.get('id')!r} is not blue-8 "
            f"(track={rec.get('track')!r}, back={rec.get('back')!r}, stake={rec.get('stake')!r})"
        )
    if rec.get("verified") is not True:
        raise ValueError(f"Run {rec.get('id')!r} is not verified (verified={rec.get('verified')!r})")
    if rec.get("end_reason") not in ("won", "lost"):
        raise ValueError(f"Run {rec.get('id')!r} is not a full run (end_reason={rec.get('end_reason')!r})")
    if rec.get("attempted") is not None:
        raise ValueError(f"Run {rec.get('id')!r} has non-null attempted action")
    if not isinstance(rec.get("tape"), list) or not rec["tape"]:
        raise ValueError(f"Run {rec.get('id')!r} has empty or invalid tape")
    if not isinstance(rec.get("final_state_hash"), str) or not rec["final_state_hash"]:
        raise ValueError(f"Run {rec.get('id')!r} is missing final_state_hash")


def export_replay(rec: dict[str, Any]) -> dict[str, Any]:
    validate_blue8_record(rec)
    game = Game.new(back=rec["back"], stake=int(rec["stake"]), seed=str(rec["seed"]))
    view_key = 0
    frames: list[dict[str, Any]] = []

    pre_pv = game.player_view(view_key)
    for step, raw_action in enumerate(rec["tape"]):
        if not isinstance(raw_action, list) or not raw_action:
            raise ValueError(f"Invalid tape action at step {step}: {raw_action!r}")

        game_state = pre_pv.get("game") or {}
        cr_state = pre_pv.get("current_round") or {}
        phase = str(pre_pv.get("phase") or "")
        ante = _num(game_state.get("ante", 1))
        round_num = _num(game_state.get("round", 0))
        cash = _num(game_state.get("dollars", 0))
        hands = _num(cr_state.get("hands_left", 0))
        discards = _num(cr_state.get("discards_left", 0))
        score = _num(game_state.get("chips", 0))
        target = extract_target(pre_pv)

        hand = [format_playing_card(c) for c in (pre_pv.get("hand") or [])]
        jokers = [
            format_item_card(j, fallback_hidden="??(暗置小丑)")
            for j in (pre_pv.get("jokers") or [])
        ]
        offers = extract_offers(pre_pv)

        if raw_action[0] in ("PlayHand", "Discard") and len(raw_action) > 1 and isinstance(raw_action[1], list):
            selected = [int(i) for i in raw_action[1]]
        else:
            selected = []

        game.step(decode_action(raw_action))
        post_pv = game.player_view(view_key)
        post_game = post_pv.get("game") or {}
        after_score = _num(post_game.get("chips", 0))
        after_cash = _num(post_game.get("dollars", 0))

        description = describe_action(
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
                "hand": hand,
                "jokers": jokers,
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

    won = bool(game.won)
    expected_won = rec.get("end_reason") == "won"
    if won != expected_won:
        raise ValueError(
            f"Win status mismatch for run {rec['id']}: "
            f"game.won={won} != end_reason={rec.get('end_reason')!r}"
        )

    return {
        "id": str(rec["id"]),
        "seed": str(rec["seed"]),
        "won": won,
        "frames": frames,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay and export a verified blue-8 Balatro tape to UTF-8 JSON."
    )
    parser.add_argument("--raw", type=Path, required=True, help="Path to raw tapes JSONL(.gz)")
    parser.add_argument("--id", dest="run_id", required=True, help="Target run UUID")
    parser.add_argument("--out", type=Path, required=True, help="Output UTF-8 JSON path")
    args = parser.parse_args(argv)

    rec = load_tape_record(args.raw, args.run_id)
    payload = export_replay(rec)

    if str(args.out) != "/dev/null":
        args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out_fh:
        json.dump(payload, out_fh, ensure_ascii=False, indent=2, allow_nan=False)
        out_fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
