"""Development only: plays the part of the Lua side against the simulator, with exactly the fields Lua exports."""
import json

from advisor import schema

AIMED = dict(ancient_card="j_ancient", castle_card="j_castle", idol_card="j_idol", mail_card="j_mail")


def _pick(x, fields):
    return {k: v for k, v in x.items() if k in fields and v is not None}


def _face(c):
    f = {k: c[k] for k in ("key", "front", "edition", "seal") if c.get(k) is not None}
    if c["key"] == "m_stone":
        f.pop("front", None)
        if c.get("suit"):
            f["suit"] = c["suit"]
    return dict(f, perma_bonus=(c.get("ability") or c).get("perma_bonus") or 0)


def _card(c):
    if c.get("face_down"):
        return dict(face_down=True, forced=bool(c.get("forced")), sellable=bool(c.get("sellable")))
    a = _pick(c["ability"], schema.ABILITY)
    extra = c["ability"].get("extra")
    if isinstance(extra, dict):
        a["extra"] = _pick(extra, schema.EXTRA)
    elif isinstance(extra, (int, float)):
        a["extra"] = extra
    return dict(_face(c), debuff=c["debuff"], cost=c["cost"], sell_cost=c["sell_cost"], ability=a,
                stickers=_pick(c["stickers"], schema.STICKERS), forced=bool(c["forced"]))


def _zone(cards):
    return [_card(c) for c in cards or ()] or {}


def export(v):
    """A simulator player view as the wire snapshot, or None where Lua shows no view."""
    if any(c.get("face_down") for area in ("consumables",) for c in v[area]):
        return None
    phase = v["phase"]
    offers = [c for area in (v["shop"], v["pack"]) if area for x in area.values() if isinstance(x, list) for c in x]
    shown = {c.get("key") for c in v["jokers"] + offers if not c.get("face_down")}
    rnd = _pick(v["current_round"], schema.ROUND - AIMED.keys() - {"cash_out"})
    if phase == "round_eval":
        rnd["cash_out"] = v["current_round"]["cash_out"]
    for name, key in AIMED.items():
        if key in shown and v["current_round"].get(name):
            rnd[name] = _pick(v["current_round"][name], schema.TARGETS[name])
    state = dict(version=2, phase=phase, back=v["run"]["back"], stake=v["run"]["stake"],
                 hand=_zone(v["hand"]), jokers=_zone(v["jokers"]), consumables=_zone(v["consumables"]),
                 hands={k: _pick(h, schema.HAND) for k, h in v["hands"].items()},
                 blinds={k: _pick(b, schema.BLINDS) for k, b in v["blinds"].items()},
                 vouchers=sorted(v["vouchers"]) or {}, tags=v["tags"] or {}, discard_size=v["discard_size"],
                 game=_pick(v["game"], schema.GAME), current_round=rnd,
                 consumable_usage=_pick(v["consumable_usage"], schema.USAGE))
    if phase == "selecting_hand":
        state["blind"] = {k: x for k, x in v["blind"].items() if x is not None}
        state["blind"]["eye_hands"] = sorted(v["blind"]["eye_hands"]) or {}
    if v["shop"]:
        state["shop"] = dict(cards=_zone(v["shop"]["jokers"]), boosters=_zone(v["shop"]["boosters"]),
                             vouchers=_zone(v["shop"]["vouchers"]), reroll_cost=v["current_round"]["reroll_cost"])
    if phase == "pack_opening":
        state["pack"] = dict(cards=_zone(v["pack"]["cards"]), kind=v["pack"]["kind"],
                             choices_remaining=v["pack"]["choices_remaining"])
    deck = [dict(_face(c), remaining=bool(c["remaining"])) for c in v["deck"]]
    deck.sort(key=lambda c: json.dumps(c, sort_keys=True))
    payload = dict(deck=deck, state=state)
    assert schema.valid(payload)
    return payload


ENGINE = {"BuyVoucher": "RedeemVoucher", "RerollShop": "Reroll"}


def _swaps(kind, order):
    """Adjacent swaps that bring the cards into the wanted order (slots from 1)."""
    want, now, moves = [i - 1 for i in order], list(range(len(order))), []
    for k, card in enumerate(want):
        i = now.index(card)
        for j in range(i, k, -1):
            now[j - 1], now[j] = now[j], now[j - 1]
            moves.append([kind, j])
    return moves


def moves(reply):
    """The simulator moves for one click of the mod. Sorting is a click of its own."""
    if reply["jokers"]:
        return _swaps("SwapJokersLeft", reply["jokers"]), True
    if reply["hand"]:
        return _swaps("SwapHandLeft", reply["hand"]), True
    kind, slots = reply["action"], [i - 1 for i in reply["slots"]]
    kind = ENGINE.get(kind, kind)
    if kind in ("PlayHand", "Discard"):
        return [[kind, slots]], False
    if kind in ("SellJoker", "SellConsumable"):
        return [["SellCard", "jokers" if kind == "SellJoker" else "consumables", slots[0]]], False
    if kind in ("UseConsumable", "PickPackCard", "BuyAndUse"):
        return [[kind, slots[0], slots[1:] or None]], False
    return [[kind, *slots]], False
