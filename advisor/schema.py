"""The public snapshot: every field the game side may send. Anything else is refused before it leaves the PC."""

def _set(names):
    return frozenset(names.split())


ABILITY = _set("bonus d_size extra_value h_dollars h_mult h_size h_x_mult hands_played_at_create mult p_dollars "
               "perma_bonus t_chips t_mult x_mult played_this_ante burnt_hand caino_xmult invis_rounds "
               "loyalty_remaining to_do_poker_hand yorick_discards")
EXTRA = _set("chips mult x_mult Xmult xmult odds dollars bonus chip_mod mult_mod every discard increase "
             "decrease current s_mult suit size faces hand_add discard_sub d_remaining max min poker_hand h_size "
             "h_plays h_mod discards")
STICKERS = _set("eternal perishable perish_tally rental pinned")
FACE = _set("key front suit edition seal perma_bonus")  # suit: Stone Cards only, as in the deck view
CARD = FACE | _set("debuff cost sell_cost ability stickers forced")
DECK = FACE | {"remaining"}
GAME = _set("dollars chips skips blind_on_deck hands_played last_hand_played last_tarot_planet round bankrupt_at "
            "unused_discards interest_cap interest_amount discount_percent inflation boss_rerolled rental_rate ante "
            "most_played_hand probabilities_normal joker_slots consumable_slots hand_size")
TARGETS = dict(ancient_card=_set("suit"), castle_card=_set("suit"), idol_card=_set("rank suit"), mail_card=_set("rank"))
ROUND = _set("discards_left discards_used hands_left hands_played free_rerolls reroll_cost cash_out") | TARGETS.keys()
HAND = _set("chips mult played played_this_round level visible")
BLINDS = _set("key state tag chips orbital_hand")
BLIND = _set("name chips mult dollars key disabled boss eye_hands mouth_hand")
USAGE = _set("all tarot planet spectral tarot_planet")
SHOP = _set("cards boosters vouchers reroll_cost")
PACK = _set("cards kind choices_remaining")
STATE = _set("version phase back stake hand jokers consumables hands blinds vouchers discard_size game current_round "
             "blind shop pack tags consumable_usage")
REQUIRED = _set("version back stake hand jokers consumables hands blinds vouchers discard_size game current_round")
PHASES = _set("selecting_hand blind_select shop round_eval pack_opening")

ACTIONS = _set("PlayHand Discard BuyCard BuyVoucher OpenBooster RerollShop NextRound SelectBlind SkipBlind CashOut "
               "UseConsumable SellJoker SellConsumable BuyAndUse PickPackCard SkipPack RerollBoss Skip")
MAX_BYTES = 99000


def _list(x):
    return x if isinstance(x, list) else [] if x == {} else None


def _scalar(x):
    return x is None or isinstance(x, (str, int, float, bool)) and not (isinstance(x, str) and len(x) > 60)


def _flat(x, fields):
    return isinstance(x, dict) and x.keys() <= fields and all(map(_scalar, x.values()))


def _card(c, fields=CARD):
    if not isinstance(c, dict) or not c.keys() <= fields or not isinstance(c.get("key"), str):
        return False
    ability = c.get("ability") or {}
    if not isinstance(ability, dict) or not _flat(c.get("stickers") or {}, STICKERS):
        return False
    extra = ability.get("extra")
    return (all(_scalar(v) for k, v in c.items() if k not in ("ability", "stickers"))
            and _flat({k: v for k, v in ability.items() if k != "extra"}, ABILITY)
            and (_scalar(extra) or _flat(extra, EXTRA)))


def _cards(x, fields=CARD, most=40):
    x = _list(x)
    return x is not None and len(x) <= most and all(_card(c, fields) for c in x)


def masked(c, joker):
    # Stable backs carry action permissions only. Reject every extra field, including null fronts.
    return (isinstance(c, dict) and c.keys() <= {"face_down","forced","sellable"}
            and c.get("face_down") is True and all(type(v) is bool for v in c.values())
            and (joker or not c.get("sellable")))


def valid(payload):
    """True only for a complete public snapshot made of known fields."""
    if not isinstance(payload, dict) or payload.keys() != {"deck", "state"}:
        return False
    s = payload["state"]
    if not isinstance(s, dict) or not REQUIRED <= s.keys() <= STATE or s["version"] != 2:
        return False
    phase = s.get("phase", "selecting_hand")
    if phase not in PHASES or not _cards(payload["deck"], DECK, 300):
        return False
    for k in ("hand", "jokers"):
        zone = _list(s[k])
        if zone is None or len(zone) > 40 or not all(_card(c) or masked(c, k == "jokers") for c in zone):
            return False
    if not _cards(s["consumables"]):
        return False
    if phase == "selecting_hand" and not _list(s["hand"]):
        return False
    rnd = s["current_round"]
    if not (_flat(s["game"], GAME) and isinstance(rnd, dict) and rnd.keys() <= ROUND
            and all(_flat(v, TARGETS[k]) if k in TARGETS else _scalar(v) for k, v in rnd.items())):
        return False
    if not (isinstance(s["hands"], dict) and all(_flat(h, HAND) for h in s["hands"].values())
            and isinstance(s["blinds"], dict) and s["blinds"].keys() <= {"Small", "Big", "Boss"}
            and all(_flat(b, BLINDS) for b in s["blinds"].values())):
        return False
    if not all(_list(s.get(k) or {}) is not None and all(map(_scalar, _list(s.get(k) or {}))) for k in ("vouchers", "tags")):
        return False
    blind = s.get("blind") or {}
    if not isinstance(blind, dict) or not blind.keys() <= BLIND:
        return False
    if not all(map(_scalar, _list(blind.get("eye_hands") or {}) or [])) or \
            not all(_scalar(v) for k, v in blind.items() if k != "eye_hands"):
        return False
    if not _flat(s.get("consumable_usage") or {}, USAGE):
        return False
    shop, pack = s.get("shop") or {}, s.get("pack") or {}
    if not isinstance(shop, dict) or not shop.keys() <= SHOP or not isinstance(pack, dict) or not pack.keys() <= PACK:
        return False
    if (shop or phase == "shop") and ("reroll_cost" not in shop or not _scalar(shop["reroll_cost"])
                                      or not all(_cards(shop.get(k) or {}) for k in ("cards", "boosters", "vouchers"))):
        return False
    return phase != "pack_opening" or bool(_list(pack.get("cards"))) and _cards(pack["cards"])
