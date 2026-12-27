"""The offline policy process: one question per line in, one recommendation per line out.

    python policy.py ENGINE_DIR MODELS_DIR

A question is {"model": "single" or "average", "table": the public snapshot}. bridge.py starts this process on the same
computer. It reads the bundled engine and weights and refuses every network connection.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])

import numpy as np
import torch
from stage8_v24 import fast_plan
from stage8_v24.transport import (
    BACK, STAKE, Game, PHASE_TO_GROUP, build_decision_v231, capture_public_joker_keys, features,
    player_view, polish, plan_table, public_obs, raw_legal_actions, resolve_action,
)
from stage8_v24.model_v24 import load_v24, load_critic
from stage8_v24.rollout import configure, infer, power_of
from stage8_v231.model import collate_state_v231
from stage8_v231.features import encode_state_tokens_v231

PHASES = {"selecting_hand", "blind_select", "shop", "round_eval", "pack_opening"}
TEMPS = [0.35, 0.5, 0.3]
# Engine names on the left, wire names on the right. Slots on the wire start at 1.
WIRE = {"RedeemVoucher": "BuyVoucher", "Reroll": "RerollShop"}
SHOP_AREAS = (("jokers", "cards"), ("boosters", "boosters"), ("vouchers", "vouchers"))
NETWORK = {"socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname",
           "socket.gethostbyaddr", "urllib.Request"}


class Unsupported(ValueError):
    pass


def check(ok, why="unsupported snapshot"):
    if not ok:
        raise Unsupported(why)


# ---- public snapshot -> the simulator's player view ---------------------------------------------

def template():
    # Only the static blue/gold rules and the card schema are reused. No live seed.
    g = Game.new(BACK, STAKE, "ADVMOCK1")
    g.step(["SelectBlind"])
    view = player_view(g, 1)
    view["_game"], view["_protos"] = g, {}
    return view


def proto(base, key):
    """What a fresh copy of this joker or consumable looks like, so that an omitted field has its default."""
    kept = base["_protos"]
    if key not in kept:
        area = "jokers" if key.startswith("j_") else "consumables"
        try:
            g = base["_game"].clone()
            g.debug_add(key)
            kept[key] = player_view(g, 1)[area][-1]
        except Exception:
            kept[key] = base["hand"][0]
    return copy.deepcopy(kept[key])


def rows(x):
    """Lua writes an empty table as {}."""
    check(isinstance(x, list) or x in ({}, None))
    return x or []


def restore(base, payload):
    s = payload["state"]
    phase = s.get("phase", "selecting_hand")
    check(phase in PHASES, f"unsupported phase {phase}")
    v = {k: copy.deepcopy(x) for k, x in base.items() if not k.startswith("_")}
    v["run"].update(back=s["back"], stake=s["stake"])
    v["phase"] = phase
    faces = {c["front"]: c for c in base["deck"]}

    def face(c):
        front = c.get("front")
        check(front is None or front in faces, f"unknown card {front}")
        # A Stone Card hides its rank, but the deck view lists it in the row of its suit.
        named = faces[front] if front else dict(rank=None, suit=c.get("suit"))
        return dict(key=c["key"], front=front, rank=named["rank"], suit=named["suit"],
                    edition=c.get("edition"), seal=c.get("seal"), perma_bonus=c.get("perma_bonus", 0))

    count = 0

    def area(entries, owned=False, masked_zone=None):
        nonlocal count
        out = []
        for c in rows(entries):
            count += 1
            if "face_down" in c:
                check(masked_zone and c["face_down"] is True and c.keys() <= {"face_down","forced","sellable"}
                      and all(type(x) is bool for x in c.values()), "malformed back")
                out.append(dict(id=count, face_down=True, forced=c.get("forced",False),
                                sellable=owned and c.get("sellable",False), shaking=False,
                                ability=None, stickers=None, key=None, front=None, rank=None, suit=None,
                                cost=None, sell_cost=None, seal=None, debuff=None, edition=None, shape=None))
                continue
            card = (proto(base, c["key"]) if c["key"].startswith(("j_", "c_")) and not c.get("front")
                    else copy.deepcopy(base["hand"][0]))
            card.update({k: x for k, x in face(c).items() if k != "perma_bonus"})
            given = dict(c.get("ability") or {})
            extra = given.pop("extra", None)
            card["ability"].update(given)
            if extra not in (None, {}):
                old = card["ability"].get("extra")
                card["ability"]["extra"] = {**old, **extra} if isinstance(old, dict) and isinstance(extra, dict) else extra
            if "loyalty_remaining" in given:  # The game keeps the same number as display text.
                card["ability"]["extra"]["remaining"] = f"{given['loyalty_remaining']} remaining"
            card["ability"].update(perma_bonus=c.get("perma_bonus", 0), forced_selection=c.get("forced") or None)
            card["stickers"].update(c.get("stickers") or {})
            card.update({k: c[k] for k in ("debuff", "cost", "sell_cost", "forced") if k in c})
            card.update(id=count, face_down=False, sellable=owned and not card["stickers"]["eternal"])
            out.append(card)
        return out

    for name in ("game", "current_round"):
        v[name].update(s[name])
    for name, h in s["hands"].items():
        check(name in v["hands"], f"unknown hand {name}")
        v["hands"][name].update(h)
    for name, blind in s["blinds"].items():
        v["blinds"][name].update({"tag": None, **blind})
    v["consumable_usage"] = s.get("consumable_usage") or {}
    v["tags"] = rows(s.get("tags"))
    v["vouchers"] = rows(s["vouchers"])
    order = {k: i for i, k in enumerate(faces)}
    v["deck"] = sorted((dict(face(c), remaining=c["remaining"]) for c in rows(payload["deck"])),
                       key=lambda c: order.get(c["front"], len(order)))
    v["hand"] = area(s["hand"], masked_zone="hand")
    v["jokers"], v["consumables"] = area(s["jokers"], True, "jokers"), area(s["consumables"], True)
    check(len(v["jokers"]) <= 15 and len(v["hand"]) <= 24, "too many cards")
    v["blind"] = None
    if phase == "selecting_hand":
        check(v["hand"], "empty hand")
        blind = dict(base["blind"], **(s.get("blind") or {}))
        blind["eye_hands"] = rows(blind.get("eye_hands"))
        if s["current_round"].get("hands_played", 0):
            seen = s.get("blind") or {}
            check(blind["disabled"] or blind["key"] not in ("bl_eye", "bl_mouth")
                  or "eye_hands" in seen or "mouth_hand" in seen, "blind history missing")
        v["blind"] = blind
        v["discard_size"] = s["discard_size"]
    else:
        v["discard_size"] = 0
        check(phase == "pack_opening" or not v["hand"], "cards on the table")
        if not v["hand"]:
            for c in v["deck"]:
                c["remaining"] = True
    # A card that went by face down still counts as undrawn in the deck view, so the marks may exceed the pile.
    v["deck_size"] = len(v["deck"]) - v["discard_size"] - len(v["hand"])
    check(0 <= v["deck_size"] <= sum(c["remaining"] for c in v["deck"]), "deck count mismatch")
    v["shop"] = v["pack"] = None
    if s.get("shop"):  # A pack opened in the shop leaves the shop on view.
        v["shop"] = {name: area(s["shop"].get(wire)) for name, wire in SHOP_AREAS}
        v["current_round"]["reroll_cost"] = s["shop"].get("reroll_cost", v["current_round"]["reroll_cost"])
    check(phase != "shop" or v["shop"], "shop missing")
    if phase == "pack_opening":
        v["pack"] = dict(kind=s["pack"]["kind"], choices_remaining=s["pack"]["choices_remaining"],
                         cards=area(s["pack"]["cards"]))
        check(v["pack"]["cards"], "empty pack")
    return v


class Memory:
    """What the policy remembers between decisions of one run. All of it was on screen earlier."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.cleared, self.round, self.jokers, self.back = 0, 0, [], None

    def update(self, view):
        g, run = view["game"], view["run"]
        who = (run["back"], run["stake"])
        if who != self.back or g["round"] < self.round or (g["round"] == 0 and g["blind_on_deck"] == "Small"):
            self.reset()
        self.back, self.round = who, g["round"]
        # Hieroglyph lowers the ante, so the highest one seen counts.
        self.cleared = min(8, max(self.cleared, g["ante"] - 1))
        if view["phase"] == "blind_select" and g["blind_on_deck"] == "Boss":
            self.jokers = capture_public_joker_keys(view)


# ---- win estimate -------------------------------------------------------------------------------

@torch.no_grad()
def survival(critic, pack):
    """Raw head outputs: the chance to clear antes 1 to 8 under the training policy."""
    if critic is None:
        return None
    batch = collate_state_v231([pack])
    batch["power"] = power_of([pack])
    p = critic(batch)[1][0].double().tolist()
    return p if len(p) == 8 and all(math.isfinite(x) and 0 <= x <= 1 for x in p) else None


def shifted(p, by):
    p = min(1 - 1e-6, max(1e-6, p))
    return 1 / (1 + (1 - p) / p * math.exp(-by))


def outlook(raw, view, cleared, shift=None):
    """The wire's win chance, the eight-step road and how far to trust them.

    In simulated blue/gold runs the critic's chances for antes 1 to 7 fit what happened, but it is too careful about the
    last step. The chance to clear ante 8 once ante 7 is cleared gets `shift` in log-odds. The manifest holds the shift of
    each model, or null while there is no check for it. See check_calibration.py.
    """
    if raw is None:
        return dict(win=None, curve=None, basis="none")
    curve = [1.0 if k < cleared else p for k, p in enumerate(raw)]
    for k in range(1, 8):  # Clearing a later ante includes clearing this one.
        curve[k] = min(curve[k], curve[k - 1])
    basis = "raw" if view["run"]["back"] == BACK and view["run"]["stake"] == STAKE else "outside"
    if basis == "raw" and shift is not None and cleared < 8:
        basis = "sim"
        curve[7] = curve[6] * shifted(curve[7] / max(curve[6], 1e-9), shift)
    return dict(win=curve[7], curve=curve, basis=basis)


# ---- recommendation -----------------------------------------------------------------------------

def decide(actor, obs, raw, cleared, memory):
    """The same pipeline as the evaluation of this checkpoint: greedy, then the play polish."""
    forced, pack = build_decision_v231(obs, raw, pre_boss_jokers=memory, max_ante_cleared=cleared, game=None)
    if forced is not None:
        act, plan = forced
        pack = encode_state_tokens_v231(obs, raw, pre_boss_jokers=memory, max_ante_cleared=cleared)
        pack["c_extra"], _ = features(obs, [act])
        return act, plan, pack
    pack["c_extra"], now = features(obs, pack["actions"])
    pack["p_ptr"], pack["p_feat"] = plan_table(pack)
    phase = np.array([PHASE_TO_GROUP[pack["phase"]]], dtype=np.int64)
    (a, p), = infer(actor, [pack], phase, TEMPS, None, greedy=True)[0]
    act, plan = resolve_action(pack, int(a), int(p))
    if act[0] == "PlayHand" and now is not None:
        plan = polish(pack["_battle"], plan, float(now[a]), pack["_budget"])
    return act, plan, pack


def to_wire(act, order):
    """Slots in the current order of the table. For a play they are listed in scoring order."""
    kind = act[0]
    if kind in ("PlayHand", "Discard"):
        return kind, [order[i] + 1 for i in act[1]]
    if kind == "SellCard":
        return ("SellJoker" if act[1] == "jokers" else "SellConsumable"), [act[2] + 1]
    if kind in ("UseConsumable", "PickPackCard", "BuyAndUse"):
        targets = act[2] if len(act) > 2 and act[2] else []
        return kind, [act[1] + 1] + [order[i] + 1 for i in targets]
    if kind in ("BuyCard", "RedeemVoucher", "OpenBooster"):
        return WIRE.get(kind, kind), [act[1] + 1]
    return WIRE.get(kind, kind), []


def recommend(actor, view, critic=None, memory=None, shift=None):
    start = time.perf_counter()
    memory = memory or Memory()
    memory.update(view)
    g = Game.from_player_view(view)
    obs = public_obs(view)
    act, plan, pack = decide(actor, obs, raw_legal_actions(g), memory.cleared, memory.jokers)
    moves = plan.bind(act).moves(act, len(obs["hand"]))
    order = list(range(len(obs["hand"])))
    for move in moves:
        why = g.check(move)
        check(why is None, f"illegal {move[0]}: {why}")
        if move[0] == "SwapHandLeft":
            i = move[1]
            order[i-1], order[i] = order[i], order[i-1]
        if move is not moves[-1]:
            g.step(move)
    action, slots = to_wire(moves[-1], order)
    return dict(action=action, slots=slots,
                jokers=[j + 1 for j in plan.joker_perm] if plan.joker_swaps else [],
                hand=[i + 1 for i in order] if order != sorted(order) else [],
                **outlook(survival(critic, pack), view, memory.cleared, shift),
                ms=round(1000 * (time.perf_counter() - start), 1))


# ---- process --------------------------------------------------------------------------------------

def stay_offline(event, args):
    if event in NETWORK:
        raise PermissionError("the advisor works offline")


def setup():
    """The settings of the evaluation runs. fast_plan gives the same plans with fewer engine calls."""
    configure(strict=True)
    torch.set_num_threads(1)
    fast_plan.install()


class Models:
    """Both actors with the critic of the same run. Every file has to be the released one."""
    def __init__(self, folder):
        self.folder = Path(folder)
        info = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.actors = {name: load_v24(self.file(x), "cpu") for name, x in info["actors"].items()}
        self.shifts = {name: x["win_shift"] for name, x in info["actors"].items()}
        self.critic = load_critic(torch.load(self.file(info["critic"]), map_location="cpu", weights_only=True)).eval()

    def file(self, item):
        path = self.folder / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise SystemExit(f"{path.name} is damaged")
        return path

    def answer(self, name, view, memory=None):
        check(name in self.actors, f"unknown model {name}")
        return dict(recommend(self.actors[name], view, self.critic, memory, self.shifts[name]), model=name)


def main(folder):
    sys.addaudithook(stay_offline)
    setup()
    models, base, memory = Models(folder), template(), Memory()
    for name in models.actors:  # The first call is slow
        models.answer(name, {k: v for k, v in base.items() if not k.startswith("_")})
    print(json.dumps(dict(ready="road-advisor/0.4", models=sorted(models.actors))), flush=True)
    for line in sys.stdin:
        try:
            ask = json.loads(line)
            result = models.answer(ask["model"], restore(base, ask["table"]), memory)
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(sys.argv[2])
