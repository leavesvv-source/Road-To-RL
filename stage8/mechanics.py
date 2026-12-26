"""Public Jackdaw rules and compact, expandable selections for the V2 policy."""
from __future__ import annotations

import math

import numpy as np
from jackdaw.engine import data

import bc_pilot
from stage2.control import DEFAULT_MAX_FREE_MOVES, FREE_ACTION_KINDS
from stage2.tactics import HAND_TYPES, RANK_TO_IDX, SUIT_TO_IDX, _eval_subset_hand, _f
from stage5.actions import TAROT_TARGET_SPECS
from stage8.hand_order import forced_indices
from stage8.vocab import ACTION_KIND_TO_ID, obj_id

STATE_NUM_DIM = 48
CAND_NUM_DIM = 72
CENTERS = data.load("centers")
SELECTORS = {"ChooseCards", "ArrangeHand", "Extend"}
TARGETED = {"UseConsumable", "BuyAndUse", "PickPackCard"}
FACE = {"Jack", "Queen", "King"}
ROUND_TARGETS = {"j_idol": "idol_card", "j_ancient": "ancient_card",
                 "j_mail": "mail_card", "j_castle": "castle_card"}


def hand_id(name):
    return (HAND_TYPES.index(name) + 1) / 12 if name in HAND_TYPES else 0.


def rank(card):
    return (RANK_TO_IDX.get(card.get("rank"), -1) + 1) / 13


def suit(card):
    return (SUIT_TO_IDX.get(card.get("suit"), -1) + 1) / 4


def runtime(j, cr):
    ab = j.get("ability") or {}
    ex = ab.get("extra")
    x = ex if isinstance(ex, dict) else {}
    target = cr.get(ROUND_TARGETS.get(j.get("key"))) or {}
    return (
        _f(ab.get("mult")) / 50, _f(ab.get("x_mult")) / 5, _f(x.get("chips")) / 200,
        _f(ab.get("invis_rounds")) / 2, _f(ab.get("loyalty_remaining")) / 5,
        _f(ab.get("yorick_discards")) / 23, _f(ab.get("caino_xmult")) / 5,
        _f(ex) / 30, _f(x.get("mult")) / 25, _f(x.get("xmult", x.get("Xmult"))) / 5,
        _f(x.get("dollars")) / 10, _f(x.get("d_remaining")) / 4,
        rank(target), suit(target), hand_id(ab.get("to_do_poker_hand") or x.get("poker_hand")),
        _f(ab.get("extra_value")) / 20, _f(ab.get("t_mult")) / 20, _f(ab.get("t_chips")) / 100,
        _f(ab.get("h_size")) / 5, _f(ab.get("d_size")) / 5,
        _f(x.get("h_size")) / 5, _f(x.get("h_plays")) / 5, _f(x.get("odds")) / 10,
        bool(j.get("shaking")), bool(j.get("sellable")), bool((j.get("stickers") or {}).get("pinned")),
        _f(ab.get("bonus")) / 100, _f(ab.get("perma_bonus")) / 100,
        _f(x.get("chip_mod")) / 20, _f(x.get("discards")) / 23,
    )


def active(obs):
    return {j.get("key") for j in obs.get("jokers") or () if not j.get("face_down") and not j.get("debuff")}


def classify(hand, sub, keys):
    return _eval_subset_hand(hand, sub, "j_four_fingers" in keys, "j_shortcut" in keys,
                             "j_smeared" in keys, "j_splash" in keys)


def blocked(bl, name, length):
    if bl.get("disabled"):
        return False
    k = bl.get("key")
    return ((k == "bl_eye" and name in (bl.get("eye_hands") or ())) or
            (k == "bl_mouth" and bool(bl.get("mouth_hand")) and name != bl["mouth_hand"]) or
            (k == "bl_psychic" and length != 5))


def _matches(c, target, keys):
    if not target or c.get("face_down") or c.get("key") == "m_stone":
        return False
    if target.get("rank") and target["rank"] != c.get("rank"):
        return False
    s = target.get("suit")
    return (not s or c.get("suit") == s or (c.get("key") == "m_wild" and not c.get("debuff"))
            or ("j_smeared" in keys and (s in ("Clubs", "Spades")) == (c.get("suit") in ("Clubs", "Spades"))))


def growth_subsets(obs, subsets, keys, can_disc):
    """Add opportunities that damage ranking alone usually prunes."""
    hand, cr = obs["hand"], obs["current_round"]
    forced = set(forced_indices(hand))
    plays, disc = {}, {}
    def add(group, idxs):
        t = tuple(sorted(forced.union(idxs)))
        if t and len(t) <= 5:
            group[t] = None

    if not cr.get("hands_played") and keys & {"j_dna", "j_sixth_sense"}:
        for i, c in enumerate(hand):
            if (not forced or forced == {i}) and ("j_dna" in keys or c.get("rank") == "6"):
                add(plays, [i])
    if keys & {"j_green_joker", "j_ride_the_bus", "j_supernova", "j_space", "j_obelisk",
               "j_wee", "j_vampire", "j_todo_list", "j_square", "j_trousers", "j_runner"}:
        low = sorted(range(len(hand)), key=lambda i: rank(hand[i]))
        if low:
            add(plays, low[:1])
        if "j_square" in keys and len(hand) >= 4:
            add(plays, [i for i in low if i not in forced][:max(0, 4-len(forced))])
        for key, test in (("j_wee", lambda c: c.get("rank") == "2"),
                          ("j_vampire", lambda c: c.get("key") not in (None, "c_base"))):
            if key in keys:
                add(plays, [i for i in low if test(hand[i])][:5-len(forced)])
        if keys & {"j_runner", "j_trousers", "j_todo_list", "j_obelisk", "j_supernova", "j_space"}:
            wanted = {((j.get("ability") or {}).get("to_do_poker_hand")) for j in obs["jokers"]}
            wanted.discard(None)
            if "j_runner" in keys:
                wanted.update(("Straight", "Straight Flush"))
            if "j_trousers" in keys:
                wanted.update(("Two Pair", "Full House", "Flush House"))
            if keys & {"j_obelisk", "j_supernova", "j_space"}:
                wanted.update(HAND_TYPES)
            for t in subsets:
                if not wanted:
                    break
                if len(t) < 4 and not any(x in wanted for x in HAND_TYPES[:4]):
                    continue
                name, _ = classify(hand, t, keys)
                if name in wanted:
                    add(plays, t)
                    wanted.remove(name)
    if can_disc:
        if not cr.get("discards_used") and "j_trading" in keys:
            for i in range(len(hand)):
                if not forced or forced == {i}:
                    add(disc, (i,))
        if not cr.get("discards_used") and "j_burnt" in keys:
            seen = set()
            for t in subsets:
                name, _ = classify(hand, t, keys)
                if name not in seen:
                    add(disc, t)
                    seen.add(name)
        for jk in ("j_castle", "j_mail"):
            if jk in keys:
                target = cr.get(ROUND_TARGETS[jk])
                add(disc, [i for i, c in enumerate(hand) if _matches(c, target, keys)][:5-len(forced)])
        for i, c in enumerate(hand):
            if c.get("seal") == "Purple":
                add(disc, (i,))
        if "j_hit_the_road" in keys:
            add(disc, [i for i,c in enumerate(hand) if c.get("rank") == "Jack"][:5-len(forced)])
        if "j_faceless" in keys:
            add(disc, [i for i,c in enumerate(hand) if c.get("rank") in FACE or "j_pareidolia" in keys][:5-len(forced)])
    # Preserve economic cards even if a larger selection would score more now.
    if any(c.get("key") == "m_gold" or c.get("seal") == "Blue" for c in hand):
        safe = [i for i,c in enumerate(hand) if c.get("key") != "m_gold" and c.get("seal") != "Blue"]
        add(plays, safe[:1])
        add(plays, safe[:5-len(forced)])
    return list(plays), list(disc)


def outcome(f, obs, action, keys, evaluator=None):
    """32:64 = named trigger opportunities. Random effects are eligibility, not payouts."""
    hand, cr, game = obs["hand"], obs["current_round"], obs["game"]
    sub = tuple(action[1])
    chosen = [hand[i] for i in sub]
    hidden = any(c.get("face_down") for c in chosen)
    play = action[0] == "PlayHand"
    bl = obs.get("blind") or {}
    name, scoring = evaluator.scoring_cards(sub) if evaluator is not None else classify(hand, sub, keys)
    bad = play and not hidden and blocked(bl, name, len(sub))
    ok = play and not bad and not hidden
    scored = [hand[i] for i in scoring if not hand[i].get("debuff")]
    held = [c for i,c in enumerate(hand) if i not in sub and not c.get("debuff")]
    first, first_d = not cr.get("hands_played"), not cr.get("discards_used")
    room = len(obs.get("consumables") or ()) < game.get("consumable_slots", 2)
    face = any(c.get("rank") in FACE or "j_pareidolia" in keys for c in scored)
    counts = obs.get("hands") or {}
    played = (counts.get(name) or {}).get("played", 0)
    maximum = max((v.get("played", 0) for v in counts.values()), default=0)
    has = keys.__contains__
    disc = not play
    boss = bl.get("key") if not bl.get("disabled") else None
    f[32:64] = (
        0 if hidden else hand_id(name), bad, first, first_d,
        ok and has("j_green_joker"), ok and has("j_square") and len(sub) == 4,
        ok and has("j_trousers") and name in ("Two Pair", "Full House", "Flush House"),
        ok and has("j_ride_the_bus") and face, ok and has("j_ride_the_bus") and not face,
        ok and has("j_obelisk") and played == maximum, ok and has("j_obelisk") and played < maximum,
        ok and has("j_runner") and name in ("Straight", "Straight Flush"),
        ok and has("j_wee") and any(c.get("rank") == "2" for c in scored),
        ok and has("j_vampire") and any(c.get("key") not in (None, "c_base") for c in scored),
        ok and has("j_space"), (played+1)/20 if ok and has("j_supernova") else 0,
        ok and has("j_dna") and first and len(sub) == 1,
        ok and has("j_sixth_sense") and first and len(sub) == 1 and chosen[0].get("rank") == "6" and room,
        disc and first_d and has("j_burnt"), disc and first_d and has("j_trading") and len(sub) == 1,
        sum(_matches(c, cr.get("castle_card"), keys) for c in chosen) if disc and has("j_castle") else 0,
        sum(_matches(c, cr.get("mail_card"), keys) for c in chosen) if disc and has("j_mail") else 0,
        sum(c.get("seal") == "Purple" and not c.get("debuff") for c in chosen) if disc and room else 0,
        sum(c.get("seal") == "Blue" for c in held) if room else 0, sum(c.get("key") == "m_gold" for c in held),
        disc and has("j_green_joker"), ok and boss == "bl_ox" and name == game.get("most_played_hand"),
        ok and boss == "bl_arm", play and boss == "bl_tooth", hidden,
        ok and any((j.get("ability") or {}).get("to_do_poker_hand") == name for j in obs["jokers"] if not j.get("debuff")),
        room,
    )
    f[64:67] = (sum(_matches(c, cr.get("idol_card"), keys) for c in scored) if ok and has("j_idol") else 0,
                sum(_matches(c, cr.get("ancient_card"), keys) for c in scored) if ok and has("j_ancient") else 0,
                float(not hidden and played == maximum))
    # Physical selection distinguishes identical-looking subsets and preserves positions.
    for k,i in enumerate(sub):
        f[67+k] = (i+1)/max(len(hand),1)


def joker_orders(obs, raw, remaining):
    """Every adjacent transposition, plus useful nonlocal setup moves."""
    js = obs.get("jokers") or []
    n = len(js)
    legal = {a[1] for a in raw if a[0] == "SwapJokersLeft"}
    if not remaining or not legal:
        return
    identity = tuple(range(n))
    for i in sorted(legal):
        yield identity[:i-1]+(i, i-1)+identity[i+1:]
    for i, j in enumerate(js):
        key = j.get("key")
        if key not in ("j_ceremonial", "j_blueprint", "j_brainstorm"):
            continue
        for k in range(n):
            if i == k:
                continue
            order = list(identity)
            order.remove(k)
            pos = 0 if key == "j_brainstorm" else order.index(i)+1
            if 1 < abs(k-pos) <= remaining and all(p in legal for p in range(min(k,pos)+1,max(k,pos)+1)):
                order.insert(pos,k)
                yield tuple(order)


def describe(f, obs, act, keys):
    """Non-hand consequences including slot identity and ordered copy/sacrifice targets."""
    kind = act[0]
    if kind in SELECTORS:
        if kind != "ArrangeHand":
            base = act[1]
            f[32] = ACTION_KIND_TO_ID[base[0]] / 32
            f[33] = (base[1]+1)/16 if isinstance(base[1],int) else 0
            if kind == "Extend":
                f[34] = len(act[2])/5
                f[35] = (act[2][-1]+1)/max(1,len(obs["hand"]))
                for i,idx in enumerate(act[2]):
                    f[40+i] = (idx+1)/len(obs["hand"])
                c = obs["hand"][act[2][-1]]
                f[45:49] = rank(c), suit(c), c.get("seal") == "Red", c.get("key") == "m_glass"
        return
    if kind == "ReorderJokers":
        perm = act[1]
        js = obs["jokers"]
        for i,p in enumerate(perm[:16]):
            f[32+i] = (p+1)/len(js)
        for pos,p in enumerate(perm):
            key = js[p].get("key")
            right = perm[pos+1] if pos+1<len(perm) else None
            if key == "j_ceremonial" and right is not None:
                victim = js[right]
                f[48:51] = ((right+1)/len(js), _f(victim.get("sell_cost"))/10,
                            bool((victim.get("stickers") or {}).get("eternal")))
            if key in ("j_blueprint","j_brainstorm"):
                idx = right if key == "j_blueprint" else perm[0]
                if idx is not None:
                    j = js[idx].get("key")
                    f[51:57] = ((idx+1)/len(js), j == "j_burglar", j == "j_dna", j == "j_burnt",
                                 j == "j_mime", bool(CENTERS.get(j,{}).get("blueprint_compat")))
        return
    if kind == "DirectedDeath":
        act = [act[4], act[1], act[2:4]]
        kind = act[0]
    if kind in ("SwapHandLeft","SwapHandRight","SortHand"):
        f[32] = (act[1]+1)/len(obs["hand"]) if isinstance(act[1],int) else float(act[1]=="suit")
        return
    c, price = bc_pilot.resolve_card(obs, act)
    c = c or {}
    if c.get("face_down"):
        c = {}
    key = c.get("key")
    bl = obs.get("blind") or {}
    sale = kind == "SellCard"
    joker = sale and act[1] == "jokers"
    f[32:48] = (
        joker, sale and not joker, (act[2]+1)/16 if sale else (act[1]+1)/16 if len(act)>1 else 0,
        _f(c.get("sell_cost"))/10, _f(price)/15,
        joker and not bl.get("disabled") and bl.get("key") == "bl_final_leaf",
        joker and bl.get("boss",False) and not bl.get("disabled") and key == "j_luchador",
        sale and key == "j_diet_cola", sale and key == "j_invisible" and _f((c.get("ability") or {}).get("invis_rounds")) >= 2,
        sale and "j_campfire" in keys, key == "c_fool", rank(c), suit(c),
        c.get("seal")=="Blue", c.get("seal")=="Purple", c.get("seal")=="Red",
    )
    f[48:56] = (c.get("seal")=="Gold", c.get("edition")=="foil", c.get("edition")=="holo",
                c.get("edition")=="polychrome", c.get("edition")=="negative", _f((c.get("ability") or {}).get("perma_bonus"))/50,
                kind=="RerollBoss", kind=="CashOut")
    f[71] = kind == "Reroll" and "j_flash" in keys
    if kind in TARGETED and len(act)>2 and act[2]:
        for i,t in enumerate(act[2][:3]):
            card = obs["hand"][t]
            f[56+5*i:61+5*i] = ((t+1)/len(obs["hand"]), rank(card), suit(card),
                                card.get("key") not in (None,"c_base"), bool(card.get("seal")))


def _item(obs, a):
    if a[0] == "DirectedDeath":
        a = [a[4], a[1], a[2:4]]
    if a[0] in ("ChooseCards", "Extend"):
        a = a[1]
    c, _ = bc_pilot.resolve_card(obs, a)
    return None if not c or c.get("face_down") else c.get("key")


def _combine(pack, obs, actions, keys, *, replace=False):
    if not actions and not replace:
        return pack
    nums = np.zeros((len(actions), CAND_NUM_DIM), np.float32)
    ids, kinds = [], []
    for i, a in enumerate(actions):
        kind = a[4] if a[0] == "DirectedDeath" else a[0]
        kinds.append(ACTION_KIND_TO_ID[kind])
        ids.append(obj_id(_item(obs, a)))
        if kind in ("PlayHand", "Discard"):
            nums[i,0 if kind=="PlayHand" else 22] = 1
            outcome(nums[i],obs,a,keys)
        else:
            describe(nums[i],obs,a,keys)
    out = dict(pack)
    out["actions"] = actions if replace else pack["actions"] + actions
    for k,v in (("c_kind",np.array(kinds,np.int64)), ("c_obj",np.array(ids,np.int64)), ("c_num",nums)):
        out[k] = v if replace else np.concatenate((pack[k],v))
    if replace:
        out["move_plans"] = {}
    return out


def complete(pack, obs, raw, free, evaluator=None):
    """Ensure no engine item disappears behind the shortlist or a phase-specific mask."""
    keys = active(obs)
    remaining = max(0, DEFAULT_MAX_FREE_MOVES-free)
    pack["s_num"][0,47] = remaining/DEFAULT_MAX_FREE_MOVES
    represented, orders = set(), set()
    for a, f in zip(pack["actions"], pack["c_num"]):
        if a[0] in ("PlayHand","Discard"):
            outcome(f, obs, a, keys, evaluator)
        else:
            describe(f, obs, a, keys)
        if a[0] == "DirectedDeath":
            represented.add((a[4], a[1]))
        elif a[0] == "ReorderJokers":
            orders.add(tuple(a[1]))
        elif a[0] in TARGETED:
            represented.add(tuple(a[:2]))
    more = []
    for a in raw:
        kind = a[0]
        if kind in ("PlayHand", "Discard"):
            more.append(["ChooseCards", a])
        elif kind in TARGETED:
            if tuple(a[:2]) not in represented:
                more.append(a)
            if len(a)>2 and a[2] and _item(obs,a) in TAROT_TARGET_SPECS:
                more.append(["ChooseCards", a])
        elif kind not in FREE_ACTION_KINDS and a not in pack["actions"]:
            more.append(a)
    for p in joker_orders(obs,raw,remaining):
        if p not in orders:
            orders.add(p)
            more.append(["ReorderJokers",list(p)])
    if remaining and any(a[0] in ("SwapHandLeft","SwapHandRight","SortHand") for a in raw):
        more.append(["ArrangeHand"])
    out = _combine(pack,obs,more,keys)
    out["raw"] = raw
    return out


def follow_selection(pack, obs, action, free):
    """Build one bounded, strictly deeper selection. Never touch or advance the real game."""
    raw, hand = pack["raw"], obs["hand"]
    if action[0] == "ArrangeHand":
        choices = [a for a in raw if a[0] in ("SwapHandLeft","SwapHandRight","SortHand")]
        return _combine(pack,obs,choices,active(obs),replace=True)
    base = action[1]
    kind = base[0]
    selected = tuple(action[2]) if len(action)>2 else ()
    item = _item(obs,base)
    limit, exact, _ = TAROT_TARGET_SPECS.get(item,(5,False,None))
    required = set(forced_indices(hand))
    remaining = max(0,DEFAULT_MAX_FREE_MOVES-free)
    choices = []
    if item == "c_death":
        left = {a[1] for a in raw if a[0]=="SwapHandLeft"}
        for dst in (selected or range(len(hand))):
            for src in range(len(hand)):
                if dst == src or dst-src > remaining or not required.issubset((dst,src)):
                    continue
                if not all(i in left for i in range(src+1,dst+1)):
                    continue
                if selected:
                    choices.append(["DirectedDeath",base[1],dst,src,kind])
                else:
                    choices.append(["Extend",base,(dst,)])
                    break
    else:
        def terminal(t):
            return [kind,list(t)] if kind in ("PlayHand","Discard") else [kind,base[1],list(t)]
        if selected and not exact and required.issubset(selected):
            choices.append(terminal(selected))
        for i in range(selected[-1]+1 if selected else 0,len(hand)):
            c = hand[i]
            if item == "c_aura" and (c.get("edition") or (c.get("face_down") and i not in base[2])):
                continue
            t = selected + (i,)
            missing = required.difference(t)
            if len(missing)+len(t)>limit or any(j<i for j in missing):
                continue
            if len(t)==limit or i==len(hand)-1:
                if not missing and (not exact or len(t)==limit):
                    choices.append(terminal(t))
            else:
                choices.append(["Extend",base,t])
    if not choices:
        raise ValueError(f"empty target continuation for {action}")
    page = _combine(pack,obs,choices,active(obs),replace=True)
    if kind == "PlayHand":
        _score_paths(page, obs, selected)
    return page


def _score_paths(page, obs, selected):
    """Show each continuation's best sampled completion in the CURRENT physical order.

    The short list can use automatic sorting. A manually assembled hand must
    respect the exact physical order chosen by the user/policy, including ties.
    """
    table = page["physical_scores"]
    depth = len(selected)
    best = {}
    for t, candidate in table.items():
        if len(t)>depth and t[:depth] == selected:
            k = t[depth]
            if k not in best or candidate[:2] > best[k][:2]:
                best[k] = candidate
    needed = max(1., _f(obs["blind"].get("chips"))-_f(obs["game"].get("chips")))
    top = max(1.,page["physical_top"])
    keys = active(obs)
    for a, f in zip(page["actions"],page["c_num"]):
        if a[0] == "Extend":
            item = best.get(a[2][-1])
        else:
            f[1] = len(a[1])/5
            item = table.get(tuple(a[1]))
        if item is None:
            continue  # an oversized-hand subset outside the bounded search
        est, _, sub = item
        f[2:5] = min(1.5,math.log1p(max(0,est))/15),min(1.,est/top),min(2.,est/needed)
        f[8] = est == top
        if not any(obs["hand"][i].get("face_down") for i in sub):
            f[9] = hand_id(classify(obs["hand"],sub,keys)[0])
        f[10] = len(sub)/5
        f[11] = 1.0
