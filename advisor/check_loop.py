"""Closed loop on the lab CPU: the policy sees only the exported snapshot and acts one click at a time.

    python -m advisor.check_loop ACTOR.pt CRITIC.pt PREFIX GAMES SECONDS [full|contract] > rows.jsonl

Prints one line per game: outcome, clicks, hand-overs, and the raw critic outputs of every third decision.
"""
from collections import Counter
import json
import sys
import time

from advisor import emulate, policy
from advisor.policy import BACK, STAKE, Game, player_view, torch

# The click set of the first 0.3 contract. A pack cannot be handled there, so none is opened.
CONTRACT = {"PlayHand", "Discard", "BuyCard", "RedeemVoucher", "Reroll", "NextRound", "SelectBlind", "SkipBlind",
            "CashOut", "SkipPack", "SwapJokersLeft", "SwapJokersRight", "SwapHandLeft", "SwapHandRight", "SortHand"}


def play(actor, critic, base, seed, seen):
    g, memory = Game.new(BACK, STAKE, seed), policy.Memory()
    stats, trace, sorts, step = Counter(), [], 0, 0
    while g.phase.value != "game_over" and not (g.ante > 8 or g.won):
        view = player_view(g, 7)
        snap = emulate.export(view)
        step += 1
        if snap is None:  # Hidden cards. The mod hands over; a person seeing the same view plays on.
            memory.update(view)
            reply = policy.recommend(actor, view, critic, memory)
            stats["handover"] += 1
        else:
            reply = policy.recommend(actor, policy.restore(base, json.loads(json.dumps(snap))), critic, memory)
            stats[reply["action"]] += 1
            if step % 3 == 0 and seen:
                trace.append([view["phase"][:4], view["game"]["ante"], *[round(x, 4) for x in seen[-1]]])
        moves, sorting = emulate.moves(reply)
        if sorting and sorts >= 2:  # The mod stops here and asks for help. Do the wanted action anyway.
            stats["sort_loop"] += 1
            moves, sorting = emulate.moves(dict(reply, jokers=[], hand=[]))
        sorts = sorts + 1 if sorting else 0
        stats["sorts"] += sorting
        for move in moves:
            why = g.check(move)
            if why:
                raise RuntimeError(f"{seed}: {move} refused: {why}")
            g.step(move)
    return dict(seed=seed, won=bool(g.won or g.ante > 8), ante=min(8, g.ante), clicks=step, stats=dict(stats), trace=trace)


def main(weights, critic, prefix, games, seconds, mode="full"):
    policy.setup()
    actor, base = policy.load_v24(weights, "cpu"), policy.template()
    critic = policy.load_critic(torch.load(critic, map_location="cpu", weights_only=False)).eval()
    seen, inner, legal, start = [], policy.survival, policy.raw_legal_actions, time.time()

    def survival(*args):
        seen[:] = [inner(*args)]
        return seen[0]
    policy.survival = survival
    if mode == "contract":
        def allowed(g):
            raw = legal(g)
            kept = [a for a in raw if a[0] in CONTRACT]
            return kept if any(not a[0].startswith(("Swap", "Sort")) for a in kept) else raw
        policy.raw_legal_actions = allowed
    for i in range(int(games)):
        if time.time() - start > float(seconds):
            break
        try:
            row = play(actor, critic, base, f"{prefix}{i:04d}", seen)
        except Exception as e:
            row = dict(seed=f"{prefix}{i:04d}", error=f"{type(e).__name__}: {e}"[:400])
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
