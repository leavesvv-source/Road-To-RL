"""Development only: records simulated games as questions with the answers of the original project code.

    python -m advisor.record_answers SINGLE.pt AVERAGE.pt single|average NAME > cases.jsonl    (on the lab CPU)

One line per snapshot: the table, and the reply of each model. `few` marks a thin selection with its own memory, which
ships with the package for the self-check. NAME only labels this simulated game.
"""
import json
import sys

from advisor import emulate, policy
from advisor.policy import BACK, STAKE, Game, Memory, player_view, torch

EVERY = 23


def main(single, average, player, name):
    policy.setup()
    actors = dict(single=policy.load_v24(single, "cpu"), average=policy.load_v24(average, "cpu"))
    critic = policy.load_critic(torch.load(single, map_location="cpu", weights_only=False)).eval()
    base, g = policy.template(), Game.new(BACK, STAKE, name)
    playing, asked, few = Memory(), Memory(), Memory()
    count = sorts = 0

    def both(table, memory):
        return {m: policy.recommend(a, policy.restore(base, table), critic, memory) for m, a in actors.items()}

    while g.phase.value != "game_over" and not (g.ante > 8 or g.won):
        view = player_view(g, 7)
        table = emulate.export(view)
        if table is None:
            playing.update(view)
            reply = policy.recommend(actors[player], view, critic, playing)
        else:
            table = json.loads(json.dumps(table))
            reply = policy.recommend(actors[player], policy.restore(base, table), critic, playing)
            row = dict(table=table, **both(table, asked))
            if count % EVERY == 0:
                row["few"] = both(table, few)
            count += 1
            print(json.dumps(row, separators=(",", ":")), flush=True)
        moves, sorting = emulate.moves(reply)
        if sorting and sorts >= 2:
            moves, sorting = emulate.moves(dict(reply, jokers=[], hand=[]))
        sorts = sorts + 1 if sorting else 0
        for move in moves:
            assert g.check(move) is None, (move, g.check(move))
            g.step(move)


if __name__ == "__main__":
    main(*sys.argv[1:])
