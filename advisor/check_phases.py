"""Lab CPU regression: a decision from the exported snapshot must equal the native one, feature by feature.

    ACTOR.pt CRITIC.pt PREFIX SECONDS

Plays simulated games and compares every decision where the policy has a choice. Prints a summary, fails on a difference.
"""
from collections import Counter
import json
import sys
import time

from advisor import emulate
from advisor.policy import (
    Game, Memory, PHASE_TO_GROUP, TEMPS, build_decision_v231, features, infer, load_critic, load_v24, np, plan_table,
    public_obs, raw_legal_actions, restore, setup, survival, template, torch,
)
from stage8_v24.transport import Episode

FIELDS = ("s_type", "s_obj", "s_slot", "s_num", "c_num", "c_kind", "c_sel", "c_extra", "p_feat")


def main(weights, critic, prefix, seconds):
    setup()
    actor, base = load_v24(weights, "cpu"), template()
    critic = load_critic(torch.load(critic, map_location="cpu", weights_only=False)).eval()
    counts, end, i = Counter(), time.time() + float(seconds), 0

    def pick(pack):
        phase = np.array([PHASE_TO_GROUP[pack["phase"]]], dtype=np.int64)
        (a, p), = infer(actor, [pack], phase, TEMPS, None, greedy=True)[0]
        return int(a), int(p)

    while time.time() < end:
        ep, memory = Episode(f"{prefix}{i:03d}", polish=True), Memory()
        i += 1
        while ep.pack is not None and time.time() < end:
            view, native = ep.obs, ep.pack
            native["p_ptr"], native["p_feat"] = plan_table(native)
            choice = pick(native)
            snap = emulate.export(view)
            if snap is None:
                memory.update(view)
                counts["hidden cards"] += 1
            else:
                rebuilt = restore(base, json.loads(json.dumps(snap)))
                memory.update(rebuilt)
                obs = public_obs(rebuilt)
                forced, pack = build_decision_v231(obs, raw_legal_actions(Game.from_player_view(rebuilt)),
                                                   pre_boss_jokers=memory.jokers, max_ante_cleared=memory.cleared, game=None)
                good = forced is None
                if good:
                    pack["c_extra"], _ = features(obs, pack["actions"])
                    pack["p_ptr"], pack["p_feat"] = plan_table(pack)
                    good = (all(native[k].shape == pack[k].shape and np.allclose(native[k], pack[k], atol=1e-5) for k in FIELDS)
                            and pick(pack) == choice and np.allclose(survival(critic, native), survival(critic, pack), atol=1e-6))
                counts[view["phase"], "same" if good else "DIFFERENT"] += 1
            ep.step(*choice)
    print(json.dumps({" ".join(k) if isinstance(k, tuple) else k: n for k, n in sorted(counts.items(), key=str)}), i, "games")
    return any("DIFFERENT" in k for k in counts)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
