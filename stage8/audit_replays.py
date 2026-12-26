"""Offline audit of the actual training sources, discarding samples after each tape."""
import gzip
import json
import multiprocessing
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from jackdaw.core.game import Game

from stage2.control import BACK, STAKE, FREE_ACTION_KINDS, DEFAULT_MAX_FREE_MOVES, verify_tape
from stage8.pretrain import _init_extract_worker, _extract_one_tape
from stage8.rollout import _EnvSlot, make_fast_scorer


def audit_one(rec):
    samples, stats = _extract_one_tape(rec)
    assert samples
    assert all(stats[k+"_tot"] == stats[k+"_cov"] for k in ("shop","combat","blind","cash"))
    assert all(0 <= x["label"] < len(x["feat"]["c_kind"]) and
               np.isfinite(x["feat"]["c_num"]).all() and np.isfinite(x["feat"]["s_num"]).all()
               for x in samples)
    streak = 0
    g = Game.new(BACK, STAKE, rec["seed"])
    for mv in rec["tape"]:
        streak = streak + 1 if mv[0] in FREE_ACTION_KINDS else 0
        assert streak <= DEFAULT_MAX_FREE_MOVES
        g.step(mv)
    expected = rec.get("final_state_hash") or g.state_hash()
    assert g.state_hash() == expected and verify_tape(rec["seed"],rec["tape"],expected,back=BACK,stake=STAKE)
    return Counter(stats, tapes=1, samples=len(samples), raw=len(rec["tape"]))


def sources():
    with gzip.open("data/blue-8/tapes.jsonl.gz","rt") as f:
        z = list(map(json.loads,f))
    yield "Zenith-3",z
    seen = {r["seed"] for r in z}
    extra = []
    for s in (17,29,43):
        with Path(f"results/stage7/r{s}_s7c_full/wins.jsonl").open() as f:
            for rec in map(json.loads,f):
                if len(extra) == 300:
                    break
                if not rec.get("is_curriculum") and rec.get("tape") and rec["seed"] not in seen:
                    seen.add(rec["seed"])
                    extra.append(rec)
    yield "S7-C",extra


def stress_rollout(count=100):
    """Exercise the actual slot, including menu choices, over generated games."""
    scorer = make_fast_scorer()
    rng = random.Random(77)
    stats = Counter()
    for i in range(count):
        slot = _EnvSlot(scorer)
        seed = f"V22_SMOKE_{i}"
        slot.reset(seed,41)
        done = None
        while done is None:
            _, done = slot.step_until_decision()
            if done:
                break
            pack = slot.pending_pack
            acts = pack["actions"]
            weights = [4 if a[0] in ("SelectBlind","PlayHand","CashOut","ChooseCards","ArrangeHand",
                                     "UseConsumable","OpenBooster") else 1 for a in acts]
            if (pack["phase"]=="combat" and i%2==0 and any(a[0]=="PlayHand" for a in acts)
                    and rng.random()<.65):
                idx = int(pack["c_num"][:,3].argmax())
            else:
                idx = rng.choices(range(len(acts)),weights=weights)[0]
            stats[acts[idx][0]] += 1
            done = slot.apply_action(idx,0.,0.)
        assert done["end_reason"] in ("lost","won"), (i,done.get("error"))
        assert verify_tape(seed,slot.suffix_tape,slot.g.state_hash(),back=BACK,stake=STAKE)
        stats["games"] += 1
        stats["moves"] += len(slot.suffix_tape)
    return stats


if __name__ == "__main__":
    start = time.monotonic()
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_extract_worker) as pool:
        for name, records in sources():
            total = Counter()
            for i,count in enumerate(pool.map(audit_one,records,chunksize=2)):
                total.update(count)
                if i%100 == 99:
                    print(name,i+1,round(time.monotonic()-start,1),flush=True)
            print(name,total,flush=True)
    print("Generated games",stress_rollout(),flush=True)
