"""Development only: fits and checks the win estimate on games recorded by check_loop.py. Needs numpy.

    python check_calibration.py "fit/*.jsonl" "test/*.jsonl"

The critic was trained on the exploring policy, while the advice is greedy and polished. In the simulator its chances for
antes 1 to 7 fit the outcomes, and only the last step is too careful. So the chance to clear ante 8 once ante 7 is
cleared gets one shift in log-odds, and nothing else changes. This repeats the rule in policy.outlook.

Every sampled decision counts the same: a weight that depends on the length of the game would depend on its outcome.
Intervals resample whole games, because decisions of one game are not independent.
"""
import glob
import json
import sys

import numpy as np


def load(pattern):
    rows = [json.loads(line) for f in sorted(glob.glob(pattern)) for line in open(f)]
    broken = [r for r in rows if "error" in r]
    print(f"{pattern}: {len(rows)} games, {len(broken)} broken", *[r["error"] for r in broken[:3]])
    return [r for r in rows if "error" not in r and r["trace"]]


def points(rows):
    """Ante, the eight raw heads, the outcomes for all eight antes and the game, for every sampled decision."""
    ante, heads, happened, game = [], [], [], []
    for i, r in enumerate(rows):
        for t in r["trace"]:
            ante.append(max(1, t[1]))
            heads.append(t[2:])
            happened.append([float(r["won"] or r["ante"] > k) for k in range(1, 9)])
            game.append(i)
    return np.array(ante), np.array(heads), np.array(happened), np.array(game)


def shown(ante, heads, b):
    q = np.where(np.arange(1, 9) < ante[:, None], 1.0, np.clip(heads, 1e-6, 1 - 1e-6))
    q = np.minimum.accumulate(q, axis=1)
    last = np.clip(q[:, 7] / q[:, 6], 1e-6, 1 - 1e-6)
    q[:, 7] = q[:, 6] / (1 + (1 - last) / last * np.exp(-b))
    return q


def fit(rows):
    ante, heads, y, _ = points(rows)
    grid = np.arange(-1, 5.001, 0.05)
    scores = [loss(shown(ante, heads, b)[:, 7], y[:, 7]).mean() for b in grid]
    print("log loss by shift:", " ".join(f"{b:.1f}:{x:.4f}" for b, x in list(zip(grid, scores))[::10]))
    return float(grid[np.argmin(scores)])


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def report(rows, b, draws=1000):
    rng = np.random.default_rng(0)
    n = len(rows)
    print(f"won {np.mean([r['won'] for r in rows]):.3f} of {n} games, shift {b:.2f}")
    ante, heads, happened, game = points(rows)
    after = shown(ante, heads, b)
    for k in range(1, 9):
        m = ante <= k
        p, q, y = heads[m, k - 1], after[m, k - 1], happened[m, k - 1]
        per_game = np.stack([np.bincount(game[m], v, n) for v in (np.ones_like(p), q - y, loss(p, y) - loss(q, y))])
        size, bias, gain = per_game[:, rng.integers(0, n, (draws, n))].sum(-1)
        lo, hi = np.percentile(bias / size, [2.5, 97.5])
        glo, ghi = np.percentile(gain / size, [2.5, 97.5])
        print(f"ante {k}: raw {p.mean():.3f} shown {q.mean():.3f} happened {y.mean():.3f} | shown - happened "
              f"[{lo:+.3f}, {hi:+.3f}] | log loss {loss(p, y).mean():.4f} -> {loss(q, y).mean():.4f}, gain [{glo:+.4f}, {ghi:+.4f}]")
    q, y = after[:, 7], happened[:, 7]
    for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .8), (.8, .9), (.9, .95), (.95, 1.01)):
        m = (q >= lo) & (q < hi)
        if m.any():
            print(f"shown {lo:.2f}-{min(1, hi):.2f}: {m.sum():6d} decisions in {len(set(game[m])):3d} games, "
                  f"shown {q[m].mean():.3f} happened {y[m].mean():.3f}")


if __name__ == "__main__":
    train = load(sys.argv[1])
    shift = float(sys.argv[3]) if len(sys.argv) > 3 else fit(train)
    print("— same games as the fit —")
    report(train, shift)
    if len(sys.argv) > 2:
        print("— other games —")
        report(load(sys.argv[2]), shift)
