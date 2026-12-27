"""Asks the offline worker recorded questions and compares its answers with the original ones.

    python parity.py CASES.jsonl.gz [FROM TO]
"""
import gzip
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))    # The bundled Python runs isolated.
import bridge

TOLERANCE = 1e-3    # Of a chance. Other processors round the last digits of a sum differently.


def cases(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def same(reply, wanted):
    return "error" not in reply and all(reply.get(k) == wanted[k] for k in ("action", "slots", "jokers", "hand", "basis"))


def gap(reply, wanted):
    return max(abs(a - b) for a, b in zip(reply["curve"], wanted["curve"]))


def run(worker, rows, note=lambda done: None):
    """Differences, the largest gap between two chances and the milliseconds of every answer."""
    different, widest, spent = [], 0.0, []
    for i, row in enumerate(rows):
        for model in ("single", "average"):
            start = time.perf_counter()
            worker.send(bridge.question(model, json.dumps(row["table"]).encode()))
            reply = worker.poll(bridge.REPLY_LIMIT) or {"error": "no answer"}
            spent.append(1000 * (time.perf_counter() - start))
            if not same(reply, row[model]):
                different.append((i, model, reply.get("error") or [reply[k] for k in ("action", "slots", "jokers", "hand")],
                                  [row[model][k] for k in ("action", "slots", "jokers", "hand")]))
            elif reply.get("curve"):
                widest = max(widest, gap(reply, row[model]))
        note(i + 1)
    return different, widest, spent


def main(path, first=0, last=None):
    rows = cases(Path(path))[int(first):int(last) if last else None]
    start = time.perf_counter()
    worker = bridge.Worker(bridge.command(), bridge.environment())
    try:
        hello = worker.poll(bridge.START_LIMIT)
        print("ready after", round(time.perf_counter() - start, 1), "s:", hello, flush=True)
        different, widest, spent = run(worker, rows)
    finally:
        worker.close()
    for d in different[:20]:
        print("different:", *d)
    spent.sort()
    print(f"{2 * len(rows)} answers, {len(different)} different, largest gap of a chance {widest:.2e}, "
          f"median {spent[len(spent) // 2]:.0f} ms, slowest {spent[-1]:.0f} ms")
    return bool(different or widest > TOLERANCE)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
