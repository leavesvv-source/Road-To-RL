"""Development only: turns the output of record_answers.py into the comparison files.

    python pack_cases.py MANIFEST.json OUT_DIR GAME.jsonl...

full.jsonl.gz holds every snapshot, few.jsonl.gz the thin selection that ships with the package. The recordings hold the
critic's raw chances. The shift of the manifest is added here by the rule of policy.outlook (all games are blue/gold).
"""
import gzip
import json
import math
from pathlib import Path
import sys

FIELDS = ("action", "slots", "jokers", "hand", "curve", "basis")


def expected(reply, shift):
    reply = {k: reply[k] for k in FIELDS}
    curve = list(reply["curve"])
    assert reply["basis"] == "raw"
    if shift is not None:
        last = min(1 - 1e-6, max(1e-6, curve[7] / max(curve[6], 1e-9)))
        curve[7] = curve[6] / (1 + (1 - last) / last * math.exp(-shift))
        reply["basis"] = "sim"
    return dict(reply, curve=[round(x, 9) for x in curve])


def save(path, rows, shifts):
    text = "".join(json.dumps(dict(table=r["table"], **{m: expected(r[m], s) for m, s in shifts.items()}), separators=(",", ":")) + "\n"
                   for r in rows)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as z:
        z.write(text.encode())
    print(path, len(rows), "snapshots", path.stat().st_size, "bytes")


def main(manifest, out, *games):
    actors = json.loads(Path(manifest).read_text(encoding="utf-8"))["actors"]
    shifts = {m: a["win_shift"] for m, a in actors.items()}
    rows = [json.loads(line) for g in games for line in open(g, encoding="utf-8")]
    save(Path(out) / "full.jsonl.gz", rows, shifts)
    save(Path(out) / "few.jsonl.gz", [dict(r["few"], table=r["table"]) for r in rows if "few" in r], shifts)


if __name__ == "__main__":
    main(*sys.argv[1:])
