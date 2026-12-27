"""Development only: plays the game's part against the real bridge and the real offline worker.

    python check_bridge.py APP_DIR CASES.jsonl.gz COUNT

Writes recorded snapshots into a temporary folder, waits for the advice file, compares it with the recorded answer, changes the
model on the way, and at the end checks that closing the launcher's pipe ends the bridge. Run it with the bundled Python.
"""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time


def ask(folder, raw, model, limit, ending):
    """Shows the snapshot and returns the advice lines for exactly this snapshot and model."""
    outbox, end, beat = folder / "road-advice.txt", time.time() + limit, 0
    while time.time() < end:
        if time.time() - beat > 1:  # The mod repeats an unchanged snapshot, too.
            (folder / "road-advisor.json").write_bytes(raw + ending)
            beat = time.time()
        try:
            data = outbox.read_bytes()
        except OSError:
            data = b""
        if data.startswith(raw + b"\n") and data.endswith(b"model=" + model.encode() + b"\n"):
            return data.decode().split("\n")[1:]
        time.sleep(0.02)
    raise SystemExit(f"no advice from {model} within {limit} s")


def main(app, cases, count):
    app = Path(app).resolve()
    sys.path.insert(0, str(app))
    import bridge
    import parity
    rows = parity.cases(cases)
    rows = rows[::max(1, len(rows) // int(count))][:int(count)]
    spent, wrong = [], 0
    # A pipe can block the bridge when its Windows console output exceeds the buffer.
    with TemporaryDirectory() as tmp, TemporaryFile() as log:
        folder = Path(tmp)
        proc = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", str(app / "bridge.py"), "--folder", tmp],
                                stdin=subprocess.PIPE, stdout=log)
        try:
            for i, row in enumerate(rows):
                model = "average" if i % 10 >= 5 else "single"
                if model != bridge.chosen(folder):
                    bridge.choose(folder, model)
                raw = json.dumps(row["table"], separators=(",", ":")).encode()
                start = time.perf_counter()
                lines = ask(folder, raw, model, bridge.START_LIMIT if i == 0 else 20, b"\r\n" if i % 2 else b"\n")
                spent.append(time.perf_counter() - start)
                # The memory of earlier boss blinds differs in a thinned game, so compare with the worker's rules, not every slot.
                action = lines[0].split(" ")[0]
                wrong += action not in (row[model]["action"], "Skip") or action == "Skip"
        finally:
            proc.stdin.close()
            code = proc.wait(timeout=20)
            log.seek(0)
            text = log.read().decode("utf-8")
    print("\n".join(text.splitlines()[:3]))
    middle = sorted(spent[1:])[len(spent) // 2 - 1]
    print(f"{len(rows)} snapshots, {wrong} other actions, first answer after {spent[0]:.1f} s, then median {1000 * middle:.0f} ms, "
          f"bridge ended with code {code}")
    return bool(wrong or code)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
