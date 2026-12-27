"""Between the game and the policy: reads the public snapshot, asks the offline worker, writes the advice.

Everything stays on this computer. Only snapshots that pass schema.valid reach the worker. Advice is written only while its
snapshot and the chosen model are still current.
"""
import argparse
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))    # The bundled Python runs isolated.
import schema

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = dict(single="单权重", average="平均权重")
CHOICE = "road-model.txt"   # In the game's data folder. The mod and Switch-Model write it.
FRESH = 5       # Seconds until a snapshot counts as abandoned. The mod uses the same limit for advice.
BEAT = 1.5      # Advice is rewritten this often, so that its age shows that this process lives.
START_LIMIT, REPLY_LIMIT = 600, 20    # The first start can be slow: a virus scanner may read the whole runtime. A crash is noticed at once.
NAMES = dict(PlayHand="出牌", Discard="弃牌", BuyCard="买牌", BuyVoucher="买优惠券", OpenBooster="开补充包",
             RerollShop="刷新商店", NextRound="离开商店", SelectBlind="挑战盲注", SkipBlind="跳过盲注", CashOut="结算",
             UseConsumable="用消耗牌", SellJoker="卖小丑牌", SellConsumable="卖消耗牌", BuyAndUse="买来就用",
             PickPackCard="拿包里的牌", SkipPack="跳过补充包", RerollBoss="换 Boss", Skip="暂停建议")


def say(*text):
    print(time.strftime("%H:%M:%S"), *text, flush=True)


def command():
    return [sys.executable, "-u", str(HERE / "policy.py"), str(ROOT / "engine"), str(ROOT / "models")]


def environment():
    """The settings of the evaluation runs. Nothing of the user's own Python or of the game's loader gets in."""
    kept = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "DYLD_", "LD_", "KMP_", "TORCH", "BALATRO"))}
    threads = {f"{k}_NUM_THREADS": "1" for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "VECLIB_MAXIMUM")}
    if sys.platform == "win32":  # One thread needs no pinning, and the search for processor groups can fail.
        threads["KMP_AFFINITY"] = "disabled"
    return {**kept, **threads, "PYTHONHASHSEED": "17", "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "BALATRO_COMBAT": "native"}


def question(model, raw):
    """One line for the worker. The snapshot is already JSON."""
    return b'{"model":"' + model.encode() + b'","table":' + raw + b"}"


def chosen(folder, now="single"):
    """The model that the user picked. No file means the default. A file that is just being written changes nothing."""
    try:
        name = (folder / CHOICE).read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return "single"
    except (OSError, ValueError):
        return now
    return name if name in MODELS else now


def choose(folder, name):
    tmp = folder / (CHOICE + ".tmp")
    tmp.write_text(name + "\n", encoding="ascii")
    os.replace(tmp, folder / CHOICE)


def read(path):
    """The exact bytes of a fresh, complete and permitted snapshot, or None."""
    try:
        if time.time() - path.stat().st_mtime > FRESH:
            return None
        raw = path.read_bytes()
        if raw.endswith(b"\r\n"):
            raw = raw[:-2] + b"\n"
        if not raw.endswith(b"\n") or not 2 < len(raw) <= schema.MAX_BYTES or b"\n" in raw[:-1] or b"\r" in raw:
            return None
        return raw[:-1] if schema.valid(json.loads(raw)) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def chance(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1


def slots(x):
    return isinstance(x, list) and len(x) <= 60 and all(type(i) is int and i > 0 for i in x)


def advice(raw, reply, model):
    """The answer file for one snapshot. A reply that is not well formed becomes a request to stop."""
    good = (isinstance(reply, dict) and "error" not in reply and reply.get("action") in schema.ACTIONS
            and all(slots(reply.get(k)) for k in ("slots", "jokers", "hand")))
    if not good:
        return raw + b"\nSkip 0 \nNA\nbasis=none\nmodel=" + model.encode() + b"\n"
    joined = {k: ",".join(map(str, reply[k])) for k in ("slots", "jokers", "hand")}
    win, curve = reply.get("win"), reply.get("curve")
    lines = [f"{reply['action']} {joined['slots'] or 0} {joined['jokers']}", f"{win:.4f}" if chance(win) else "NA"]
    if isinstance(curve, list) and len(curve) == 8 and all(map(chance, curve)):
        lines.append("curve=" + ",".join(f"{x:.4f}" for x in curve))
    if joined["hand"]:
        lines.append("hand=" + joined["hand"])
    basis = reply.get("basis")
    lines.append("basis=" + (basis if chance(win) and basis in ("raw", "sim", "outside") else "none"))
    lines.append("model=" + model)
    return raw + b"\n" + "\n".join(lines).encode() + b"\n"


def summary(reply):
    if not isinstance(reply, dict) or "error" in reply:
        return "这个局面没有建议 · " + str(reply.get("error") if isinstance(reply, dict) else reply)[:200]
    win = reply.get("win")
    text = NAMES.get(reply.get("action"), "?") + (" " + ",".join(map(str, reply["slots"])) if reply.get("slots") else "")
    return f"{text} · 预估通关率 {f'{win:.0%}' if chance(win) else '--'} · {reply.get('ms', 0):.0f} ms"


class Worker:
    """One policy process. Its output is read in a thread, so that waiting never blocks the bridge."""
    def __init__(self, cmd, env=None):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.lines = queue.Queue()
        threading.Thread(target=self._listen, daemon=True).start()
        self.ready = False

    def _listen(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def send(self, line):
        try:
            self.proc.stdin.write(line + b"\n")
            self.proc.stdin.flush()
        except OSError:
            pass  # The listener reports the end of the process.

    def poll(self, wait=0.0):
        """A reply, or None while there is none. EOFError when the process is gone."""
        try:
            line = self.lines.get(timeout=wait) if wait else self.lines.get_nowait()
        except queue.Empty:
            return None
        if line is None:
            raise EOFError
        try:
            return json.loads(line)
        except ValueError:
            return {"error": "unreadable reply"}

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


class Bridge:
    def __init__(self, folder, start_worker, clock=time.monotonic):
        self.folder, self.inbox, self.outbox = folder, folder / "road-advisor.json", folder / "road-advice.txt"
        self.start_worker, self.clock = start_worker, clock
        self.worker = None
        self.retry_at, self.fails, self.sent_at = 0, 0, 0
        self.model = chosen(folder)
        self.asked = None        # The model and snapshot in the worker's hands, or () while it warms up
        self.answered = None     # The model and snapshot that self.text belongs to
        self.text, self.written_at = None, -math.inf
        self.boss = None         # The last look at a boss blind: a new worker needs it for its memory

    def drop(self, why):
        self.worker.close()
        self.worker = self.asked = None
        self.fails += 1
        pause = min(30, 2 ** self.fails)
        self.retry_at = self.clock() + pause
        say(f"{why}。{pause} 秒后重新启动推理。")

    def connect(self):
        if self.clock() < self.retry_at:
            return
        say("正在加载离线模型…")
        self.worker = self.start_worker()
        self.asked, self.sent_at = (), self.clock()

    def receive(self, wanted):
        reply = self.worker.poll()
        if reply is None:
            limit = REPLY_LIMIT if self.worker.ready else START_LIMIT
            if self.asked is not None and self.clock() - self.sent_at > limit:
                self.drop("推理超时")
            return
        if not self.worker.ready:
            if "ready" not in reply:
                self.drop("推理程序返回异常")
                return
            self.worker.ready, self.fails, self.asked = True, 0, None
            say(f"离线推理就绪 · 当前使用{MODELS[self.model]}")
            if self.boss and (self.model, self.boss) != wanted:
                self.ask((self.model, self.boss))
            return
        asked, self.asked = self.asked, None
        if asked and asked == wanted:
            model, raw = asked
            self.answered, self.text, self.written_at = asked, advice(raw, reply, model), -math.inf
            say(summary(reply))

    def ask(self, wanted):
        self.asked, self.sent_at = wanted, self.clock()
        self.worker.send(question(*wanted))

    def write(self):
        tmp = self.outbox.with_suffix(".tmp")
        try:
            tmp.write_bytes(self.text)
            os.replace(tmp, self.outbox)
            self.written_at = self.clock()
        except OSError:
            pass  # On Windows the game may be reading the file. The next round tries again.

    def step(self):
        raw = read(self.inbox)
        if raw:
            state = json.loads(raw)["state"]
            if state.get("phase") == "blind_select" and state["game"].get("blind_on_deck") == "Boss":
                self.boss = raw
        model = chosen(self.folder, self.model)
        if model != self.model:
            self.model = model
            say(f"已换成{MODELS[model]}")
        wanted = (model, raw) if raw else None
        if wanted != self.answered:
            self.answered = self.text = None
        if not self.worker:
            self.connect()
            return
        try:
            self.receive(wanted)
        except EOFError:
            self.drop("推理程序意外退出")
        if not self.worker or not self.worker.ready:
            return
        if wanted and self.asked is None and wanted != self.answered:
            self.ask(wanted)
        if self.text and self.clock() - self.written_at > BEAT:
            self.write()


def data_folder():
    if sys.platform == "win32":
        # Use the Windows Roaming AppData shell folder, including redirected profiles.
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x1a, None, 0, buf) == 0 and buf.value:
            return Path(buf.value) / "Balatro"
        return Path(os.environ["APPDATA"]) / "Balatro"
    return Path.home() / "Library/Application Support/Balatro"


def main():
    """Runs until the launcher ends: the launcher holds the other end of stdin."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    over = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.buffer.read(), over.set()), daemon=True).start()
    bridge = Bridge(args.folder or data_folder(), lambda: Worker(command(), environment()))
    try:
        while not over.wait(0.1):
            bridge.step()
    except KeyboardInterrupt:
        pass
    finally:
        if bridge.worker:
            bridge.worker.close()


if __name__ == "__main__":
    main()
