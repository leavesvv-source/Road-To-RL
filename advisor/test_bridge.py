"""The bridge without a model or a game: a scripted worker, a temporary folder and a clock that the test turns."""
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bridge
import schema


def snapshot(phase="selecting_hand", **state):
    card = dict(key="c_base", front="S_A", perma_bonus=0)
    s = dict(version=2, phase=phase, back="b_blue", stake=8, hand=[card] if phase == "selecting_hand" else [], jokers=[],
             consumables=[], hands={}, blinds={}, vouchers=[], discard_size=0, game=dict(ante=1, blind_on_deck="Small"),
             current_round={}, blind=None)
    if phase == "shop":
        s["shop"] = dict(cards=[], boosters=[], vouchers=[], reroll_cost=5)
    s.update(state)
    return dict(deck=[dict(card, remaining=False)], state=s)


def raw(**kw):
    return json.dumps(snapshot(**kw)).encode()


def ask(data, model="single"):
    return bridge.question(model, data)


REPLY = dict(action="PlayHand", slots=[1], jokers=[], hand=[], win=0.7421, curve=[1, 1, .97, .93, .9, .86, .8, .7421],
             basis="sim", ms=210.0)


class FakeWorker:
    def __init__(self):
        self.ready, self.sent, self.out, self.dead, self.closed = False, [], [], False, False

    def send(self, line):
        self.sent.append(line)

    def poll(self, wait=0):
        if self.out:
            return self.out.pop(0)
        if self.dead:
            raise EOFError

    def close(self):
        self.closed = True


class Rules(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        quiet = mock.patch.object(bridge, "say")
        self.said = quiet.start()
        self.addCleanup(quiet.stop)
        self.folder, self.now, self.workers = Path(tmp.name), 100.0, []
        self.inbox, self.outbox = self.folder / "road-advisor.json", self.folder / "road-advice.txt"
        self.bridge = bridge.Bridge(self.folder, self.start, lambda: self.now)

    def start(self):
        self.workers.append(FakeWorker())
        return self.workers[-1]

    def game(self, data):
        self.inbox.write_bytes(data + b"\n")

    def step(self, seconds=0.1):
        self.now += seconds
        self.bridge.step()

    def ready(self):
        self.step()
        self.workers[-1].out.append(dict(ready="road-advisor/0.4", models=["average", "single"]))
        self.step()
        return self.workers[-1]

    def test_answer_belongs_to_the_snapshot(self):
        w, a = self.ready(), raw()
        self.game(a)
        self.step()
        self.assertEqual(w.sent, [ask(a)])
        self.assertEqual(json.loads(w.sent[0]), dict(model="single", table=json.loads(a)))
        self.assertFalse(self.outbox.exists())
        w.out.append(REPLY)
        self.step()
        lines = self.outbox.read_bytes().split(b"\n")
        self.assertEqual(lines[0], a)
        self.assertEqual(lines[1:4], [b"PlayHand 1 ", b"0.7421", b"curve=1.0000,1.0000,0.9700,0.9300,0.9000,0.8600,0.8000,0.7421"])
        self.assertEqual(lines[4:], [b"basis=sim", b"model=single", b""])
        self.assertNotIn(b"\r", self.outbox.read_bytes())

    def test_late_answer_is_thrown_away(self):
        w, a, b = self.ready(), raw(), raw(discard_size=3)
        self.game(a)
        self.step()
        self.game(b)
        self.step()
        self.assertEqual(w.sent, [ask(a)], "one question at a time")
        w.out.append(REPLY)
        self.step()
        self.assertFalse(self.outbox.exists(), "the table has changed since the question")
        self.assertEqual(w.sent, [ask(a), ask(b)])
        w.out.append(REPLY)
        self.step()
        self.assertTrue(self.outbox.read_bytes().startswith(b + b"\n"))

    def test_heartbeat_ends_with_the_worker(self):
        w = self.ready()
        self.game(raw())
        self.step()
        w.out.append(REPLY)
        self.step()
        self.outbox.unlink()
        self.step(1.0)
        self.assertFalse(self.outbox.exists())
        self.step(1.0)
        self.assertTrue(self.outbox.exists(), "rewritten while the table stands still")
        self.outbox.unlink()
        w.dead = True
        self.step(2.0)
        self.step(1.0)
        self.assertFalse(self.outbox.exists(), "no sign of life after the worker is gone")
        self.assertTrue(w.closed)
        self.assertEqual(len(self.workers), 1, "waits before it starts again")
        self.step(3.0)
        self.assertEqual(len(self.workers), 2)
        w = self.ready()
        self.assertEqual(w.sent, [], "the answer still fits the table")
        self.assertTrue(self.outbox.exists(), "and shows up again with the new worker")

    def test_switching_the_model(self):
        w, a = self.ready(), raw()
        self.game(a)
        self.step()
        w.out.append(REPLY)
        self.step()
        bridge.choose(self.folder, "average")
        self.outbox.unlink()
        self.step(2)
        self.assertFalse(self.outbox.exists(), "the old answer is not repeated")
        self.assertEqual(w.sent, [ask(a), ask(a, "average")])
        bridge.choose(self.folder, "single")
        w.out.append(REPLY)
        self.step()
        self.assertFalse(self.outbox.exists(), "an answer of the model that was just left is thrown away")
        self.assertEqual(w.sent[2:], [ask(a)])
        w.out.append(REPLY)
        self.step()
        self.assertTrue(self.outbox.read_bytes().endswith(b"model=single\n"))
        self.assertEqual(len(self.workers), 1, "both models live in one worker")

    def test_model_choice_file(self):
        self.assertEqual(bridge.chosen(self.folder, "average"), "single", "no file means the default")
        for text, name in (("average\n", "average"), ("average\r\n", "average"), ("single", "single"), ("", "average"), ("best", "average")):
            (self.folder / bridge.CHOICE).write_bytes(text.encode())
            self.assertEqual(bridge.chosen(self.folder, "average"), name, repr(text))

    def test_blank_line_withdraws_the_question(self):
        w = self.ready()
        self.game(raw())
        self.step()
        self.inbox.write_bytes(b"\n")
        w.out.append(REPLY)
        self.step()
        self.assertFalse(self.outbox.exists())

    def test_timeout_starts_a_new_worker(self):
        w = self.ready()
        self.game(raw())
        self.step()
        self.step(bridge.REPLY_LIMIT + 1)
        self.assertTrue(w.closed)
        self.assertIsNone(self.bridge.worker)

    def test_new_worker_learns_the_boss_view_first(self):
        w, boss, now = self.ready(), raw(phase="blind_select", game=dict(ante=2, blind_on_deck="Boss")), raw()
        self.game(boss)
        self.step()
        w.out.append(dict(REPLY, action="SelectBlind", slots=[]))
        self.step()
        self.game(now)
        self.step()
        w.dead = True
        self.step()
        self.step(3)
        w = self.ready()
        self.assertEqual(w.sent, [ask(boss)])
        w.out.append(REPLY)
        self.step()
        self.assertEqual(w.sent, [ask(boss), ask(now)])
        self.assertTrue(self.outbox.read_bytes().startswith(boss), "the reply to the old view is not published")

    def test_bad_replies_ask_to_stop(self):
        a = raw()
        for bad in ({"error": "x"}, None, [], dict(REPLY, action="DeleteSave"), dict(REPLY, slots=["1"]),
                    dict(REPLY, slots=[0]), dict(REPLY, hand=None)):
            self.assertEqual(bridge.advice(a, bad, "average"), a + b"\nSkip 0 \nNA\nbasis=none\nmodel=average\n")
        for bad in (None, float("nan"), 1.2, True, "0.5"):
            text = bridge.advice(a, dict(REPLY, win=bad), "single").split(b"\n")
            self.assertEqual((text[2], text[-3]), (b"NA", b"basis=none"))

    def test_unreadable_files(self):
        self.assertIsNone(bridge.read(self.inbox))
        self.game(raw())
        self.assertIsNotNone(bridge.read(self.inbox))
        os.utime(self.inbox, (1, 1))
        self.assertIsNone(bridge.read(self.inbox), "old file")
        self.inbox.write_bytes(raw() + b"\r\n")
        self.assertEqual(bridge.read(self.inbox), raw())
        for data in (raw(), raw()[:40] + b"\n", b"\n", raw() + b"\n" + raw() + b"\n", raw() + b"\r\r\n"):
            self.inbox.write_bytes(data)
            self.assertIsNone(bridge.read(self.inbox))

    def test_nothing_hidden_leaves_the_computer(self):
        self.assertTrue(schema.valid(snapshot()))
        for phase in ("shop", "blind_select", "round_eval"):
            self.assertTrue(schema.valid(snapshot(phase=phase)), phase)
        for key in ("seed", "rng", "face_down", "order", "sort_id", "email"):
            for place in (lambda s: s, lambda s: s["state"], lambda s: s["state"]["game"], lambda s: s["state"]["hand"][0],
                          lambda s: s["deck"][0], lambda s: s["state"]["current_round"]):
                s = snapshot()
                place(s)[key] = 1
                self.assertFalse(schema.valid(s), key)


class Contract(unittest.TestCase):
    def test_lua_and_python_know_the_same_fields(self):
        lua = (HERE / "RoadAdvisor/public.lua").read_text(encoding="utf-8")
        def names(name):
            return set(re.search(rf"local {name} = '([^']+)'", lua)[1].split())
        self.assertEqual(names("ABILITY_FIELDS"), set(schema.ABILITY))
        self.assertEqual(names("EXTRA_FIELDS"), set(schema.EXTRA))
        self.assertLessEqual(names("GAME_FIELDS"), set(schema.GAME))
        self.assertLessEqual(names("ROUND_FIELDS"), set(schema.ROUND))
        block = re.search(r"ALLOWED_ACTIONS = \{(.*?)\n    \}", lua, re.S)[1]
        self.assertEqual(set(re.findall(r"(\w+) = true", block)), set(schema.ACTIONS))
        self.assertEqual(set(bridge.NAMES), set(schema.ACTIONS))

    def test_worker_command_and_environment(self):
        cmd = bridge.command()
        self.assertEqual(cmd[0], sys.executable, "the Python that runs the bridge, never another one")
        self.assertEqual([Path(x).name for x in cmd[2:]], ["policy.py", "engine", "models"])
        with mock.patch.dict(os.environ, dict(PYTHONPATH="x", PYTHONHOME="x", DYLD_INSERT_LIBRARIES="x", OMP_NUM_THREADS="8", KEEP="1")):
            env = bridge.environment()
        self.assertFalse({"PYTHONPATH", "PYTHONHOME", "DYLD_INSERT_LIBRARIES"} & env.keys())
        self.assertEqual((env["OMP_NUM_THREADS"], env["PYTHONHASHSEED"], env["KEEP"]), ("1", "17", "1"))

    def test_real_process(self):
        source = "import sys\nprint('{\"ready\": 1}', flush=True)\nfor l in sys.stdin: print(l.strip(), flush=True)"
        w = bridge.Worker([sys.executable, "-u", "-c", source])
        self.assertEqual(w.poll(10), {"ready": 1})
        w.send(b'{"a": "x"}')
        self.assertEqual(w.poll(10), {"a": "x"})
        w.close()
        with self.assertRaises(EOFError):
            w.poll(5)
        w.proc.stdout.close()

    def test_no_network_code(self):
        for name in ("bridge.py", "start.py", "policy.py", "schema.py", "parity.py"):
            text = (HERE / name).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\bssh\b|https?://|import (socket|urllib|http|requests)", text), name)


if __name__ == "__main__":
    unittest.main()
