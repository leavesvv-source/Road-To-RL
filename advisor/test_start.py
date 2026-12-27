"""Install, upgrade, refusal and removal in temporary folders."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import start

LOADERS = HERE / "loader" if (HERE / "loader").is_dir() else HERE.parent / "loader"
DLL = LOADERS / "winmm.dll"
OLD = HERE.parent / "baseline-0.2/RoadAdvisor"
OLD_ZIP = HERE.parent / "dist/RoadAdvisor-Windows-x64-0.3.zip"


class Install(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.game, self.mods = Path(tmp.name) / "game", Path(tmp.name) / "data/Mods"
        self.game.mkdir()
        self.mod = self.mods / "RoadAdvisor"

    def files(self):
        return {p.name: p.read_bytes() for p in [*self.mods.rglob("*"), *self.game.rglob("*")] if p.is_file()}

    def run_install(self, **kw):
        items = start.plan(self.mods, self.game, DLL, True, **kw)
        start.install(items)
        return [state for _, _, state in items]

    def assertInstalled(self):
        for name in start.MOD_FILES:
            self.assertEqual((self.mod / name).read_bytes(), (HERE / "RoadAdvisor" / name).read_bytes())

    @unittest.skipUnless(DLL.is_file(), "Windows loader not in this package")
    def test_fresh_and_repeated(self):
        self.assertEqual(self.run_install(), ["new"] * 4)
        self.assertInstalled()
        self.assertEqual(start.digest(self.game / "winmm.dll"), start.LOVELY["winmm.dll"])
        self.assertEqual(self.run_install(), ["same"] * 4)
        self.assertEqual(len(self.files()), 4, "no temporary files stay")

    def upgrade(self, old):
        self.mod.mkdir(parents=True, exist_ok=True)
        for name in start.MOD_FILES:
            (self.mod / name).write_bytes(old(name))
        self.assertIn("old", self.run_install())
        self.assertInstalled()

    @unittest.skipUnless(DLL.is_file() and OLD.is_dir(), "needs the 0.2 files")
    def test_upgrade_from_0_2(self):
        self.upgrade(lambda name: (OLD / name).read_bytes())

    @unittest.skipUnless(DLL.is_file() and OLD_ZIP.is_file(), "needs the 0.3 package")
    def test_upgrade_from_0_3(self):
        with zipfile.ZipFile(OLD_ZIP) as z:
            self.upgrade(lambda name: z.read(f"RoadAdvisor-Windows-x64-0.3/RoadAdvisor/{name}"))

    @unittest.skipUnless(DLL.is_file(), "Windows loader not in this package")
    def test_customised_file_stops_everything(self):
        self.mod.mkdir(parents=True)
        (self.mod / "main.lua").write_text("-- my own version")
        before = self.files()
        with self.assertRaises(start.Problem):
            self.run_install()
        self.assertEqual(self.files(), before, "nothing was written")

    @unittest.skipUnless(DLL.is_file(), "Windows loader not in this package")
    def test_other_loader(self):
        (self.game / "winmm.dll").write_bytes(b"another version")
        with self.assertRaises(start.Problem):
            self.run_install()
        self.assertFalse(self.mods.exists())
        self.run_install(keep_loader=True)
        self.assertInstalled()
        self.assertEqual((self.game / "winmm.dll").read_bytes(), b"another version")

    def test_damaged_loader(self):
        for name in start.LOVELY:
            bad = self.game / name
            bad.write_bytes(b"x")
            with self.assertRaises(start.Problem):
                start.plan(self.mods, self.game, bad, name == "winmm.dll")

    @unittest.skipUnless(DLL.is_file(), "Windows loader not in this package")
    def test_uninstall(self):
        self.run_install()
        (self.mod / "main.lua").write_text("-- changed later")
        (self.mods / "OtherMod").mkdir()
        removed, kept = start.uninstall(self.mods, self.game, True)
        self.assertEqual({p.name for p in removed}, {"lovely.toml", "public.lua"})
        self.assertEqual({p.name for p in kept}, {"main.lua", "winmm.dll"})
        (self.mod / "main.lua").write_bytes((HERE / "RoadAdvisor/main.lua").read_bytes())
        (self.mods / "OtherMod").rmdir()
        start.uninstall(self.mods, self.game, True)
        self.assertEqual(self.files(), {})
        self.assertFalse(self.mod.exists())

    def test_steam_libraries(self):
        root = self.game / "Steam"
        (root / "steamapps").mkdir(parents=True)
        (root / "steamapps/libraryfolders.vdf").write_text(
            '"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"C:\\\\Steam"\n\t}\n\t"1"\n\t{\n\t\t"path"\t\t"D:\\\\Games 2"\n\t}\n}\n')
        self.assertEqual([str(p) for p in start.libraries(root)][1:], ["C:\\Steam", "D:\\Games 2"])
        self.assertEqual(start.libraries(self.game / "none"), [self.game / "none"])

    def test_switching_the_model(self):
        data = self.mods.parent
        with mock.patch.object(start, "folders", return_value=(data, self.mods)), redirect_stdout(io.StringIO()) as out:
            for name, want in (("toggle", "average"), ("toggle", "single"), ("average", "average"), ("average", "average")):
                start.switch(name)
                self.assertEqual(start.bridge.chosen(data), want)
        self.assertIn("平均权重", out.getvalue())
        self.assertEqual([p.name for p in data.iterdir()], ["road-model.txt"], "no temporary files stay")

    def test_damaged_package_is_noticed(self):
        with mock.patch.object(start, "ROOT", self.game):
            self.assertEqual(start.damaged(), ["files.sha256"])
            (self.game / "a b.txt").write_bytes(b"x")
            (self.game / "files.sha256").write_text(f"{start.digest(self.game / 'a b.txt')}  a b.txt\n{'0' * 64}  gone.txt\n")
            self.assertEqual(start.damaged(), ["gone.txt"])
            (self.game / "a b.txt").write_bytes(b"y")
            self.assertEqual(start.damaged(), ["a b.txt", "gone.txt"])


class SteamTest(unittest.TestCase):
    def monitor(self, spans, crash=False):
        from unittest.mock import Mock
        game = Mock(pid=1)
        helper = Mock(returncode=9)
        t = [0]
        def scan():
            return {i+1 for i,(a,b) in enumerate(spans) if a<=t[0]<b}
        game.poll.side_effect = lambda: None if 1 in scan() else 1
        helper.poll.side_effect = lambda: 9 if crash and t[0]>=5 else None
        def sleep(dt):
            t[0]+=dt
            assert t[0]<150
        result = start.watch(game, helper, scan, lambda:t[0], sleep)
        return t[0],result

    def test_steam_restart(self):
        elapsed,status = self.monitor([(0,1),(64,84),(80,100)])
        self.assertEqual(status,0)
        self.assertGreaterEqual(elapsed,104)

    def test_direct_exit(self):
        elapsed,status = self.monitor([(0,36)])
        self.assertTrue(40<=elapsed<42)
        self.assertEqual(status,1)

    def test_missing_relaunch(self):
        with self.assertRaises(start.Problem):
            self.monitor([(0,1)])

    def test_helper_exit(self):
        with self.assertRaises(start.Problem):
            self.monitor([(0,1),(9,66)],True)


if __name__ == "__main__":
    unittest.main()
