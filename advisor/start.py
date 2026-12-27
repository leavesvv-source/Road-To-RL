"""Installs the mod, starts the offline policy and the game. Run by the bundled Python, without any network.

    start.py                install or upgrade, then play
    start.py --check        look at everything, change nothing
    start.py --model NAME   single, average or toggle: which weights answer
    start.py --uninstall    remove exactly the files that this package installed
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))    # The bundled Python runs isolated.
import bridge
import parity

APP = Path(__file__).resolve().parent
ROOT = APP.parent
VERSION = "0.4.2"
MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"
LOVELY = {"liblovely.dylib": "fb1093d6232f93d2f9b0995c583dfc7a0ae6b13a6b34ec95ac9e85749ece9341",
          "winmm.dll": "6f707d32ff022f155584340bfb19cd93205cb47234e8bec80ccfc747222dfea2"}
MOD_FILES = ("lovely.toml", "public.lua", "main.lua")
# Files of the released 0.2 and 0.3. Only these exact files are replaced. Anything else belongs to the user.
OLD = {"lovely.toml": {"41ccbb6c364fb6e9f88c26a0d3b058d6322e8451e4db44098969a4c018bc0047"},
       "public.lua": {"565ce7feca317a4848109d34cd95943c8c66b53196a1ffa6e17fb5ab3f521828", "26f7c8c98e755c72b59bebc1df987fcd8325b32d4d6bb1dab5a08436c6ac61fd"},
       "main.lua": {"8023f5029b2bda31a2fdded4c0cbc89656cf07b77b72fdf5a93f83bd5f3b2630", "3abfc7440eece8efd27914c143cdb89325dc352418d89f2a2f6ed683bd5face0"}}


OLD["public.lua"].add("ee933762beb769942a8da2a1e803e6af33be8433a679ef3130d150ff67e99962")
OLD["main.lua"].add("8a8c1b50f26ea604db2f104d7501a4032cde4afc9a9c44c727b29e5cd518d1f6")


class Problem(Exception):
    """Something the user has to settle. The text says what."""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(src, dst, old=()):
    """new, same, old (one of our earlier files) or other (not ours)."""
    if not dst.exists():
        return "new"
    if not dst.is_file():
        return "other"
    found = digest(dst)
    return "same" if found == digest(src) else "old" if found in old else "other"


def plan(mods, game, loader, windows, keep_loader=False):
    """Every file to install as (source, target, state). Raises before anything is written."""
    if digest(loader) != LOVELY[loader.name]:
        raise Problem("Lovely 加载器校验失败，请重新解压整个压缩包。")
    items = [(APP / "RoadAdvisor" / n, mods / "RoadAdvisor" / n, OLD[n]) for n in MOD_FILES]
    if windows:
        items.append((loader, game / loader.name, ()))
    out = []
    for src, dst, old in items:
        if not src.is_file():
            raise Problem(f"安装包缺少 {src.name}，请重新解压整个压缩包。")
        state = compare(src, dst, old)
        if state == "other" and dst.name == "winmm.dll":
            if keep_loader:
                continue
            raise Problem(f"游戏目录已有另一个 winmm.dll：{dst}\n"
                          "它可能是你已安装的其他版本 Lovely。确认是 Lovely 后，运行 Start-Windows.cmd --keep-loader 可保留并使用它。")
        if state == "other":
            raise Problem(f"发现改动过的文件，没有覆盖：{dst}\n请先把它备份到 Mods 以外的位置再移走，然后重新启动。")
        out.append((src, dst, state))
    return out


def install(items):
    for src, dst, state in items:
        if state == "same":
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".road-new")
        try:
            tmp.write_bytes(src.read_bytes())
            os.replace(tmp, dst)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            raise Problem(f"无法写入 {dst}\n请先退出游戏，并确认当前用户对这个目录有写权限。")


def uninstall(mods, game, windows):
    """Our own unchanged files only. The loader stays when other mods may need it."""
    removed, kept = [], []
    folder = mods / "RoadAdvisor"
    for name in MOD_FILES:
        path = folder / name
        if path.is_file():
            ours = digest(path) in OLD[name] | {digest(APP / "RoadAdvisor" / name)}
            (removed if ours else kept).append(path)
    others = [p for p in mods.iterdir() if p.is_dir() and p != folder and p.name.lower() != "lovely"] if mods.is_dir() else []
    dll = game / "winmm.dll"
    if windows and dll.is_file():
        ours = digest(dll) == LOVELY["winmm.dll"] and not others and not kept
        (removed if ours else kept).append(dll)
    for path in removed:
        path.unlink()
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    return removed, kept


def steam_roots():
    if MAC:
        return [Path.home() / "Library/Application Support/Steam"]
    roots = []
    if WINDOWS:
        import winreg
        for hive, key, name in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    roots.append(Path(winreg.QueryValueEx(k, name)[0]))
            except OSError:
                pass
        roots.append(Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam")
    return roots


def libraries(root):
    """The Steam folder itself and every further library that Steam lists."""
    found = [root]
    try:
        for line in (root / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split('"')
            if len(parts) >= 5 and parts[1] == "path":
                found.append(Path(parts[3].replace("\\\\", "\\")))
    except OSError:
        pass
    return found


def executable(game):
    return game / ("Balatro.app/Contents/MacOS/love" if MAC else "Balatro.exe")


def game_dir(ask=True):
    given = os.environ.get("BALATRO_DIR")
    places = [Path(given)] if given else [lib / "steamapps/common/Balatro" for r in steam_roots() for lib in libraries(r)]
    for place in places:
        if executable(place).is_file():
            return place
    if ask and not given and sys.stdin.isatty():
        place = Path(input("没有找到游戏。请粘贴 Balatro 的安装目录后回车 > ").strip().strip('"'))
        if executable(place).is_file():
            return place
    raise Problem("找不到《小丑牌》。请用环境变量 BALATRO_DIR 指向" + ("含 Balatro.app" if MAC else "含 Balatro.exe") + " 的目录。")


def damaged():
    """Files of this package that are missing or changed, by the list that was made with it."""
    listing = ROOT / "files.sha256"
    if not listing.is_file():
        return ["files.sha256"]
    bad = []
    for line in listing.read_text(encoding="utf-8").splitlines():
        want, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or digest(path) != want:
            bad.append(name)
    return bad


def try_models(rows):
    """Real questions to both models, compared with the recorded answers of the original program."""
    worker = bridge.Worker(bridge.command(), bridge.environment())
    try:
        hello = worker.poll(bridge.START_LIMIT)
        if not hello or "ready" not in hello:
            return False, "离线推理没有就绪"
        different, widest, spent = parity.run(worker, rows)
    except EOFError:
        return False, "离线推理启动后退出，请看上方的错误"
    finally:
        worker.close()
    total, middle = 2 * len(rows), sorted(spent)[len(spent) // 2]
    text = f"两套权重共 {total} 个局面，{total - len(different)} 个与原始程序一致，每步约 {middle:.0f} 毫秒"
    if widest > parity.TOLERANCE:
        text += f"，通关率最多相差 {widest:.1%}"
    return not different and widest <= parity.TOLERANCE, text


def folders():
    data = bridge.data_folder()
    return data, data / "Mods"


def supported():
    machine = platform.machine().lower()
    if MAC:
        return machine == "arm64" and int((platform.mac_ver()[0] or "0").split(".")[0]) >= 14
    return WINDOWS and machine in ("amd64", "x86_64") and sys.getwindowsversion().major >= 10


def self_check():
    """Prints one line per item. Changes nothing. Returns the number of problems."""
    bad = 0

    def report(ok, name, text):
        nonlocal bad
        bad += ok is False
        print(f"[{ {True: '通过', False: '问题', None: '提示'}[ok] }] {name} · {text}", flush=True)

    print(f"Road to RL Advisor {VERSION} 自检。全程离线，不改动任何文件。", flush=True)
    report(supported(), "系统", f"{platform.system()} {platform.mac_ver()[0] if MAC else platform.release()} {platform.machine()}"
           + ("" if supported() else "，本包只支持 Windows 10 以上 x64，或 macOS 14 以上 Apple Silicon"))
    lost = damaged()
    report(not lost, "包内文件", f"{len(lost)} 个缺失或改动，例如 {lost[0]}，请重新解压整个压缩包" if lost else "完整")
    loader = ROOT / "loader" / ("winmm.dll" if WINDOWS else "liblovely.dylib")
    good = loader.is_file() and digest(loader) == LOVELY[loader.name]
    report(good, "Lovely 加载器", "校验一致" if good else "缺失或损坏，请重新解压")
    try:
        game = game_dir(ask=False)
        report(True, "游戏", str(game))
        words = dict(new="待安装", same=f"已是 {VERSION}", old="旧版，启动时升级")
        for _, dst, state in plan(folders()[1], game, loader, WINDOWS) if good else ():
            report(True, dst.name, words[state])
    except Problem as e:
        report(False, "安装位置", str(e))
    report(None, "权重", f"当前使用{bridge.MODELS[bridge.chosen(folders()[0])]}")
    print("       正在离线回答示例局面。第一次运行可能要等一两分钟…", flush=True)
    try:
        report(*(lambda ok, text: (ok, "离线推理", text))(*try_models(parity.cases(APP / "cases.jsonl.gz"))))
    except (OSError, ValueError) as e:
        report(False, "离线推理", f"{type(e).__name__}: {e}")
    print("自检完成，没有发现问题。" if not bad else f"自检完成，有 {bad} 项需要处理。")
    return bad


def switch(name):
    data = folders()[0]
    if name == "toggle":
        name = "average" if bridge.chosen(data) == "single" else "single"
    data.mkdir(parents=True, exist_ok=True)
    bridge.choose(data, name)
    print(f"现在使用{bridge.MODELS[name]}。" + "正在运行的游戏会立刻换用，并停止托管。")


def windows_games():
    """Snapshot all Balatro processes, including replacement processes launched by Steam."""
    import ctypes as ct
    from ctypes import wintypes as w

    class Entry(ct.Structure):
        _fields_ = [("size",w.DWORD), ("usage",w.DWORD), ("pid",w.DWORD),
                    ("heap",ct.c_size_t), ("module",w.DWORD), ("threads",w.DWORD),
                    ("parent",w.DWORD), ("priority",w.LONG), ("flags",w.DWORD),
                    ("exe",w.WCHAR*260)]

    dll = ct.WinDLL("kernel32", use_last_error=True)
    create = dll.CreateToolhelp32Snapshot
    create.argtypes, create.restype = (w.DWORD,w.DWORD), w.HANDLE
    first, more = dll.Process32FirstW, dll.Process32NextW
    for fn in (first,more):
        fn.argtypes, fn.restype = (w.HANDLE,ct.POINTER(Entry)), w.BOOL
    dll.CloseHandle.argtypes = (w.HANDLE,)
    handle = create(2,0)
    if handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        row = Entry()
        row.size = ct.sizeof(row)
        ok = first(handle,ct.byref(row))
        found = set()
        while ok:
            if row.exe.casefold() == "balatro.exe":
                found.add(row.pid)
            ok = more(handle,ct.byref(row))
        if ct.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ct.WinError(ct.get_last_error())
        return found
    finally:
        dll.CloseHandle(handle)


def watch(game, helper, scan, clock=time.monotonic, sleep=time.sleep):
    """A short-lived launcher can exit before Steam starts the actual game."""
    started = clock()
    missing = previous = None
    replaced = False
    while True:
        if helper.poll() is not None:
            raise Problem(f"助手进程异常退出（{helper.returncode}），请查看上方报错并重新运行自检。")
        code = game.poll()
        if scan is None and code is not None:
            return code
        now = clock()
        if scan is not None:
            pids = scan()
            if code is None:
                pids.add(game.pid)
            if pids:
                replaced |= bool(pids - {game.pid})
                missing = None
            elif missing is None:
                missing = now
            if previous != pids:
                print("游戏进程", sorted(pids) if pids else "已退出，等待 Steam 接续…", flush=True)
                previous = pids
            if missing is not None:
                if replaced or missing - started >= 15:
                    if now - missing >= 4:
                        return 0 if replaced else code
                elif now - missing >= 120:
                    raise Problem("未检测到 Steam 重新启动 Balatro.exe。请先登录 Steam，检查游戏目录后重试。")
        sleep(0.6)


def play(keep_loader):
    if not supported():
        raise Problem("本包只支持 Windows 10 以上 x64，或 macOS 14 以上 Apple Silicon。")
    if not all((ROOT / p).exists() for p in ("engine/stage8_v231/libfast_combat.so", "engine/stage8_v24/libscore_lift.so",
                                             "models/manifest.json")):
        raise Problem("安装包不完整，请重新解压整个压缩包。")
    game = game_dir()
    if WINDOWS and windows_games():
        raise Problem("请先退出已运行的 Balatro.exe，再从本启动器进入游戏。")
    print("游戏目录", game, "· 读写目录", bridge.data_folder(), flush=True)
    loader = ROOT / "loader" / ("liblovely.dylib" if MAC else "winmm.dll")
    items = plan(folders()[1], game, loader, WINDOWS, keep_loader)
    install(items)
    if any(state != "same" for _, _, state in items):
        print(f"已从旧版升级到 {VERSION}。" if any(state == "old" for _, _, state in items) else f"模组 {VERSION} 已安装。")
    env = dict(os.environ)
    if MAC:
        env["DYLD_INSERT_LIBRARIES"] = str(loader)
    print("请保持这个窗口打开，退出游戏后推理随即结束。全程离线。\n"
          "游戏内 F7 换权重，F8 显隐，F9 单步，F10 托管，Esc 停止。", flush=True)
    helper = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", str(APP / "bridge.py")], stdin=subprocess.PIPE)
    try:
        child = subprocess.Popen([str(executable(game))], cwd=game, env=env)
        return watch(child, helper, windows_games if WINDOWS else None)
    except KeyboardInterrupt:
        return 0
    finally:
        helper.stdin.close()  # The bridge ends the policy and then itself.
        try:
            helper.wait(timeout=8)
        except subprocess.TimeoutExpired:
            helper.kill()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", choices=("single", "average", "toggle"))
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--keep-loader", action="store_true", help="use the winmm.dll that is already in the game folder")
    args = ap.parse_args()
    if args.check:
        return min(1, self_check())
    if args.model:
        return switch(args.model)
    if args.uninstall:
        removed, kept = uninstall(folders()[1], game_dir(), WINDOWS)
        print("已移除：", *(removed or ["无"]), sep="\n  ")
        if kept:
            print("保留（改动过，或其他模组可能需要）：", *kept, sep="\n  ")
        return 0
    return play(args.keep_loader)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Problem, OSError) as e:
        sys.exit("\n" + str(e))
    except KeyboardInterrupt:
        sys.exit(1)
