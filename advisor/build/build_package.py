"""Assembles, checks and zips one platform's package.

    python build_package.py mac|win RUNTIME_DIR NATIVE_ENGINE_DIR [--out dist] [--compiler PYTHON3.14]

RUNTIME_DIR comes from build_runtime.py. NATIVE_ENGINE_DIR is an engine folder in which build_native.py has built both
libraries for this platform. --compiler is a CPython 3.14 that runs here and writes the .pyc files (default: the runtime's own).
The .pyc files do not depend on the platform, only on the Python version.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ADVISOR = HERE.parent
ROOT = ADVISOR.parent
VERSION = "0.4.2"
APP = ["start.py", "bridge.py", "schema.py", "policy.py", "parity.py", "RoadAdvisor/lovely.toml", "RoadAdvisor/public.lua",
       "RoadAdvisor/main.lua"]
CALIBRATION = json.loads((ADVISOR / "calibration.json").read_text(encoding="utf-8"))["text"]
PLATFORMS = {
    "win": dict(
        name="Windows-x64", loader="winmm.dll", python="python.exe", site="Lib/site-packages", library=b"MZ",
        scripts=["Start-Windows.cmd", "Check-Windows.cmd", "Switch-Model-Windows.cmd"],
        SYSTEM="Windows 10 或 11，x64", DISK="600 MB", SWITCH="Switch-Model-Windows.cmd",
        START="""1. 把整个压缩包解压到自己的文件夹，路径尽量短，例如 `D:\\RoadAdvisor`。不要在压缩包里直接运行。文件较多，解压要等一会儿。
2. 双击 `Check-Windows.cmd` 自检。它不改动文件，会核对包内文件、找游戏，并离线回答一组示例局面。
3. 关闭正在运行的《小丑牌》，双击 `Start-Windows.cmd`。首次启动会把 Lovely 加载器 `winmm.dll` 放进游戏目录，把插件放进 `%APPDATA%\\Balatro\\Mods\\RoadAdvisor`。

Windows 提示来源未知时，请先核对压缩包来自可信的人，再选“更多信息”和“仍要运行”。""",
        TROUBLE="""- 找不到游戏：设置环境变量 `BALATRO_DIR` 指向含 Balatro.exe 的目录。
- 游戏目录已有别的 `winmm.dll`：启动器会停下。如果那是你自己装的 Lovely，在命令行运行 `Start-Windows.cmd --keep-loader`。
- 自检说文件缺失：解压路径太长或杀毒软件隔离了文件。换一个短路径重新解压。""",
        REMOVE="退出游戏，在解压目录打开命令行，运行 `Start-Windows.cmd --uninstall`，再删除解压目录。装有其他模组时会保留 `winmm.dll`。"),
    "mac": dict(
        name="Mac-arm64", loader="liblovely.dylib", python="bin/python3.14", site="lib/python3.14/site-packages", library=b"\xcf\xfa\xed\xfe",
        scripts=["Start-Mac.command", "Check-Mac.command", "Switch-Model-Mac.command"],
        SYSTEM="Apple Silicon Mac，macOS 14 或更新", DISK="500 MB", SWITCH="Switch-Model-Mac.command",
        START="""1. 双击压缩包，解压到自己的文件夹。
2. 双击 `Check-Mac.command` 自检。它不改动文件，会核对包内文件、找游戏，并离线回答一组示例局面。
3. 关闭正在运行的《小丑牌》，双击 `Start-Mac.command`。插件会放进 `~/Library/Application Support/Balatro/Mods/RoadAdvisor`。

本包没有苹果开发者签名，macOS 第一次会拦截。请先核对发布页的 SHA256 校验值，确认来源可信后在「系统设置 → 隐私与安全性」里点「仍要打开」。

从 Steam 正常启动游戏时不会加载本插件，必须用 `Start-Mac.command`。""",
        TROUBLE="""- 找不到游戏：设置环境变量 `BALATRO_DIR` 指向含 Balatro.app 的目录。""",
        REMOVE="退出游戏，在解压目录打开终端，运行 `./Start-Mac.command --uninstall`，再删除解压目录。"),
}
# Our own text files may hold nothing personal and nothing secret. "Private" strings may not occur in any file at all.
SUSPECT = re.compile(rb"PRIVATE KEY|/home/[a-z]|/Users/[A-Za-z]|/root/|[\w.]+@[\w-]+\.(?:com|edu|cn)|api[_-]?key|password\s*=|\bssh\b.{0,20}\b\w+-lab", re.I)
PRIVATE = [x.encode() for x in ("BEGIN OPENSSH PRIVATE", "BEGIN RSA PRIVATE KEY-----\nMII", "test_seeds",
                                *filter(None, os.environ.get("ROAD_PRIVATE", "").split(",")))]
HOME = str(Path.home()).encode()
FORBIDDEN = re.compile(r"(^|/)(\.env|id_rsa|id_ed25519|known_hosts|.*\.(pem|key|log|love|jkr)|resume_\d.*|.*seeds?\.(json|txt)|\.DS_Store)$", re.I)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def licences(stage, spec, key):
    """One folder per component with the licence files that its own package carries, and a table of sources."""
    out, site = stage / "licenses", stage / "runtime" / spec["site"]
    parts = json.loads((HERE / "runtime.lock.json").read_text(encoding="utf-8"))[key]
    kinds = {"python": "PSF-2.0", "numpy": "BSD-3-Clause", "torch": "BSD-3-Clause", "sympy": "BSD-3-Clause", "mpmath": "BSD-3-Clause",
             "typing-extensions": "PSF-2.0", "jackdaw": "MIT", "msvc-runtime": "Microsoft Visual C++ Redistributable"}
    lines = ["# 第三方组件", "", "| 组件 | 版本 | 许可 | 来源 | SHA-256 |", "| --- | --- | --- | --- | --- |"]
    for p in parts:
        lines.append(f"| {p['name']} | {p['version']} | {kinds[p['name']]} | <{p['url']}> | `{p['sha256']}` |")
        info = next(iter(site.glob(p["name"].replace("-", "_") + "-*.dist-info")), None)
        found = [f for f in info.rglob("*") if f.is_file() and re.search(r"licen[cs]e|notice|copying|authors", f.name, re.I)] if info else []
        if p["name"] == "python":
            found = [f for f in (stage / "runtime/LICENSE.txt", stage / "runtime/lib/python3.14/LICENSE.txt") if f.is_file()]
        if p["name"] == "msvc-runtime":
            found = []
        elif not found:
            raise SystemExit(f"no licence file for {p['name']}")
        for f in found:
            rel = f.relative_to(info).as_posix().replace("licenses/", "").replace("/", "-") if info else f.name
            write(out / p["name"] / rel, f.read_bytes())
    if key == "win":
        lines += ["", "两个计分库由 MinGW-w64 GCC 13 编译，静态包含 GCC 运行库（GPL-3.0 附运行库例外）和 MinGW-w64 运行库，声明在 `mingw-w64/`。",
                  "`runtime/msvcp140.dll` 和 `vcruntime140*.dll` 是微软 Visual C++ 可再发行文件，未改动，仍带微软签名。"]
    if key == "mac":
        lines += ["", "两个计分库从本项目源码编译。用 Zig 交叉编译时静态包含 LLVM libc++（Apache-2.0 附 LLVM 例外），许可在 `libcxx/`。"]
    lines += ["", "Lovely 0.10.0 的许可在 `loader/`。项目自己的代码（`app/`、`engine/`）见根目录 LICENSE。",
              "PyTorch 官方文件自带 OpenMP 等组件，其声明在 `torch/` 的 NOTICE 和 LICENSE 中。", ""]
    if (HERE / "licences-extra" / key).is_dir():
        shutil.copytree(HERE / "licences-extra" / key, out, dirs_exist_ok=True)
    write(out / "README.md", "\n".join(lines).encode())


def assemble(stage, key, runtime, native):
    spec = PLATFORMS[key]
    for f in APP:
        write(stage / "app" / f, (ADVISOR / f).read_bytes())
    write(stage / "app/cases.jsonl.gz", (ADVISOR / "cases/few.jsonl.gz").read_bytes())
    for f in spec["scripts"]:
        write(stage / f, (ADVISOR / f).read_bytes())
        (stage / f).chmod(0o755)
    readme = (ADVISOR / "README.package.md").read_text(encoding="utf-8")
    for word in ("SYSTEM", "DISK", "SWITCH", "START", "TROUBLE", "REMOVE"):
        readme = readme.replace("{" + word + "}", spec[word])
    write(stage / "README.md", readme.replace("{CALIBRATION}", CALIBRATION).encode())
    write(stage / "metadata.json", (ADVISOR / "metadata.json").read_bytes())
    write(stage / "LICENSE", (ROOT / "LICENSE").read_bytes())
    for f in (spec["loader"], "LICENSE-Lovely.txt"):
        write(stage / "loader" / f, (ROOT / "loader" / f).read_bytes())
    for f in ("manifest.json", "single.pt", "average.pt", "critic.pt"):
        write(stage / "models" / f, (ROOT / "models" / f).read_bytes())
    for f in sorted((ROOT / "engine").rglob("*")):
        if f.is_file() and f.suffix in (".py", ".cpp", ".hpp"):
            write(stage / "engine" / f.relative_to(ROOT / "engine"), f.read_bytes())
    for f in ("stage8_v231/libfast_combat.so", "stage8_v24/libscore_lift.so"):
        data = (native / f).read_bytes()
        assert data.startswith(spec["library"]), f"{f} was built for another platform"
        write(stage / "engine" / f, data)
    shutil.copytree(runtime, stage / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    licences(stage, spec, key)


def compile_all(stage, python):
    """Ready-made bytecode, so that the first start does not compile 1500 files. It is never rewritten or checked again."""
    dirs = [str(stage / d) for d in ("app", "engine", "runtime")]
    subprocess.run([str(python), "-I", "-m", "compileall", "-q", "-j", "2", "-s", str(stage), "--invalidation-mode", "unchecked-hash", *dirs],
                   check=False)
    made = list(stage.rglob("*.pyc"))
    assert len(made) > 1000 and all(".cpython-314." in p.name for p in made), "needs CPython 3.14"


def check(stage, key):
    spec = PLATFORMS[key]
    sys.path.insert(0, str(ADVISOR))
    import start
    assert start.digest(stage / "loader" / spec["loader"]) == start.LOVELY[spec["loader"]], "loader is not the released one"
    models = json.loads((stage / "models/manifest.json").read_text(encoding="utf-8"))
    for item in (*models["actors"].values(), models["critic"]):
        assert start.digest(stage / "models" / item["file"]) == item["sha256"], item["file"]
    print_of = json.loads((ADVISOR / "build/fingerprint.json").read_text())
    for name, want in print_of.items():
        assert start.digest(stage / "engine" / name) == want, f"{name} differs from the checkpoints' fingerprint"
    for path in sorted(p for p in stage.rglob("*") if p.is_file()):
        rel = path.relative_to(stage).as_posix()
        data = path.read_bytes()
        assert not path.is_symlink(), rel
        assert not FORBIDDEN.search(rel), f"unexpected file {rel}"
        hit = next((x for x in (*PRIVATE, HOME) if x in data), None)
        assert hit is None, f"{rel} contains {hit}"
        if not rel.startswith(("runtime/", "licenses/")) and path.suffix not in (".pt", ".so", ".dll", ".dylib", ".pyc", ".gz"):
            found = SUSPECT.search(data)
            assert not found, (rel, found)
            data.decode("utf-8")
            assert path.suffix != ".cmd" or data.count(b"\n") == data.count(b"\r\n"), rel
            assert path.suffix == ".cmd" or rel.startswith("loader/") or b"\r" not in data, rel
        assert not re.search(r"\{[A-Z]+\}", data.decode("utf-8")) if rel == "README.md" else True, "unfilled README"


def pack(stage, out):
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    listing = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage).as_posix()}\n" for p in files)
    write(stage / "files.sha256", listing.encode())
    files = sorted([*files, stage / "files.sha256"])
    path = out / f"{stage.name}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            info = zipfile.ZipInfo(f"{stage.name}/{p.relative_to(stage).as_posix()}", (2026, 12, 27, 0, 0, 0))
            info.create_system = 3  # Unix, so that programs stay executable on a Mac
            info.external_attr = (0o100755 if p.stat().st_mode & 0o111 else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with p.open("rb") as src, z.open(info, "w", force_zip64=False) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist()) == len(files)
        longest = max(z.namelist(), key=len)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    size = sum(p.stat().st_size for p in files)
    print(f"{path}\n{path.stat().st_size} bytes, {len(files)} files, {size} bytes unpacked, longest path {len(longest)}\nsha256 {h.hexdigest()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("platform", choices=PLATFORMS)
    ap.add_argument("runtime", type=Path)
    ap.add_argument("native", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--compiler", type=Path)
    ap.add_argument("--keep", type=Path, help="also leave the unpacked package in this new folder")
    args = ap.parse_args()
    spec = PLATFORMS[args.platform]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.keep:
        args.keep.mkdir(parents=True)
    folder = args.keep or Path(tempfile.mkdtemp(dir=args.out))
    try:
        stage = folder / f"RoadAdvisor-{spec['name']}-{VERSION}"
        assemble(stage, args.platform, args.runtime, args.native)
        compile_all(stage, args.compiler or stage / "runtime" / spec["python"])
        check(stage, args.platform)
        pack(stage, args.out)
    finally:
        if not args.keep:
            shutil.rmtree(folder)


if __name__ == "__main__":
    main()
