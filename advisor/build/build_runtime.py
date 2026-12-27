"""Builds the portable Python with torch: build_runtime.py mac|win|linux TARGET [--cache DIR]

Every part comes from runtime.lock.json (official address and SHA-256). Nothing is installed on this computer.
TARGET must not exist. Needs Python 3.9 or newer and no other package. "linux" is for tests only.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
# Relative to the Python folder: development files that inference never opens.
DROP_PYTHON = re.compile(r"(include|libs|share|tcl|Scripts)/|bin/(?!python3)|bin/python3[.]14-config|bin/python3-config|"
                         r"lib/(pkgconfig|tcl|tk|itcl|thread|libtcl|libtk|tcl9|tk9)|DLLs/(tcl|tk|_tkinter|sqlite3|_sqlite3|_test|_ctypes_test|xxlimited)|"
                         r"(?:Lib|lib/python3[.]14)/(test|idlelib|tkinter|turtledemo|ensurepip|venv|pydoc_data|turtle[.]py|"
                         r"site-packages/|config-3[.]14|lib-dynload/(_test|_ctypes_test|_tkinter|xxlimited|_sqlite3))")
# Relative to site-packages.
DROP_PACKAGES = re.compile(r"torch/(include|share|test|bin)/|torch/lib/[^/]*[.](lib|pdb|a)$|torch/testing/_internal/|"
                           r"(numpy|sympy|networkx|mpmath|gymnasium|jackdaw|fsspec)/(.*/)?tests?/|numpy/(f2py|_core/include|random/lib|_core/lib)/|"
                           r"torch/ao/pruning/_experimental/|torch/_inductor/codegen/cuda/cutlass_lib_extensions/|functorch/csrc/|torchgen/packaged/|sympy/(parsing/(autolev|latex)|benchmarks)/|"
                           r".*/__pycache__/|.*[.]pyi$|[^/]+[.]data/(scripts|data)/|jackdaw/viewer/|gymnasium/envs/(box2d|mujoco|toy_text|classic_control|phys2d|tabular)/")
KEEP_PACKAGES = re.compile(r"torch/testing/_internal/(__init__|logging_tensor)[.]py$|torch/bin/torch_shm_manager$")


def fetch(part, cache):
    file = cache / part["sha256"]
    if not file.is_file():
        print("下载", part["name"], part["version"], flush=True)
        tmp = file.with_suffix(".part")
        if shutil.which("curl"):    # A Python from python.org has no certificates of its own. curl uses those of the system.
            subprocess.run(["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--retry", "5", "--connect-timeout", "30",
                            "-o", str(tmp), part["url"]], check=True)
        else:
            with urllib.request.urlopen(part["url"]) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        tmp.replace(file)
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != part["sha256"]:
        file.unlink()
        raise SystemExit(f"{part['name']} 的 SHA-256 不符，已删除下载的文件，请重试。")
    return file


def safe(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise SystemExit(f"unsafe path {name}")
    return p


def unpack_python(file, target):
    """Symbolic links become copies of nothing: only python3.14 itself is kept under bin/."""
    with tarfile.open(file) as tar:
        for m in tar:
            rel = PurePosixPath(*safe(m.name).parts[1:])
            if not rel.parts or DROP_PYTHON.match(str(rel) + "/" * m.isdir()) or not m.isfile():
                continue
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            out.chmod(0o755 if m.mode & 0o111 else 0o644)


def unpack_wheel(file, site):
    with zipfile.ZipFile(file) as z:
        for info in z.infolist():
            name = str(safe(info.filename))
            if info.is_dir() or DROP_PACKAGES.match(name) and not KEEP_PACKAGES.match(name):
                continue
            name = re.sub(r"^[^/]+[.]data/(purelib|platlib)/", "", name)
            out = site / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            out.chmod(0o755 if (info.external_attr >> 16) & 0o111 else 0o644)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("platform", choices=("mac", "win", "linux"))
    ap.add_argument("target", type=Path)
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    args = ap.parse_args()
    if args.target.exists():
        raise SystemExit(f"{args.target} 已存在，请换一个新目录。")
    args.cache.mkdir(parents=True, exist_ok=True)
    parts = json.loads((HERE / "runtime.lock.json").read_text(encoding="utf-8"))[args.platform]
    files = {p["name"]: fetch(p, args.cache) for p in parts}
    args.target.mkdir(parents=True)
    unpack_python(files.pop("python"), args.target)
    site = args.target / ("Lib/site-packages" if args.platform == "win" else "lib/python3.14/site-packages")
    for part in parts:
        if "take" in part:  # Single files out of a larger package, next to python.exe
            with zipfile.ZipFile(files.pop(part["name"])) as z:
                for name, new in part["take"].items():
                    (args.target / new).write_bytes(z.read(name))
    for file in files.values():
        unpack_wheel(file, site)
    every = [p for p in args.target.rglob("*") if p.is_file()]
    print(f"{args.target}: {len(every)} 个文件，{sum(p.stat().st_size for p in every) / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
