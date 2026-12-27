"""Compiles the two scoring libraries inside an engine folder: build_native.py mac|win|linux ENGINE

The compiler is taken from CXX, else clang++ (mac), MinGW-w64 g++ (win) or g++ (linux). The Windows files are DLLs and the
Mac files are dylibs, but both keep the names ending in .so, because the engine code opens them under these names.

On another system the Mac files can be made with Zig, which brings the headers and signs ad hoc:
    CXX="zig c++ -target aarch64-macos.14.0" python build_native.py mac ENGINE
"""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

FLAGS = {
    "mac": ["-dynamiclib", "-arch", "arm64", "-mmacosx-version-min=14.0"],
    "win": ["-shared", "-march=x86-64-v2", "-static", "-s"],
    "linux": ["-shared", "-fPIC", "-march=x86-64-v2"],
}
COMPILER = {"mac": ["clang++"], "win": ["x86_64-w64-mingw32-g++-posix"], "linux": ["g++"]}
# Without -ffp-contract=off some compilers merge a*b+c into one rounding and the last digit of a score changes.
COMMON = ["-O3", "-ffp-contract=off", "-fno-fast-math"]


def main(target, engine):
    engine = Path(engine).resolve()
    combat, lift = engine / "stage8_v231", engine / "stage8_v24"
    stamp = hashlib.sha256((lift / "score_lift.cpp").read_bytes() + (combat / "fast_score_core.hpp").read_bytes()).hexdigest()[:16]
    cxx = shlex.split(os.environ["CXX"]) if os.environ.get("CXX") else COMPILER[target]
    # Relative paths, and a name of its own for each Mac library: otherwise the linker stores the full path of this folder.
    jobs = [["-std=c++17", "stage8_v231/fast_combat.cpp", "-o", "stage8_v231/libfast_combat.so"],
            ["-std=c++20", f'-DSL_STAMP="{stamp}"', "stage8_v24/score_lift.cpp", "-o", "stage8_v24/libscore_lift.so"]]
    cross = target == "mac" and sys.platform != "darwin"
    flags = ["-shared", "-s"] if cross else FLAGS[target]
    for job in jobs:
        name = ["-install_name", f"@loader_path/{Path(job[-1]).name}"] if target == "mac" else []
        cmd = [*cxx, *COMMON, *flags, *name, *job]
        print(" ".join(shlex.quote(x) for x in cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=engine)
        out = engine / job[-1]
        if target == "mac" and not cross:
            subprocess.run(["codesign", "--force", "--sign", "-", str(out)], check=True)
        print(out.name, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
