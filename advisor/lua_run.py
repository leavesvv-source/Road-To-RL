"""Run one Lua test file with whatever LuaJIT is at hand: a luajit binary or the lupa package."""
from pathlib import Path
import shutil
import subprocess
import sys


def run(script, *args):
    """(exit code, output)"""
    for name in ("luajit", "/Library/TeX/texbin/texluajit"):
        exe = shutil.which(name)
        if exe:
            done = subprocess.run([exe, str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8")
            return done.returncode, done.stdout + done.stderr
    try:
        from lupa.luajit21 import LuaRuntime, LuaError
    except ImportError:
        return None, "no LuaJIT"
    lua, out = LuaRuntime(encoding="utf-8"), []
    g = lua.globals()
    g.print = lambda *a: out.append("\t".join(map(str, a)))
    g.arg = lua.table_from([str(a) for a in args])
    try:
        lua.execute(Path(script).read_text(encoding="utf-8"))
    except LuaError as e:
        return 1, "\n".join([*out, str(e)])
    return 0, "\n".join(out)


if __name__ == "__main__":
    code, text = run(*sys.argv[1:])
    print(text)
    sys.exit(code or 0)
