"""Reads Windows DLLs without Windows: imports, exports, machine.

    python pe.py FOLDER    lists every DLL that the folder needs but neither holds nor may expect from Windows itself
"""
from pathlib import Path
import struct
import sys

# Part of every Windows 10 and 11. The names api-ms-win-* and ext-ms-* are resolved by Windows.
SYSTEM = set("""kernel32 kernelbase ntdll user32 advapi32 ws2_32 ole32 oleaut32 shell32 shlwapi bcrypt bcryptprimitives crypt32 rpcrt4
    version winmm psapi iphlpapi dbghelp secur32 gdi32 msvcrt ucrtbase mswsock powrprof userenv normaliz wintrust setupapi cfgmgr32
    propsys dnsapi imagehlp imagehlp pdh wsock32 combase synchronization comctl32 comdlg32 imm32 winspool.drv""".split())


class Image:
    def __init__(self, path):
        self.data = d = Path(path).read_bytes()
        pe = struct.unpack_from("<I", d, 0x3C)[0]
        assert d[:2] == b"MZ" and d[pe:pe + 4] == b"PE\0\0", f"{path} is no Windows program"
        self.machine, count = struct.unpack_from("<HH", d, pe + 4)
        size = struct.unpack_from("<H", d, pe + 20)[0]
        optional = pe + 24
        directories = optional + (112 if struct.unpack_from("<H", d, optional)[0] == 0x20B else 96)
        self.folder = [struct.unpack_from("<II", d, directories + 8 * i) for i in range(14)]
        self.sections = [struct.unpack_from("<IIII", d, optional + size + 40 * i + 8) for i in range(count)]

    def at(self, rva):
        for size, start, raw, offset in self.sections:
            if start <= rva < start + max(size, raw):
                return offset + rva - start
        raise ValueError(hex(rva))

    def text(self, rva):
        i = self.at(rva)
        return self.data[i:self.data.index(b"\0", i)].decode("ascii", "replace")

    def imports(self, delayed=False):
        rva, out = self.folder[13 if delayed else 1][0], []
        step, name = (32, 4) if delayed else (20, 12)
        i = self.at(rva) if rva else None
        while rva and struct.unpack_from("<I", self.data, i + name)[0]:
            out.append(self.text(struct.unpack_from("<I", self.data, i + name)[0]))
            i += step
        return out

    def exports(self):
        rva = self.folder[0][0]
        if not rva:
            return []
        i = self.at(rva)
        count, names = struct.unpack_from("<I", self.data, i + 24)[0], struct.unpack_from("<I", self.data, i + 32)[0]
        return [self.text(struct.unpack_from("<I", self.data, self.at(names) + 4 * k)[0]) for k in range(count)]


def missing(folder):
    files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in (".dll", ".pyd", ".exe", ".so")]
    here = {p.name.lower() for p in files}
    out = {}
    for p in files:
        image = Image(p)
        assert image.machine == 0x8664, f"{p} is not x64"
        for name in {n.lower() for n in image.imports() + image.imports(True)}:
            if name not in here and name.removesuffix(".dll") not in SYSTEM and not name.startswith(("api-ms-win-", "ext-ms-")):
                out.setdefault(name, []).append(p.relative_to(folder).as_posix())
    return out


if __name__ == "__main__":
    lost = missing(sys.argv[1])
    for name, users in sorted(lost.items()):
        print(name, "is needed by", *users[:5])
    sys.exit(bool(lost))
