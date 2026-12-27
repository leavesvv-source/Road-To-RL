"""Copy the inference part of the training project: extract_engine.py SOURCE TARGET FILES.json

FILES.json holds the hashes stored in the checkpoints. Those files are copied unchanged. Of every other module only the
top-level statements that inference can reach are kept, with their text unchanged.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

ENTRY = {
    "stage8_v24.transport": "BACK STAKE Game PHASE_TO_GROUP build_decision_v231 capture_public_joker_keys features "
                            "player_view polish public_obs raw_legal_actions resolve_action plan_table",
    "stage8_v24.model_v24": "load_v24 load_critic",
    "stage8_v24.rollout": "configure infer power_of",
    "stage8_v24.fast_plan": "install",
    "stage8_v231.model": "collate_state_v231",
    "stage8_v231.features": "encode_state_tokens_v231",
}
IMPORT = (ast.Import, ast.ImportFrom)


class Module:
    def __init__(self, root, name):
        self.name = name
        folder = root / name.replace(".", "/")
        self.file = folder / "__init__.py" if folder.is_dir() else folder.with_suffix(".py")
        self.package = name if folder.is_dir() else name.rpartition(".")[0]
        self.text = self.file.read_text(encoding="utf-8") if self.file.is_file() else ""
        self.body = ast.parse(self.text).body
        self.defs = {}      # Name -> the top-level statements that define it
        self.effects = []   # Statements that define nothing, such as os.environ[...] = ...
        for i, node in enumerate(self.body):
            names = set() if skipped(node) else bound(node)
            for x in names:
                self.defs.setdefault(x, []).append(i)
            if not names and not skipped(node):
                self.effects.append(i)
        self.keep = {}      # Statement -> None, or the names in use of an import


def skipped(node):
    if isinstance(node, ast.If):
        test = ast.unparse(node.test)
        return any(x in test for x in ("__name__", "sys.path", "__package__"))
    return isinstance(node, ast.Pass) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))


def bound(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return {node.name}
    out = set()
    for x in ast.walk(node):
        if isinstance(x, IMPORT):
            out |= {a.asname or a.name.split(".")[0] for a in x.names}
        elif isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and not isinstance(node, ast.For):
            out.add(x.id)
    return out


class Shaker:
    def __init__(self, root, files):
        self.root = root
        self.project = {p.name for p in root.iterdir() if p.is_dir()} | {p.stem for p in root.glob("*.py")}
        self.whole = {f[:-3].replace("/", ".") for f in files if f.endswith(".py")}
        self.modules, self.todo = {}, []

    def own(self, name):
        return name.split(".")[0] in self.project

    def exists(self, name):
        p = self.root / name.replace(".", "/")
        return p.is_dir() or p.with_suffix(".py").is_file()

    def module(self, name):
        if name not in self.modules:
            if "." in name:
                self.module(name.rpartition(".")[0])
            m = self.modules[name] = Module(self.root, name)
            chosen = range(len(m.body)) if name in self.whole else m.effects
            self.todo += [(m, i, None) for i in chosen]
        return self.modules[name]

    def need(self, name, attr):
        m = self.module(name)
        if attr in m.defs:
            self.todo += [(m, i, attr) for i in m.defs[attr]]
        elif self.exists(f"{name}.{attr}"):
            self.module(f"{name}.{attr}")
        elif not attr.startswith("__"):
            raise SystemExit(f"{name} has no {attr}")

    def target(self, m, node):
        if not node.level:
            return node.module
        base = m.package.split(".")
        base = base[:len(base) - node.level + 1]
        return ".".join(base + [node.module] * bool(node.module))

    def follow(self, m, node, only=None):
        for a in node.names:
            name = a.asname or (a.name if isinstance(node, ast.ImportFrom) else a.name.split(".")[0])
            if only is not None and name != only:
                continue
            if isinstance(node, ast.ImportFrom):
                source = self.target(m, node)
                if self.own(source):
                    self.need(source, a.name)
            elif self.own(a.name):
                self.module(a.name)

    def modules_in(self, m):
        """Local names that stand for a project module."""
        out = {}
        for top in m.body:
            for node in ast.walk(top):
                if isinstance(node, ast.Import):
                    out.update({a.asname or a.name: a.name for a in node.names if self.own(a.name)})
                elif isinstance(node, ast.ImportFrom) and self.own(self.target(m, node)):
                    source = self.target(m, node)
                    out.update({a.asname or a.name: f"{source}.{a.name}" for a in node.names
                                if self.exists(f"{source}.{a.name}")})
        return out

    def run(self):
        for name, attrs in ENTRY.items():
            for attr in attrs.split():
                self.need(name, attr)
        while self.todo:
            m, i, attr = self.todo.pop()
            node = m.body[i]
            if isinstance(node, IMPORT):
                names = m.keep.setdefault(i, set())
                every = {a.asname or a.name.split(".")[0] for a in node.names}
                for x in {attr} if attr else every:
                    if x not in names:
                        names.add(x)
                        self.follow(m, node, x)
                continue
            if i in m.keep:
                continue
            m.keep[i] = None
            local = self.modules_in(m)
            for x in ast.walk(node):
                if isinstance(x, IMPORT):
                    self.follow(m, x)
                elif isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in local:
                    self.need(local[x.value.id], x.attr)
                elif isinstance(x, ast.Name) and x.id in m.defs:
                    self.todo += [(m, k, x.id) for k in m.defs[x.id]]
        return self

    def render(self, m):
        lines = m.text.splitlines(keepends=True)
        out, last = [], None
        for i, node in enumerate(m.body):
            if i not in m.keep and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
                continue
            first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
            if isinstance(node, IMPORT) and m.keep.get(i) is not None:
                kept = [a for a in node.names if (a.asname or a.name.split(".")[0]) in m.keep[i]]
                if len(kept) < len(node.names):
                    names = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in kept)
                    head = f"from {'.' * node.level}{node.module or ''} " if isinstance(node, ast.ImportFrom) else ""
                    text = f"{head}import {names}\n"
                    out.append(text if len(text) < 120 or not head else f"{head}import (\n    {names})\n")
                    last = i
                    continue
            while first and lines[first - 1].startswith("#"):
                first -= 1
            big = isinstance(node, (ast.FunctionDef, ast.ClassDef))
            if out and (big or isinstance(m.body[last], (ast.FunctionDef, ast.ClassDef, *IMPORT))) \
                    and not (isinstance(node, IMPORT) and isinstance(m.body[last], IMPORT)):
                out.append("\n\n" if big or not isinstance(m.body[last], IMPORT) else "\n")
            out.append("".join(lines[first:node.end_lineno]).rstrip("\n") + "\n")
            last = i
        return "".join(out)


def main(source, target, files):
    source, target = Path(source), Path(target)
    files = json.loads(Path(files).read_text())
    if target.exists():
        raise SystemExit(f"{target} exists")
    shaker = Shaker(source, files).run()
    total = 0
    for name, m in sorted(shaker.modules.items()):
        rel = m.file.relative_to(source)
        data = m.file.read_bytes() if name in shaker.whole else shaker.render(m).encode()
        compile(data, str(rel), "exec")
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_bytes(data)
        total += len(data)
        print(f"{len(data):7d} of {len(m.text.encode()):7d}  {rel}{'  (whole)' if name in shaker.whole else ''}")
    for rel in files:
        data = (source / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == files[rel], rel
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_bytes(data)
    print(total, "bytes of Python")


if __name__ == "__main__":
    main(*sys.argv[1:])
