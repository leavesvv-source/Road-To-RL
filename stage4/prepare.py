#!/usr/bin/env python3
"""Reproducible isolated workspace builder for Stage 4 (2x2 feature ablation).

Usage:
    python3 -m stage4.prepare --dest .s4_workspace

Uses Python standard library only. Copies code files into a fresh destination
directory (preserving relative paths, with no data, weights, or symlinks) and
applies guarded single-match string patches to the copies only.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Sequence

REQUIRED_STAGE4_FILES = ("__init__.py", "econ.py", "build.py")
OPTIONAL_STAGE4_FILES = (
    "launch.sh",
    "smoke.sh",
    "preflight.py",
    "sync.sh",
    "watch.sh",
    "analysis.py",
    "audit.py",
    "report.py",
    "replays.py",
    "test_econ.py",
    "test_build.py",
)


def _patch_once(text: str, old: str, new: str, *, path: Path, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Guarded patch {label!r} failed on {path}: expected 1 match, found {count}"
        )
    return text.replace(old, new, 1)


def _copy_regular_file(src: Path, dst: Path) -> None:
    if src.is_symlink():
        raise ValueError(f"Refusing to copy symlink into isolated workspace: {src}")
    if not src.is_file():
        raise FileNotFoundError(f"Required source file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst, follow_symlinks=False)


def _collect_copy_manifest(src_root: Path) -> list[Path]:
    rel_paths: list[Path] = [Path("bc_pilot.py")]

    stage2_dir = src_root / "stage2"
    if not stage2_dir.is_dir():
        raise FileNotFoundError(f"Missing stage2 directory: {stage2_dir}")
    for p in sorted(stage2_dir.glob("*.py")):
        rel_paths.append(Path("stage2") / p.name)

    stage3_dir = src_root / "stage3"
    if not stage3_dir.is_dir():
        raise FileNotFoundError(f"Missing stage3 directory: {stage3_dir}")
    for pattern in ("*.py", "*.sh"):
        for p in sorted(stage3_dir.glob(pattern)):
            rel_paths.append(Path("stage3") / p.name)
    fast_cpp = stage3_dir / "fast_score.cpp"
    if not fast_cpp.is_file():
        raise FileNotFoundError(f"Missing stage3/fast_score.cpp: {fast_cpp}")
    rel_paths.append(Path("stage3") / "fast_score.cpp")

    stage4_dir = src_root / "stage4"
    if not stage4_dir.is_dir():
        raise FileNotFoundError(f"Missing stage4 directory: {stage4_dir}")
    for name in REQUIRED_STAGE4_FILES:
        rel_paths.append(Path("stage4") / name)
    for name in OPTIONAL_STAGE4_FILES:
        cand = stage4_dir / name
        if cand.exists() and not cand.is_symlink() and cand.is_file():
            rel_paths.append(Path("stage4") / name)

    # Deduplicate preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for rp in rel_paths:
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def _patch_bc_pilot(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    text = _patch_once(
        text,
        "import argparse, gzip, hashlib, json, random\n",
        "import argparse, gzip, hashlib, json, os, random, sys\n",
        path=path,
        label="bc_pilot imports",
    )

    text = _patch_once(
        text,
        "STATE_DIM, CAND_DIM = 20, 17\n",
        "BASE_STATE_DIM, BASE_CAND_DIM = 20, 17\n",
        path=path,
        label="bc_pilot base dims",
    )

    stage4_block = '''
def card_key(c: dict[str, Any] | None) -> str:
    if not c: return "__none__"
    if c.get("face_down"): return "__face_down__"
    k = str(c.get("key") or "__unknown__")
    return f"{k}:{c['front']}" if c.get("front") else k

_BC_ROOT = str(Path(__file__).resolve().parent)
if _BC_ROOT not in sys.path:
    sys.path.insert(0, _BC_ROOT)

from stage4 import build as _s4_build, econ as _s4_econ

VALID_VARIANTS: tuple[str, ...] = ("base", "econ", "build", "both")
ECON_STATE_DIM, ECON_CAND_DIM = int(_s4_econ.STATE_DIM), int(_s4_econ.CAND_DIM)
BUILD_STATE_DIM, BUILD_CAND_DIM = int(_s4_build.STATE_DIM), int(_s4_build.CAND_DIM)
if min(ECON_STATE_DIM, ECON_CAND_DIM, BUILD_STATE_DIM, BUILD_CAND_DIM) < 0:
    raise ValueError("Stage 4 feature dimensions must be non-negative")
STATE_DIM = BASE_STATE_DIM + ECON_STATE_DIM + BUILD_STATE_DIM
CAND_DIM = BASE_CAND_DIM + ECON_CAND_DIM + BUILD_CAND_DIM
OLD_IN_DIM = BASE_STATE_DIM + 8 + 32 + BASE_CAND_DIM + 16 + 32
NEW_IN_DIM = STATE_DIM + 8 + 32 + CAND_DIM + 16 + 32

def active_variant() -> str:
    raw = os.environ.get("BZ_VARIANT")
    if raw not in VALID_VARIANTS:
        raise ValueError(f"BZ_VARIANT must be set to one of {VALID_VARIANTS}, got {raw!r}")
    return raw

def stage4_metadata(variant: str | None = None) -> dict[str, Any]:
    v = active_variant() if variant is None else variant
    if v not in VALID_VARIANTS:
        raise ValueError(f"Invalid Stage 4 variant {v!r}; expected one of {VALID_VARIANTS}")
    return {
        "variant": v,
        "stage4_dims": {
            "base_state_dim": BASE_STATE_DIM,
            "econ_state_dim": ECON_STATE_DIM,
            "build_state_dim": BUILD_STATE_DIM,
            "state_dim": STATE_DIM,
            "base_cand_dim": BASE_CAND_DIM,
            "econ_cand_dim": ECON_CAND_DIM,
            "build_cand_dim": BUILD_CAND_DIM,
            "cand_dim": CAND_DIM,
        },
    }

def validate_checkpoint_metadata(
    ckpt: Any, *, context: str = "checkpoint", require_variant: bool = False
) -> str:
    cur = active_variant()
    if not isinstance(ckpt, dict):
        if require_variant:
            raise ValueError(f"{context}: expected dict checkpoint with 'variant' metadata")
        return cur
    top_v = ckpt.get("variant")
    cfg = ckpt.get("config")
    cfg_v = cfg.get("variant") if isinstance(cfg, dict) else None
    if top_v is not None and cfg_v is not None and top_v != cfg_v:
        raise ValueError(f"{context}: conflicting variant metadata top={top_v!r} vs config={cfg_v!r}")
    ckpt_v = top_v if top_v is not None else cfg_v
    if ckpt_v is None:
        if require_variant:
            raise ValueError(f"{context}: missing required 'variant' metadata (active BZ_VARIANT={cur!r})")
    else:
        if ckpt_v not in VALID_VARIANTS:
            raise ValueError(f"{context}: invalid checkpoint variant {ckpt_v!r}")
        if ckpt_v != cur:
            raise ValueError(
                f"{context}: checkpoint variant {ckpt_v!r} does not match active BZ_VARIANT={cur!r}"
            )
    ckpt_dims = ckpt.get("stage4_dims")
    if ckpt_dims is not None:
        expected_dims = stage4_metadata(cur)["stage4_dims"]
        if ckpt_dims != expected_dims:
            raise ValueError(
                f"{context}: checkpoint stage4_dims {ckpt_dims!r} != current {expected_dims!r}"
            )
    return cur

def expand_first_layer_weight(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D first-layer weight, got shape {tuple(weight.shape)}")
    in_features = int(weight.shape[1])
    if in_features == NEW_IN_DIM:
        return weight
    if in_features != OLD_IN_DIM:
        raise ValueError(
            f"Unexpected first-layer input width {in_features}; expected {OLD_IN_DIM} or {NEW_IN_DIM}"
        )
    out = torch.zeros((weight.shape[0], NEW_IN_DIM), dtype=weight.dtype, device=weight.device)
    out[:, :BASE_STATE_DIM] = weight[:, :BASE_STATE_DIM]
    out[:, STATE_DIM : STATE_DIM + 40] = weight[:, BASE_STATE_DIM : BASE_STATE_DIM + 40]
    old_c0 = BASE_STATE_DIM + 40
    new_c0 = STATE_DIM + 40
    out[:, new_c0 : new_c0 + BASE_CAND_DIM] = weight[:, old_c0 : old_c0 + BASE_CAND_DIM]
    out[:, new_c0 + CAND_DIM : new_c0 + CAND_DIM + 48] = weight[:, old_c0 + BASE_CAND_DIM : old_c0 + BASE_CAND_DIM + 48]
    return out

def expand_linear_layer_(layer: nn.Linear) -> nn.Linear:
    w_exp = expand_first_layer_weight(layer.weight.detach())
    layer.in_features = int(w_exp.shape[1])
    layer.weight = nn.Parameter(w_exp, requires_grad=layer.weight.requires_grad)
    return layer

def expand_state_dict(state: Any, weight_keys: tuple[str, ...]) -> dict[str, Any]:
    out = dict(state)
    for key in weight_keys:
        val = out.get(key)
        if isinstance(val, torch.Tensor):
            out[key] = expand_first_layer_weight(val)
    return out
'''

    text = _patch_once(
        text,
        '''def card_key(c: dict[str, Any] | None) -> str:
    if not c: return "__none__"
    if c.get("face_down"): return "__face_down__"
    k = str(c.get("key") or "__unknown__")
    return f"{k}:{c['front']}" if c.get("front") else k
''',
        stage4_block.lstrip("\n"),
        path=path,
        label="bc_pilot stage4 helpers",
    )

    text = _patch_once(
        text,
        '''    c_num = np.zeros((len(legal), CAND_DIM), dtype=np.float32)
    c_kind, c_key, kinds = np.zeros(len(legal), dtype=np.int64), np.zeros(len(legal), dtype=np.int64), []
    for i, act in enumerate(legal):
        kstr = str(act[0]); kinds.append(kstr); c_kind[i] = hbucket("kind", kstr, KIND_BUCKETS)
        c, price = resolve_card(obs, act)
        ck = card_key(c)
        c_key[i] = 0 if ck == "__none__" else 1 + hbucket("key", ck, KEY_BUCKETS)
        st, ed = ((c.get("stickers") or {}) if c else {}), (str(c.get("edition") or "").lower() if c else "")
        pt = st.get("perish_tally")
        idx = float(act[-1]) / 10.0 if len(act) > 1 and isinstance(act[-1], int) else -0.1
        c_num[i] = [
            price / 10.0, (float(c.get("sell_cost", 0)) if c else 0.0) / 10.0, float(price <= dollars), (dollars - price) / 20.0,
            idx, float(c is not None), float(bool(st.get("eternal"))), float(bool(st.get("perishable"))),
            float(pt) / 5.0 if isinstance(pt, (int, float)) else 0.0, float(bool(st.get("rental"))), float(bool(st.get("pinned"))),
            float(bool(c and c.get("debuff"))), float(ed == "foil"), float(ed == "holo"), float(ed == "polychrome"),
            float(ed == "negative"), float(bool(c and c.get("seal"))),
        ]
    return (s_num, pack_id, owned, c_num, c_kind, c_key, label, phase, kinds), dropped''',
        '''    c_base = np.zeros((len(legal), BASE_CAND_DIM), dtype=np.float32)
    c_kind, c_key, kinds = np.zeros(len(legal), dtype=np.int64), np.zeros(len(legal), dtype=np.int64), []
    for i, act in enumerate(legal):
        kstr = str(act[0]); kinds.append(kstr); c_kind[i] = hbucket("kind", kstr, KIND_BUCKETS)
        c, price = resolve_card(obs, act)
        ck = card_key(c)
        c_key[i] = 0 if ck == "__none__" else 1 + hbucket("key", ck, KEY_BUCKETS)
        st, ed = ((c.get("stickers") or {}) if c else {}), (str(c.get("edition") or "").lower() if c else "")
        pt = st.get("perish_tally")
        idx = float(act[-1]) / 10.0 if len(act) > 1 and isinstance(act[-1], int) else -0.1
        c_base[i] = [
            price / 10.0, (float(c.get("sell_cost", 0)) if c else 0.0) / 10.0, float(price <= dollars), (dollars - price) / 20.0,
            idx, float(c is not None), float(bool(st.get("eternal"))), float(bool(st.get("perishable"))),
            float(pt) / 5.0 if isinstance(pt, (int, float)) else 0.0, float(bool(st.get("rental"))), float(bool(st.get("pinned"))),
            float(bool(c and c.get("debuff"))), float(ed == "foil"), float(ed == "holo"), float(ed == "polychrome"),
            float(ed == "negative"), float(bool(c and c.get("seal"))),
        ]
    variant = active_variant()
    if variant in ("econ", "both"):
        e_s, e_c = _s4_econ.features(obs, legal)
        e_s = np.asarray(e_s, dtype=np.float32)
        e_c = np.asarray(e_c, dtype=np.float32)
        if e_s.shape != (ECON_STATE_DIM,) or e_c.shape != (len(legal), ECON_CAND_DIM):
            raise ValueError(f"econ.features shape mismatch: {e_s.shape}, {e_c.shape}")
        if not (np.isfinite(e_s).all() and np.isfinite(e_c).all()):
            raise FloatingPointError("Non-finite values in stage4.econ.features")
    else:
        e_s = np.zeros(ECON_STATE_DIM, dtype=np.float32)
        e_c = np.zeros((len(legal), ECON_CAND_DIM), dtype=np.float32)
    if variant in ("build", "both"):
        b_s, b_c = _s4_build.features(obs, legal)
        b_s = np.asarray(b_s, dtype=np.float32)
        b_c = np.asarray(b_c, dtype=np.float32)
        if b_s.shape != (BUILD_STATE_DIM,) or b_c.shape != (len(legal), BUILD_CAND_DIM):
            raise ValueError(f"build.features shape mismatch: {b_s.shape}, {b_c.shape}")
        if not (np.isfinite(b_s).all() and np.isfinite(b_c).all()):
            raise FloatingPointError("Non-finite values in stage4.build.features")
    else:
        b_s = np.zeros(BUILD_STATE_DIM, dtype=np.float32)
        b_c = np.zeros((len(legal), BUILD_CAND_DIM), dtype=np.float32)
    s_num = np.concatenate([s_num, e_s, b_s], axis=0)
    c_num = np.concatenate([c_base, e_c, b_c], axis=1)
    return (s_num, pack_id, owned, c_num, c_kind, c_key, label, phase, kinds), dropped''',
        path=path,
        label="bc_pilot featurize append/mask",
    )

    text = _patch_once(
        text,
        '''class CandidateScorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kind_emb, self.pack_emb = nn.Embedding(KIND_BUCKETS, 16), nn.Embedding(PACK_BUCKETS, 8)
        self.key_emb = nn.Embedding(KEY_BUCKETS + 1, 32, padding_idx=0)
        in_dim = STATE_DIM + 8 + 32 + CAND_DIM + 16 + 32
        self.mlp = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))''',
        '''class CandidateScorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kind_emb, self.pack_emb = nn.Embedding(KIND_BUCKETS, 16), nn.Embedding(PACK_BUCKETS, 8)
        self.key_emb = nn.Embedding(KEY_BUCKETS + 1, 32, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(OLD_IN_DIM, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        if NEW_IN_DIM != OLD_IN_DIM:
            expand_linear_layer_(self.mlp[0])

    def load_state_dict(self, state_dict, strict: bool = True, *args, **kwargs):
        return super().load_state_dict(expand_state_dict(state_dict, ("mlp.0.weight",)), strict, *args, **kwargs)''',
        path=path,
        label="bc_pilot CandidateScorer expand",
    )

    text = _patch_once(
        text,
        '            torch.save({"epoch": ep, "val_nll": best_nll, "model_state": best_state, "args": {k: str(v) for k, v in vars(args).items()}}, ckpt_path)',
        '            torch.save({"epoch": ep, "val_nll": best_nll, "model_state": best_state, **stage4_metadata(), "args": {k: str(v) for k, v in vars(args).items()}}, ckpt_path)',
        path=path,
        label="bc_pilot save metadata",
    )

    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def _patch_stage2_ppo(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    text = _patch_once(
        text,
        "from bc_pilot import CAND_DIM, CandidateScorer, STATE_DIM, VALID_SPLITS, collate\n",
        (
            "from bc_pilot import (\n"
            "    BASE_CAND_DIM,\n"
            "    BASE_STATE_DIM,\n"
            "    CAND_DIM,\n"
            "    CandidateScorer,\n"
            "    NEW_IN_DIM,\n"
            "    OLD_IN_DIM,\n"
            "    STATE_DIM,\n"
            "    VALID_SPLITS,\n"
            "    active_variant,\n"
            "    collate,\n"
            "    expand_linear_layer_,\n"
            "    expand_state_dict,\n"
            "    stage4_metadata,\n"
            "    validate_checkpoint_metadata,\n"
            ")\n"
        ),
        path=path,
        label="stage2.ppo imports",
    )

    text = _patch_once(
        text,
        '''    def __init__(self) -> None:
        super().__init__()
        self.scorer = CandidateScorer()
        state_dim = STATE_DIM + 8 + 32
        cand_dim = CAND_DIM + 16 + 32
        self.value_head = nn.Sequential(
            nn.Linear(state_dim + cand_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.value_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.value_head[0].bias)
        nn.init.orthogonal_(self.value_head[2].weight, gain=0.01)
        nn.init.zeros_(self.value_head[2].bias)

    def load_bc_checkpoint(self, ckpt_path: Path, device: torch.device) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"BC checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(f"BC checkpoint missing 'model_state': {ckpt_path}")
        self.scorer.load_state_dict(ckpt["model_state"], strict=True)''',
        '''    def __init__(self) -> None:
        super().__init__()
        self.scorer = CandidateScorer()
        orig_state_dim = BASE_STATE_DIM + 8 + 32
        orig_cand_dim = BASE_CAND_DIM + 16 + 32
        self.value_head = nn.Sequential(
            nn.Linear(orig_state_dim + orig_cand_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.value_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.value_head[0].bias)
        nn.init.orthogonal_(self.value_head[2].weight, gain=0.01)
        nn.init.zeros_(self.value_head[2].bias)
        if NEW_IN_DIM != OLD_IN_DIM:
            expand_linear_layer_(self.value_head[0])

    def load_state_dict(self, state_dict, strict: bool = True, *args, **kwargs):
        return super().load_state_dict(
            expand_state_dict(state_dict, ("scorer.mlp.0.weight", "value_head.0.weight")),
            strict,
            *args,
            **kwargs,
        )

    def load_bc_checkpoint(self, ckpt_path: Path, device: torch.device) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"BC checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(f"BC checkpoint missing 'model_state': {ckpt_path}")
        validate_checkpoint_metadata(ckpt, context=f"BC checkpoint {ckpt_path}", require_variant=False)
        self.scorer.load_state_dict(ckpt["model_state"], strict=True)''',
        path=path,
        label="stage2.ppo ActorCritic init/load",
    )

    text = _patch_once(
        text,
        '            torch.save({"model_state": model.scorer.state_dict()}, config.out / "intermediate.pt")',
        '            torch.save({"model_state": model.scorer.state_dict(), **stage4_metadata()}, config.out / "intermediate.pt")',
        path=path,
        label="stage2.ppo intermediate metadata",
    )

    text = _patch_once(
        text,
        '    torch.save({"model_state": scorer_state}, policy_path)',
        '    torch.save({"model_state": scorer_state, **stage4_metadata()}, policy_path)',
        path=path,
        label="stage2.ppo policy metadata",
    )

    text = _patch_once(
        text,
        '    report = {\n        "arm": config.arm,',
        '    report = {\n        "arm": config.arm,\n        "variant": active_variant(),',
        path=path,
        label="stage2.ppo report metadata",
    )

    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def _patch_stage2_control(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    text = _patch_once(
        text,
        '''    def __init__(self, checkpoint: str | Path = DEFAULT_BC_CHECKPOINT) -> None:
        torch.set_num_threads(1)
        self.checkpoint = Path(checkpoint)
        self.device = torch.device("cpu")
        self.model = bc_pilot.CandidateScorer().to(self.device)
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()''',
        '''    def __init__(self, checkpoint: str | Path = DEFAULT_BC_CHECKPOINT) -> None:
        torch.set_num_threads(1)
        self.checkpoint = Path(checkpoint)
        self.device = torch.device("cpu")
        self.variant = bc_pilot.active_variant()
        self.model = bc_pilot.CandidateScorer().to(self.device)
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        bc_pilot.validate_checkpoint_metadata(
            ckpt, context=f"BCShop checkpoint {self.checkpoint}", require_variant=False
        )
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self.model.load_state_dict(state, strict=True)
        self.model.eval()''',
        path=path,
        label="stage2.control BCShop strict variant/load",
    )

    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def _patch_stage3_rollout(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    text = _patch_once(
        text,
        "from stage2.control import feature_row, run_game\n",
        "from bc_pilot import active_variant\nfrom stage2.control import feature_row, run_game\n",
        path=path,
        label="stage3.rollout import active_variant",
    )

    text = _patch_once(
        text,
        '''def _worker_main(worker_id: int, conn: Connection, use_fast_tactics: bool) -> None:
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tactics = _load_tactics(use_fast_tactics)''',
        '''def _worker_main(
    worker_id: int, conn: Connection, use_fast_tactics: bool, expected_variant: str
) -> None:
    try:
        got_variant = active_variant()
        if got_variant != expected_variant:
            raise ValueError(
                f"Rollout worker {worker_id} BZ_VARIANT={got_variant!r} != expected {expected_variant!r}"
            )
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tactics = _load_tactics(use_fast_tactics)''',
        path=path,
        label="stage3.rollout worker variant check",
    )

    text = _patch_once(
        text,
        '''        self.workers = workers
        self.use_fast_tactics = os.environ.get("BALATRO_FAST") == "1"''',
        '''        self.workers = workers
        self.variant = active_variant()
        self.use_fast_tactics = os.environ.get("BALATRO_FAST") == "1"''',
        path=path,
        label="stage3.rollout pool variant",
    )

    text = _patch_once(
        text,
        "                    args=(wid, child_conn, self.use_fast_tactics),\n",
        "                    args=(wid, child_conn, self.use_fast_tactics, self.variant),\n",
        path=path,
        label="stage3.rollout pass expected_variant",
    )

    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def _patch_stage3_train(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    text = _patch_once(
        text,
        "from stage2.ppo import (\n",
        (
            "from bc_pilot import active_variant, stage4_metadata, validate_checkpoint_metadata\n"
            "from stage2.ppo import (\n"
        ),
        path=path,
        label="stage3.train imports",
    )

    text = _patch_once(
        text,
        '''    def to_dict(self) -> dict[str, Any]:
        return {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(self).items()
        }''',
        '''    def to_dict(self) -> dict[str, Any]:
        out = {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(self).items()
        }
        out["variant"] = active_variant()
        return out''',
        path=path,
        label="stage3.train TrainConfig variant",
    )

    text = _patch_once(
        text,
        '''    scorer_state = {
        k: v.detach().cpu().clone() for k, v in model.scorer.state_dict().items()
    }
    _atomic_torch_save({"model_state": scorer_state}, policy_path)

    full_model_state = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    resume_payload = {
        "version": RESUME_VERSION,
        "step": int(step),''',
        '''    meta = stage4_metadata()
    scorer_state = {
        k: v.detach().cpu().clone() for k, v in model.scorer.state_dict().items()
    }
    _atomic_torch_save({"model_state": scorer_state, **meta}, policy_path)

    full_model_state = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    resume_payload = {
        "version": RESUME_VERSION,
        **meta,
        "step": int(step),''',
        path=path,
        label="stage3.train save_checkpoints metadata",
    )

    text = _patch_once(
        text,
        '''def train(
    config: TrainConfig,
    *,
    pool: Any | None = None,
    pool_factory: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    config.validate()
    device = torch.device(config.device)''',
        '''def train(
    config: TrainConfig,
    *,
    pool: Any | None = None,
    pool_factory: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    variant = active_variant()
    config.validate()
    device = torch.device(config.device)''',
        path=path,
        label="stage3.train active_variant",
    )

    text = _patch_once(
        text,
        '''    if config.resume is not None:
        resume_path = resolve_resume_path(config.resume)
        resume_ckpt = load_resume_checkpoint(resume_path)
        ckpt_arm = (resume_ckpt.get("config") or {}).get("arm")
        if ckpt_arm is not None and ckpt_arm != config.arm:
            raise ValueError(
                f"Resume checkpoint arm {ckpt_arm!r} does not match requested arm {config.arm!r}"
            )''',
        '''    if config.resume is not None:
        resume_path = resolve_resume_path(config.resume)
        resume_ckpt = load_resume_checkpoint(resume_path)
        validate_checkpoint_metadata(
            resume_ckpt,
            context=f"Resume checkpoint {resume_path}",
            require_variant=True,
        )
        ckpt_arm = (resume_ckpt.get("config") or {}).get("arm")
        if ckpt_arm is not None and ckpt_arm != config.arm:
            raise ValueError(
                f"Resume checkpoint arm {ckpt_arm!r} does not match requested arm {config.arm!r}"
            )''',
        path=path,
        label="stage3.train resume variant validation",
    )

    text = _patch_once(
        text,
        '''                log_row = {
                    "arm": config.arm,
                    "update": int(counters["updates"]),''',
        '''                log_row = {
                    "arm": config.arm,
                    "variant": variant,
                    "update": int(counters["updates"]),''',
        path=path,
        label="stage3.train log_row variant",
    )

    text = _patch_once(
        text,
        '                    f"{config.arm} step={cur_steps}/{config.steps} ep={ep_total} "',
        '                    f"{config.arm}[{variant}] step={cur_steps}/{config.steps} ep={ep_total} "',
        path=path,
        label="stage3.train print variant",
    )

    text = _patch_once(
        text,
        '''    return {
        "arm": config.arm,
        "out": str(config.out),''',
        '''    return {
        "arm": config.arm,
        "variant": variant,
        "stage4_dims": stage4_metadata(variant)["stage4_dims"],
        "out": str(config.out),''',
        path=path,
        label="stage3.train return variant",
    )

    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def _patch_stage3_monitor(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    text = _patch_once(
        text,
        '''import torch

from stage2.control import (''',
        '''import torch

_MONITOR_ROOT = Path(__file__).resolve().parent.parent
if str(_MONITOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_MONITOR_ROOT))

import bc_pilot
from stage2.control import (''',
        path=path,
        label="stage3.monitor sys.path and bc_pilot import",
    )

    text = _patch_once(
        text,
        '''        except (OSError, EOFError, RuntimeError, ValueError, KeyError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)''',
        '''        except ValueError:
            raise
        except (OSError, EOFError, RuntimeError, KeyError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)''',
        path=path,
        label="stage3.monitor fail-fast variant mismatch",
    )

    text = _patch_once(
        text,
        '''    if int(summary.get("n", -1)) != expected_n:
        raise VerificationError(f"{context}: summary.n mismatch")

    return enrich_summary(summary)''',
        '''    if int(summary.get("n", -1)) != expected_n:
        raise VerificationError(f"{context}: summary.n mismatch")
    cur_variant = bc_pilot.active_variant()
    cfg = summary.get("config") if isinstance(summary.get("config"), dict) else {}
    if cfg.get("variant") is not None and cfg.get("variant") != cur_variant:
        raise VerificationError(
            f"{context}: existing summary variant {cfg.get('variant')!r} != active BZ_VARIANT={cur_variant!r}"
        )

    return enrich_summary(summary)''',
        path=path,
        label="stage3.monitor verify_existing_job variant",
    )

    text = _patch_once(
        text,
        '''    rows = [build_curve_record(job, summary) for job, summary in items]
    _atomic_write_text(root / "curve.json", json.dumps(rows, indent=2) + "\\n")
    return rows''',
        '''    rows = [build_curve_record(job, summary) for job, summary in items]
    curve_name = f"curve_{arms[0]}.json" if len(arms) == 1 else "curve.json"
    _atomic_write_text(root / curve_name, json.dumps(rows, indent=2) + "\\n")
    return rows''',
        path=path,
        label="stage3.monitor per-arm curve file",
    )

    text = _patch_once(
        text,
        '''        "verify": True,
        "elapsed_s": elapsed_s,
    }''',
        '''        "verify": True,
        "variant": bc_pilot.active_variant(),
        "elapsed_s": elapsed_s,
    }''',
        path=path,
        label="stage3.monitor run_job variant config",
    )

    text = _patch_once(
        text,
        '''    if poll < 0:
        raise ValueError(f"--poll must be >= 0, got {poll}")
    if not arms:
        raise ValueError("--arms must be non-empty")''',
        '''    variant = bc_pilot.active_variant()
    if poll < 0:
        raise ValueError(f"--poll must be >= 0, got {poll}")
    if not arms:
        raise ValueError("--arms must be non-empty")
    curve_name = f"curve_{arms[0]}.json" if len(arms) == 1 else "curve.json"''',
        path=path,
        label="stage3.monitor run_monitor variant",
    )

    text = _patch_once(
        text,
        '''    print(
        f"[monitor] start root={_rel_str(root)} steps={steps} every={every} "
        f"workers={workers} poll={poll}s arms={list(arms)} "
        f"fast={os.environ.get('BALATRO_FAST', '0')} resumed={len(completed)}/{total_jobs}",
        flush=True,
    )

    if len(completed) == total_jobs:
        print(
            f"[monitor] all {total_jobs} jobs already verified complete; "
            f"curve updated at {_rel_str(root / 'curve.json')}",
            flush=True,
        )''',
        '''    print(
        f"[monitor] start root={_rel_str(root)} variant={variant} steps={steps} every={every} "
        f"workers={workers} poll={poll}s arms={list(arms)} "
        f"fast={os.environ.get('BALATRO_FAST', '0')} resumed={len(completed)}/{total_jobs}",
        flush=True,
    )

    if len(completed) == total_jobs:
        print(
            f"[monitor] all {total_jobs} jobs already verified complete; "
            f"curve updated at {_rel_str(root / curve_name)}",
            flush=True,
        )''',
        path=path,
        label="stage3.monitor start log variant and curve",
    )

    text = _patch_once(
        text,
        "f\"curve written to {_rel_str(root / 'curve.json')}\"",
        "f\"curve written to {_rel_str(root / curve_name)}\"",
        path=path,
        label="stage3.monitor done log curve",
    )

    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def prepare_workspace(dest: Path, src_root: Path | None = None) -> dict[str, object]:
    """Build a fresh isolated Stage 4 workspace at ``dest`` and patch copies only."""
    src = (Path(__file__).resolve().parent.parent if src_root is None else Path(src_root)).resolve()
    dst = Path(dest).resolve()

    if dst == src:
        raise ValueError(f"Destination must differ from source root: {dst}")
    if dst.exists():
        raise FileExistsError(f"Destination directory already exists (must be new): {dst}")
    if src in dst.parents and dst.name == "":
        raise ValueError(f"Invalid destination path: {dst}")

    manifest = _collect_copy_manifest(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=False, exist_ok=False)

    try:
        copied: list[str] = []
        for rel in manifest:
            _copy_regular_file(src / rel, dst / rel)
            copied.append(str(rel))

        _patch_bc_pilot(dst / "bc_pilot.py")
        _patch_stage2_ppo(dst / "stage2" / "ppo.py")
        _patch_stage2_control(dst / "stage2" / "control.py")
        _patch_stage3_rollout(dst / "stage3" / "rollout.py")
        _patch_stage3_train(dst / "stage3" / "train.py")
        _patch_stage3_monitor(dst / "stage3" / "monitor.py")
    except BaseException:
        shutil.rmtree(dst, ignore_errors=True)
        raise

    return {
        "src": str(src),
        "dest": str(dst),
        "copied_count": len(copied),
        "copied": copied,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build isolated Stage 4 workspace with guarded patches.")
    ap.add_argument("--dest", type=Path, required=True, help="New destination directory to create.")
    ap.add_argument("--src", type=Path, default=None, help="Optional source root (defaults to repo root).")
    args = ap.parse_args(argv)
    info = prepare_workspace(args.dest, src_root=args.src)
    print(f"Prepared Stage 4 workspace at {info['dest']} ({info['copied_count']} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
