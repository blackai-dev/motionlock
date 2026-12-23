"""License guard for the experimental GEM-X / SOMA-X single-person path.

Pure static checks (no GPU, no weights). Everything under smpl_3d/gemx/ (recursive,
code + config + scripts) must never reference the non-commercial Human-Art detector
or SMPL-family model loaders / files.

Rationale for each ban lives in docs/GEMX_LICENSE_AUDIT.md - do not repeat the
banned tokens in comments under smpl_3d/gemx/ (this test would flag them).
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT_EXT = {".py", ".yaml", ".yml", ".json", ".sh", ".toml", ".cfg", ".ini", ".txt", ".md", ".ipynb"}
WEIGHT_EXT = {".onnx", ".pt", ".pth", ".ckpt", ".npz", ".pkl", ".safetensors", ".bin", ".usda", ".usd", ".obj"}

BANNED = [
    (re.compile(r"yolox_humanart|human[-_ ]?art", re.I), "Human-Art detector/data is non-commercial (NVIDIA cannot clear)"),
    (re.compile(r"^\s*(import|from)\s+[\w\s,.]*\bsmplx?\b", re.M), "SMPL/SMPL-X python loader is forbidden"),
    (re.compile(r"""import_module\(\s*['"]smplx?['"]""", re.I), "dynamic SMPL import is forbidden"),
    (re.compile(r"SMPL[XH]?_(NEUTRAL|MALE|FEMALE)|basicmodel_(m|f|neutral)|MANO_(LEFT|RIGHT)", re.I), "SMPL/MANO model files are forbidden"),
]


def _files():
    return sorted(p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def test_sources_found():
    assert any(p.suffix == ".py" and p.name != Path(__file__).name for p in _files())


def test_no_banned_references():
    hits = []
    for path in _files():
        if path.name == Path(__file__).name or path.suffix.lower() not in TEXT_EXT:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for rx, why in BANNED:
            if rx.search(text):
                hits.append(f"{path.relative_to(HERE)}: {why}")
    assert not hits, "\n".join(hits)


def test_no_weight_or_asset_files_in_tree():
    bad = [str(p.relative_to(HERE)) for p in _files() if p.suffix.lower() in WEIGHT_EXT]
    assert not bad, bad


def test_guard_regexes_catch_bypasses():
    samples = [
        "import os, smplx",
        "from smplx import SMPLX",
        "importlib.import_module('smplx')",
        "SMPLX_FEMALE.npz",
        "basicmodel_m_lbs.pkl",
        "yolox_humanart.onnx",
    ]
    for s in samples:
        assert any(rx.search(s) for rx, _ in BANNED), s
    assert not any(rx.search("import numpy as np") for rx, _ in BANNED)
