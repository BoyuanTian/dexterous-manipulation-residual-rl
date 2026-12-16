"""Paths and run metadata shared by the standalone entry points."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
PROTOCOL = CONFIGS / "coin_residual_protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    study = read(PROTOCOL)
    if read(ROOT / study["domain_file"]) != study["domain"]:
        raise ValueError("The training domain differs from the study protocol.")
    return study


def run_metadata():
    """Check dependencies and hand assets before creating any experiment directories."""
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "numpy", "scipy", "mujoco", "robosuite")}
    from dexcasa.models.wuji_hand import WUJI_RIGHT_XML

    if not WUJI_RIGHT_XML.is_file():
        raise FileNotFoundError("Set WUJI_DESCRIPTION_DIR to the pinned Wuji checkout.")
    sources = [path for folder in ("dexcasa", "scripts") for path in (ROOT / folder).rglob("*.py")]
    sources.extend(CONFIGS.glob("*.json"))
    return {
        "python": platform.python_version(),
        "versions": versions,
        "wuji_xml_sha256": digest(WUJI_RIGHT_XML),
        "environment": {k: os.environ.get(k) for k in
                        ("NUMBA_DISABLE_JIT", "MUJOCO_GL", "PYOPENGL_PLATFORM", "OMP_NUM_THREADS",
                         "OPENBLAS_NUM_THREADS", "LP_NUM_THREADS")},
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(sources)},
    }
