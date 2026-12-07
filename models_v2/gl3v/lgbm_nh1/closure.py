"""sha256 замыкания кода пакета `lgbm_nh1` (свои модули + всё достижимое импортами): те же функции, что у `lgbm_h1g.closure`."""
from __future__ import annotations

from pathlib import Path

from models_v2.gl3v.lgbm_h1f import closure as c1f

ROOT = c1f.ROOT
HERE = Path(__file__).resolve().parent


def modules() -> list:
    return c1f.modules(entry=HERE, root=ROOT)


def code_sha(mods: list | None = None) -> str:
    return c1f.code_sha(mods if mods is not None else modules(), ROOT)
