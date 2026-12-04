"""sha256 замыкания кода пакета `lgbm_h1g`: те же функции, что у `lgbm_h1f.closure`, точка входа — каталог этого пакета.

В замыкание входят свои модули и всё достижимое статическим разбором импортов (`lgbm_h1f`, `lgbm_h1a`, `lgbm_h1b`, `lgbm_itog`, закрытые `t3*`, `common`, …).
Правка любого из них меняет sha; sha входит в отметку `--dev-equal` и в строку `VOROTA.csv`.
"""
from __future__ import annotations

from pathlib import Path

from models_v2.gl3v.lgbm_h1f import closure as c1f

ROOT = c1f.ROOT
HERE = Path(__file__).resolve().parent


def modules() -> list:
    return c1f.modules(entry=HERE, root=ROOT)


def code_sha(mods: list | None = None) -> str:
    return c1f.code_sha(mods if mods is not None else modules(), ROOT)
