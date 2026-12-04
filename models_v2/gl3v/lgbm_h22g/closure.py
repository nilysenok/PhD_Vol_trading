"""sha256 замыкания кода пакета: свои модули и все модули `models_v2.gl3v.*`, достижимые по импортам (статический разбор AST) — в том числе
`lgbm_h22a`, `lgbm_h22c`, `lgbm_h22f` и общие модули (`common`, …). Тесты в замыкание не входят. Правка любого файла замыкания меняет sha.
Разбор импортов — функции `lgbm_h22f.closure` (`mod_path`, `imports_of`); здесь только корень обхода — свой пакет.
"""
from __future__ import annotations

import hashlib

from models_v2.gl3v.lgbm_h22f import closure as C
from models_v2.gl3v.lgbm_h22g import window as W

OWN = "models_v2.gl3v.lgbm_h22g"


def closure() -> dict:
    """{имя модуля: путь} — свои модули и их транзитивные импорты внутри `models_v2.gl3v` (+ `__init__` предков)."""
    own = W.REPO / "models_v2/gl3v/lgbm_h22g"
    todo = [f"{OWN}.{p.stem}" if p.stem != "__init__" else OWN for p in sorted(own.glob("*.py"))]
    seen: dict = {}
    while todo:
        n = todo.pop()
        p = _mod_path(n)
        if n in seen or p is None:
            continue
        seen[n] = p
        todo += [m for m in C.imports_of(n, p) if m.startswith("models_v2.gl3v")]
        todo += [a for a in C._ancestors(n) if a.startswith("models_v2")]
    return seen


def _mod_path(name: str):
    p = W.REPO.joinpath(*name.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").exists() else None


def files() -> list:
    return sorted({str(p.relative_to(W.REPO)) for p in closure().values()})


def code_sha() -> str:
    h = hashlib.sha256()
    for rel in files():
        h.update(rel.encode() + b"\0" + (W.REPO / rel).read_bytes() + b"\0")
    return h.hexdigest()
