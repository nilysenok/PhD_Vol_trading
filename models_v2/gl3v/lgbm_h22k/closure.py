"""sha256 замыкания кода пакета: свои модули и все модули `models_v2.gl3v.*` (а также `models_v2.daily`, `scripts.div_svod`, `fastbt.dividendy`), достижимые по импортам (статический разбор AST).

Разбор импортов — функции `lgbm_h22f.closure` (`mod_path`, `imports_of`, `_ancestors`); здесь только корень обхода — свой пакет. Тесты в замыкание не входят.
Правка любого файла замыкания (в том числе `t4k1.events`, `t4c5.events`, `lgbm_h22g`, `lgbm_h22c`) меняет sha.
"""
from __future__ import annotations

import hashlib

from models_v2.gl3v.lgbm_h22f import closure as C
from models_v2.gl3v.lgbm_h22k import window as W

OWN = "models_v2.gl3v.lgbm_h22k"
ROOTS = ("models_v2", "scripts", "fastbt")


def closure() -> dict:
    """{имя модуля: путь} — свои модули и их транзитивные импорты внутри проекта (+ `__init__` предков)."""
    own = W.REPO / "models_v2/gl3v/lgbm_h22k"
    todo = [f"{OWN}.{p.stem}" if p.stem != "__init__" else OWN for p in sorted(own.glob("*.py"))]
    seen: dict = {}
    while todo:
        n = todo.pop()
        p = C.mod_path(n)
        if n in seen or p is None:
            continue
        seen[n] = p
        todo += [m for m in C.imports_of(n, p) if m.split(".")[0] in ROOTS]
        todo += [a for a in C._ancestors(n) if a.split(".")[0] in ROOTS]
    return seen


def files() -> list:
    return sorted({str(p.relative_to(W.REPO)) for p in closure().values()})


def code_sha() -> str:
    h = hashlib.sha256()
    for rel in files():
        h.update(rel.encode() + b"\0" + (W.REPO / rel).read_bytes() + b"\0")
    return h.hexdigest()
