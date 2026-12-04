"""sha256 замыкания кода пакета: свои модули и все модули `models_v2.*`, `scripts.*`, `fastbt.*`, достижимые по импортам (статический разбор AST; разбор — функции `lgbm_h22f.closure`).

В замыкание входят `lgbm_h22g`, `lgbm_h22k`, `lgbm_h22c`, `lgbm_h22a`, `lgbm_h22f` и общие модули; тесты — нет. Правка любого файла замыкания меняет sha. Файл календаря `kalendar_pit.csv` в sha кода не входит:
его sha256 записан в `window.CAL_PIT_SHA` (часть замыкания) и проверяется до чтения строк.
"""
from __future__ import annotations

import hashlib

from models_v2.gl3v.lgbm_h22f import closure as C
from models_v2.gl3v.lgbm_h22m import window as W

OWN = "models_v2.gl3v.lgbm_h22m"
ROOTS = ("models_v2", "scripts", "fastbt")


def closure() -> dict:
    """{имя модуля: путь} — свои модули и их транзитивные импорты внутри проекта (+ `__init__` предков)."""
    own = W.REPO / "models_v2/gl3v/lgbm_h22m"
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
