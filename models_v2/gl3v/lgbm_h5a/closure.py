"""sha256 замыкания кода пакета: свои модули и все модули `models_v2.*`, `scripts.*`, `fastbt.*`, достижимые по импортам (статический разбор AST, как у `lgbm_h22f.closure`).

В замыкание входят `lgbm_h22a` (слои, якоря), `lgbm_t19.calib`, `kal.pit`, `common.*`; тесты, код диагностики аналитика (подключается по пути) и файлы данных — нет.
Правка любого файла замыкания меняет sha; sha входит в отметку `--dev-equal`, в строку `VOROTA.csv` и в результат ворот.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from models_v2.gl3v.lgbm_h5a import spec

OWN = "models_v2.gl3v.lgbm_h5a"
ROOTS = ("models_v2", "scripts", "fastbt")


def mod_path(name: str) -> Path | None:
    p = spec.REPO.joinpath(*name.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").exists() else None


def imports_of(name: str, path: Path) -> set:
    """Имена модулей (и кандидатов-подмодулей), которые импортирует файл `path` модуля `name`."""
    out, parts = set(), name.split(".")
    pkg = parts if path.name == "__init__.py" else parts[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: len(pkg) - node.level + 1] if node.level else []
            b = ".".join(base + ([node.module] if node.module else []))
            out.add(b)
            out |= {f"{b}.{a.name}" for a in node.names}
    return out


def closure() -> dict:
    """{имя модуля: путь}: свои модули и их транзитивные импорты внутри проекта (+ `__init__` предков)."""
    own = spec.REPO / "models_v2/gl3v/lgbm_h5a"
    todo = [f"{OWN}.{p.stem}" if p.stem != "__init__" else OWN for p in sorted(own.glob("*.py"))]
    seen: dict = {}
    while todo:
        n = todo.pop()
        p = mod_path(n)
        if n in seen or p is None:
            continue
        seen[n] = p
        todo += [m for m in imports_of(n, p) if m.split(".")[0] in ROOTS]
        parts = n.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts)) if parts[0] in ROOTS]
    return seen


def files() -> list:
    return sorted({str(p.relative_to(spec.REPO)) for p in closure().values()})


def code_sha() -> str:
    h = hashlib.sha256()
    for rel in files():
        h.update(rel.encode() + b"\0" + (spec.REPO / rel).read_bytes() + b"\0")
    return h.hexdigest()
