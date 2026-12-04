"""sha256 замыкания кода пакета: свои модули и все модули `models_v2.gl3v.*`, достижимые по импортам (статический разбор AST).

Это надмножество требования «свои модули + импортируемые `lgbm_*`»: в него входят и общие модули (`common`, `t3.post`, …), через которые идут QLIKE,
М17 и R2, а также `__init__.py` пакетов-предков. Тесты в замыкание не входят. Любая правка любого файла замыкания меняет sha.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from models_v2.gl3v.lgbm_h22f import window as W

OWN = "models_v2.gl3v.lgbm_h22f"


def mod_path(name: str) -> Path | None:
    p = W.REPO.joinpath(*name.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").exists() else None


def _package_of(name: str, path: Path) -> list:
    parts = name.split(".")
    return parts if path.name == "__init__.py" else parts[:-1]


def imports_of(name: str, path: Path) -> set:
    """Имена модулей (и кандидатов-подмодулей), которые импортирует файл `path` модуля `name`."""
    out, pkg = set(), _package_of(name, path)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: len(pkg) - node.level + 1] if node.level else []
            b = ".".join(base + ([node.module] if node.module else []))
            out.add(b)
            out |= {f"{b}.{a.name}" for a in node.names}
    return out


def _ancestors(name: str) -> list:
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def closure() -> dict:
    """{имя модуля: путь} — свои модули и их транзитивные импорты внутри `models_v2.gl3v` (+ `__init__` предков)."""
    own = W.REPO / "models_v2/gl3v/lgbm_h22f"
    todo = [f"{OWN}.{p.stem}" if p.stem != "__init__" else OWN for p in sorted(own.glob("*.py"))]
    seen: dict = {}
    while todo:
        n = todo.pop()
        p = mod_path(n)
        if n in seen or p is None:
            continue
        seen[n] = p
        todo += [m for m in imports_of(n, p) if m.startswith("models_v2.gl3v")]
        todo += [a for a in _ancestors(n) if a.startswith("models_v2")]
    return seen


def files() -> list:
    return sorted({str(p.relative_to(W.REPO)) for p in closure().values()})


def code_sha() -> str:
    h = hashlib.sha256()
    for rel in files():
        h.update(rel.encode() + b"\0" + (W.REPO / rel).read_bytes() + b"\0")
    return h.hexdigest()
