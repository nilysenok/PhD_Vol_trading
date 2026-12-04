"""sha256 замыкания кода пакета: свои модули + все модули `models_v2.*`, достижимые статическим разбором импортов (AST).

Шире требования задания («свои + `lgbm_*`»): в замыкание входят и закрытые модули обучения (`t3.*`, `t3c5.fit`, `t3c10.fit`, `common.*`),
чтобы правка любого из них меняла sha. Файлы тестов и данные в замыкание не входят. Импорт внутри функции учитывается так же, как верхний.
Хэш: sha256 по отсортированным путям от корня репозитория: путь, нуль-байт, sha256 содержимого файла.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def _file_of(name: str, root: Path) -> Path | None:
    p = root / Path(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").is_file() else None


def _package(path: Path, root: Path) -> list:
    parts = list(path.relative_to(root).with_suffix("").parts)
    return parts[:-1]  # пакет файла: и для `mod.py`, и для `pkg/__init__.py` — каталог файла


def imports(path: Path, root: Path = ROOT) -> set:
    """Имена модулей `models_v2.*`, которые импортирует файл (с подмодулями из `from a import b`)."""
    pkg, out = _package(path, root), set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = ".".join((pkg[:len(pkg) - node.level + 1] if node.level else []) + ([node.module] if node.module else []))
            out |= {base} | {f"{base}.{a.name}" for a in node.names}
    return {n for n in out if n.split(".")[0] == "models_v2"}


def _with_parents(f: Path, root: Path) -> set:
    """Файл и `__init__.py` всех его пакетов (выполняются при импорте)."""
    got, d = {f}, f.parent
    while d != root and (d / "__init__.py").is_file():
        got.add(d / "__init__.py")
        d = d.parent
    return got


def modules(entry: Path = HERE, root: Path = ROOT) -> list:
    """Отсортированные пути замыкания (от корня): все `.py` каталога `entry` и всё достижимое импортами."""
    todo = sorted(p for p in Path(entry).glob("*.py"))
    seen: set = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen |= _with_parents(f, root)
        for n in imports(f, root):
            g = _file_of(n, root)
            if g is not None and g not in seen:
                todo.append(g)
    return sorted(seen)


def code_sha(mods: list | None = None, root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for p in (mods if mods is not None else modules(root=root)):
        h.update(f"{p.relative_to(root)}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()
