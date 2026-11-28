"""Версия кода запуска для журнала `zapusk` (Р4-COV, п. 4): пара «коммит + sha замыкания кода команды».

Поле `git_rev` новых строк — `<HEAD>+<sha256 замыкания, 16 знаков>`; формат файла и шапка не менялись, старые строки (40 знаков коммита) остаются как есть.
Замыкание — файл команды (`-m пакет.модуль` или `скрипт.py`) и всё, что он импортирует внутри репозитория (`models_v2`, `scripts`, `tests`),
вместе с `__init__.py` пакетов. Хэш — по именам и содержимому файлов. Команда без файла кода — суффикс `нет-замыкания`.
Ссылки на модули, которых в репозитории нет (внешние пакеты), в замыкание не входят.
"""

from __future__ import annotations

import ast
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INSIDE = ("models_v2", "scripts", "tests")
NONE = "нет-замыкания"


def _git(*a: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()


def _resolve(dotted: str, root: Path) -> list:
    """Файлы модуля (сам модуль или пакет) и `__init__.py` всех родительских пакетов внутри репозитория."""
    parts = dotted.split(".")
    if not parts or parts[0] not in INSIDE:
        return []
    out = [root.joinpath(*parts[:i], "__init__.py") for i in range(1, len(parts))]
    mod = root.joinpath(*parts)
    out.append(mod.with_suffix(".py") if mod.with_suffix(".py").is_file() else mod / "__init__.py")
    return [p for p in out if p.is_file()]


def _imports(f: Path, root: Path) -> list:
    pkg = f.relative_to(root).parent.parts
    out = []
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except SyntaxError:  # файл с ошибкой синтаксиса остаётся в замыкании (sha по содержимому), импорты из него не читаются; команда упадёт сама
        return []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out += _resolve(a.name, root)
        elif isinstance(n, ast.ImportFrom):
            base = ".".join(pkg[: len(pkg) - n.level + 1]) if n.level else ""
            mod = ".".join(x for x in (base, n.module or "") if x)
            out += _resolve(mod, root) + [p for a in n.names for p in _resolve(f"{mod}.{a.name}", root)]
    return out


def entry(cmd: list, root: Path = ROOT) -> Path | None:
    """Файл кода команды: после `-m` или первый аргумент `*.py`."""
    if "-m" in cmd and cmd.index("-m") + 1 < len(cmd):
        got = _resolve(cmd[cmd.index("-m") + 1], root)
        return got[-1] if got else None
    for a in cmd:
        if a.endswith(".py") and (root / a).is_file():
            return (root / a).resolve()
    return None


def closure_files(cmd: list, root: Path = ROOT) -> list:
    e = entry(cmd, root)
    seen, todo = set(), [e] if e else []
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += [p for p in _imports(f, root) if p not in seen]
    return sorted(seen)


def closure_sha(cmd: list, root: Path = ROOT) -> str:
    fs = closure_files(cmd, root)
    if not fs:
        return NONE
    h = hashlib.sha256()
    for f in fs:
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def git_rev(cmd: list, root: Path = ROOT) -> str:
    return f"{_git('rev-parse', 'HEAD', root=root)}+{closure_sha(cmd, root)}"
