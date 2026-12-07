"""Помощники тестов листа ИТ-Л4 (описание модели для раздела 2.2): кэш сборки описания и копия источников во временном каталоге с подменой числа. В сеть тест не ходит, данные после 27.02.2026 не читаются."""
from __future__ import annotations

import functools
import re
import shutil
from pathlib import Path

from models_v2.gl3v.xgbtik import st40_run as RUN
from models_v2.gl3v.xgbtik.st40_src import FILES, Src

SRC = Src()
MD = "OPISANIE_2_2.md"


@functools.lru_cache(maxsize=1)
def built() -> dict:
    return RUN.build(SRC)


def text() -> str:
    return built()[MD]


def copy_src(tmp: Path) -> Src:
    """Копия восьми файлов-источников во временный каталог; ячейки и сетка — прежние (только чтение)."""
    for rel in FILES.values():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SRC.doc / rel, tmp / rel)
    return Src(doc=tmp, cells=SRC.cells, setka=SRC.setka)


def edit(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert old in s, f"в {path.name} нет {old!r}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")


def section(t: str, start: str, end: str | None) -> str:
    i = t.index(start)
    return t[i:] if end is None else t[i:t.index(end, i + 1)]


def paragraphs(block: str) -> list:
    """Абзацы без заголовков, кодовых блоков (в них нет пустых строк) и подводок, оканчивающихся двоеточием."""
    return [p for p in re.split(r"\n\n", block) if p.strip() and not p.startswith(("#", "```")) and not p.rstrip().endswith(":")]
