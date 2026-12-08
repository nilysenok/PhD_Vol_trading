"""Помощники тестов листа ЗК-Л3: кэш сборки приложения; копия источников приложения и описания во временном каталоге (для мутантов — подмена числа или файла). В сеть тест не ходит,
данные после 27.02.2026 не читаются."""
from __future__ import annotations

import functools
import shutil
from pathlib import Path

from models_v2.gl3v.xgbtik import st40_src as S40, st44_run as RUN
from models_v2.gl3v.xgbtik.st44_src import FILES, Doc

DOC = Doc()
MD = "PRILOZHENIE.md"


@functools.lru_cache(maxsize=1)
def built() -> dict:
    return RUN.build(DOC)


def text() -> str:
    return built()[MD]


def copy_doc(tmp: Path) -> Doc:
    """Копия источников приложения и описания: каталог `tmp/tik` (документы пакета) и `tmp/ZHURNAL.md` (журнал рядом, как в репозитории)."""
    root = tmp / "tik"
    for rel in list(FILES.values()) + list(S40.FILES.values()):
        dest = (root / rel).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy((DOC.doc / rel).resolve(), dest)
    return Doc(doc=root)


def edit(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert old in s, f"в {path.name} нет {old!r}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")
