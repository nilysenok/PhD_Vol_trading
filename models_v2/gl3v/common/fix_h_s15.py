"""Р14-R14: простая / рекомендованная HAR-J h5 `UPR11.HJ5.S1` вместо `UPR11.HJ5.C1` (толкование (141), Ж-329); надстройка над `fix_h_r4`, образец — `fix_h_s13`.

Версия S1 и её ряды (`data/regen/gl3v/UPR11/UPR11.HJ5.S1.{dev,full}.parquet`, `files_by_window` — по файлу на окно, класс № 223 (а)), мера сложности и вердикт проверки — в `fix_h_s14`
(`CELLS`, `complexity`, `verify`; числа — `UPR11/decisions_HJ5.json` и ряды, ворота full — `UPR11/S1_FULL.md`). Здесь — только роли: `FIX/FIX_R14_SPEC.csv` (наложение на `FIX_R4_SPEC.csv`):
S1 — «простая», рекомендованная; C1 — отдельная строка «минимальная, коэффициенты фиксированы» (не рекомендованная). Точные версии HAR-J и h1 (`UPR11.HJ1.R9`) не меняются.
"""
from __future__ import annotations

from pathlib import Path

from . import fix_h_s12 as S12
from . import fix_h_src as S

SPEC14 = "FIX/FIX_R14_SPEC.csv"


def overlay(rows: list, docs: Path) -> list:
    """Наложение `FIX_R14_SPEC.csv`: `patch` меняет роль и рекомендацию найденной строки, `new` добавляет версию; нет файла — без изменений."""
    return S12.apply_overlay(rows, Path(docs) / SPEC14, "R14 (141)")


def merge(docs: Path | None = None) -> int:
    """`--merge`: наложение записывается в `FIX_R4_SPEC.csv`, файл наложения удаляется. Делает дирижёр после архива спецификации R13."""
    return S12.merge_overlay(Path(docs) if docs else S.DOCS, SPEC14, overlay)


if __name__ == "__main__":
    import sys

    sys.exit(merge() if sys.argv[1:] == ["--merge"] else (print(__doc__) or 2))
