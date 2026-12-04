"""Версия проекта — из `svodka/VYBOR.csv` (картина А: одна спецификация на все горизонты) или явно (`--stupen` и `--forma`); руками в генератор не вписывается."""
from __future__ import annotations

import csv
from pathlib import Path

from .consts import HORIZONS
from .tabl_cfg import KARTINA, VYBOR


def read_version(path: Path = VYBOR, kartina: str = KARTINA, horizons=HORIZONS) -> tuple:
    """(ступень, форма) картины `kartina`; нет горизонта или версии по горизонтам разные — ValueError."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if r["kartina"] == kartina]
    got = {int(r["h"]): (r["stupen"], r["forma"]) for r in rows}
    if set(got) != set(horizons):
        raise ValueError(f"{path.name}: у картины {kartina} горизонты {sorted(got)}, нужны {list(horizons)}")
    if len(set(got.values())) != 1:
        raise ValueError(f"{path.name}: картина {kartina} — разные версии по горизонтам: {got}; проект — для одной версии, задайте --stupen и --forma")
    return next(iter(got.values()))


def resolve(stupen, forma, path: Path = VYBOR) -> tuple:
    """(ступень, форма, явно): обе заданы — явная версия; ни одной — из VYBOR.csv; одна — ошибка."""
    if (stupen is None) != (forma is None):
        raise ValueError("--stupen и --forma задаются вместе")
    if stupen is not None:
        return stupen, forma, True
    s, f = read_version(path)
    return s, f, False
