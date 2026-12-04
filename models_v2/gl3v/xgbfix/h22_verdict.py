"""Лист H22: вердикт по правилам PRAVILA.md §2 (записаны до счёта 04.12.2026). Модель при любом исходе не меняется.

Условия (границы включительно): П1 — М17 full ≤ 1,100; П2 — все 17 значений «без бумаги» ≤ 1,100; П4 — доля бутстрап-выборок (даты, блок 44) с М17* ≥ 1,100 не больше 10 %;
П5 — каждое из трёх зёрен ≤ 1,100. Формулировки — слова правила; вердикт выводится функцией, не вписывается.
"""
from __future__ import annotations

from .h22_boot import MAX_SHARE
from .h22_core import GOAL

STABLE = "цель достигнута устойчиво"
POINT = "цель достигнута в точке, запас неустойчив"
NOT = "цель не достигнута"


def conditions(m17_full: float, loto_max: float, share: float, seeds: list) -> dict:
    """Четыре условия: словарь id -> (выполнено, значение, порог, формулировка)."""
    return {
        "П1": (m17_full <= GOAL, m17_full, GOAL, "М17 full ≤ 1,100"),
        "П2": (loto_max <= GOAL, loto_max, GOAL, "все 17 значений «без бумаги» ≤ 1,100 (наибольшее)"),
        "П4": (share <= MAX_SHARE, share, MAX_SHARE, "доля бутстрап-выборок с М17* ≥ 1,100 ≤ 10 %"),
        "П5": (max(seeds) <= GOAL, max(seeds), GOAL, "каждое зерно ≤ 1,100 (наибольшее)"),
    }


def verdict(cond: dict) -> tuple:
    """(формулировка, список невыполненных условий) по правилам листа."""
    bad = [k for k in ("П2", "П4", "П5") if not cond[k][0]]
    if not cond["П1"][0]:
        return NOT, ["П1"] + bad
    return (STABLE, []) if not bad else (POINT, bad)
