"""Форматирование: числа, диапазоны, таблица markdown."""
from __future__ import annotations

from .tabl_cfg import PREC


def num(v) -> str:
    """Число без потерь (значащих цифр PREC: значения точек сетки хранятся с шестью знаками после запятой) и без хвоста погрешности."""
    return format(v, f".{PREC}g")


def span(lo, hi) -> str:
    return num(lo) if lo == hi else f"{num(lo)}–{num(hi)}"


def md_table(head: list, rows: list) -> str:
    """Таблица markdown: заголовок, разделитель по числу столбцов, строки (все ячейки — строки)."""
    sep = "|" + "---|" * len(head)
    return "\n".join(["| " + " | ".join(head) + " |", sep] + ["| " + " | ".join(r) + " |" for r in rows])
