"""Форматы чисел и строк таблицы отчёта (десятичная запятая)."""
from __future__ import annotations


def f4(x, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def pc(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f} %".replace(".", ",")


def sg(x: float, nd: int = 4) -> str:
    """Число со знаком (+ или −)."""
    return ("+" if x >= 0 else "−") + f4(abs(x), nd)


def yn(b) -> str:
    return "да" if b else "нет"


def row(*cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"
