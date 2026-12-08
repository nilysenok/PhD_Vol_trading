"""Слой Лч (Z16, карточка К14): поправка на разброс ошибок итоговой цепочки с полураспадом по горизонту — Лп круга 9 (`pravila_lp.mnozhiteli_lp` → `pravila_l.mnozhiteli_l`), полураспад max(22, 3·h) известных дат: 22 / 22 / 66.

`pravila_l.mnozhiteli_l` читает полураспад из модульной константы `POLURASPAD` и параметром его не принимает, поэтому обёртка подставляет константу на время вызова и возвращает прежнюю (логика Лп не копируется).
На h1 и h5 Лч тождествен Лп (max(22, 3·h) = 22); других значений полураспада нет. Контроль — множитель по датам сдвинут на 250 дат (`sdvig`, как у Лп).
"""
from __future__ import annotations

from . import pravila_l as PL, pravila_lp as LP

POLURASPAD_MIN = 22


def poluraspad(h: int) -> int:
    """Полураспад Лч в известных датах: max(22, 3·h) (мутация (д) — 22 на всех горизонтах)."""
    return max(POLURASPAD_MIN, 3 * h)


def mnozhiteli_lch(date, tp, rv, f, h: int, sdvig: int = 0) -> dict:
    """Множитель Лч на ошибках ln(rv/f) итоговой цепочки; ключи как у `pravila_l.mnozhiteli_l`."""
    staryj = PL.POLURASPAD
    PL.POLURASPAD = poluraspad(h)
    try:
        return LP.mnozhiteli_lp(date, tp, rv, f, sdvig)
    finally:
        PL.POLURASPAD = staryj
