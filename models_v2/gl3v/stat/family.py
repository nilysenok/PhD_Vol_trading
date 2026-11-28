"""Семейства сравнений, Холм и статусы (Ж-314, (45)). Холм — одно определение: `common.stats.holm`; здесь — только m как объявленное число гипотез семейства."""
from __future__ import annotations

import numpy as np

from ..common import stats

ALPHA = 0.05
FAMILIES = {"main": 9, "extended": 9, "h1x": 3}  # основное (гибрид × HAR-J, XGB, LGB × 3 h), расширенное (GJR, LSTM, GRU × 3 h), H1.1–H1.3


def holm_family(p: list, family: str) -> np.ndarray:
    """Скорректированные p семейства: m = объявленное число гипотез (не число строк таблицы); строк больше m — ошибка."""
    m = FAMILIES[family]
    if len(p) > m:
        raise ValueError(f"в семействе {family} объявлено {m} гипотез, передано {len(p)}")
    return stats.holm(np.asarray(p, dtype=float), m)


def status(p_holm: float, p_boot: float) -> str:
    """«подтверждена» — оба p < 0,05; «частично» — один; иначе «не подтверждена» (NaN — условие не выполнено)."""
    k = int(p_holm < ALPHA) + int(p_boot < ALPHA)
    return ("не подтверждена", "частично", "подтверждена")[k]
