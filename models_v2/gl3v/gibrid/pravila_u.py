"""Слой У (Z08, карточка К08): общий уровень — один множитель на дату для всех бумаг.

m̂(d) = 1 + n/(n + 1000)·(m − 1), m — среднее по бумагам средних rv/f известных строк бумаги (вес строки 1/(P·n бумаги), P — число бумаг с известными строками),
n — число известных строк всех бумаг; строка известна на дату d, если её `tp` ≤ d (`smes.chislo_izvestnyh`); расширяющееся окно, пересчёт каждый день.
Это слой В с одной ячейкой, в которую входят все строки (`pravila_v.mnozhiteli`, k = 1000); нет известных строк — 1.
"""
from __future__ import annotations

import numpy as np

from . import pravila_v as V

K_STYAG_U = 1000


def mnozhitel_u(ti, date, tp, rv, f, k: float = K_STYAG_U):
    """(m̂, n) на строку: множитель общего уровня на дату строки и число известных строк."""
    return V.mnozhiteli(ti, date, tp, rv, f, np.ones(len(np.asarray(rv)), int), k)
