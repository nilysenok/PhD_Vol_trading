"""K42: сила `polosa_doh` блока `razryv_otkr` — полоса Боллинджера по ряду дневных доходностей.

Контракт — `KARTOCHKA_28.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K42».
r(d) = C(d) / C(d−1) − 1 (цены варианта, при `dividendy` — скорректированные); для дня D: m и σ (ddof = 1) по `okno` значениям r(D−okno) … r(D−1) (день D в окно не входит).
Разрыв g = O(D) / C(D−1) − 1 (простой, не логарифм). Нет `okno` определённых значений либо нулевой размах окна — NaN (сигнала нет, как у K28).
"""
import numpy as np

from . import vnutridnevnye as vn


def polosa(cl, okno):
    """(m, σ) по каждому дню: окно — доходности дней D−okno … D−1 (`vnutridnevnye.okna`: строка k — r[k−okno:k])."""
    w = vn.okna(np.r_[np.nan, cl[1:] / cl[:-1] - 1.0], okno)
    return w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))


def storony(g, m, s, porog):
    """(длинная, короткая): g < m − porog·σ — покупка; g > m + porog·σ — продажа (строго; NaN — сигнала нет)."""
    return g < m - porog * s, g > m + porog * s
