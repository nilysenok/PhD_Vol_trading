"""K58: условие `kvantil` — `razryv_otkr.ili` с `sila = kvantil`: разрыв бумаги больше q-квантиля собственных разрывов за `okno` предыдущих торговых дней.

Контракт — `KARTOCHKA_41.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K58».
g_i(D) = O / C(D−1) − 1 (разрыв блока: `razryv`; цены ряда варианта — при `dividendy` с поправкой, как у `z`). История — |g_i(d)| за d = D−`okno` … D−1 (день D не входит); любой из `okno` дней без g
(начало данных) — условие ложно. Доля p_i(D) — доля значений истории строго меньших |g_i(D)|; сторона выполнена при p_i(D) ≥ q: длинная — разрыв вниз (g < 0), q = `dlinnye`; короткая — разрыв вверх, q = `korotkie`.
Пороги сторон приходят в `porog` условия: `storony.signal_svoi_ili` подставляет в него q стороны (`ili.porog_storon` обязателен). Работает только внутри `ili`; основным условием `sila = kvantil` быть не может.
"""
import numpy as np

from . import vnutridnevnye as vn

OKNO_MAX = 1000


def razryv(vh, d):
    """g_i(D) = O / C(D−1) − 1 по дням ряда (первый день — NaN): тот же расчёт, что у условия `ili` (`ili.signal`)."""
    return vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0


def dolya(vh, d, okno):
    """p_i(D) по дням: доля значений |g| за `okno` предыдущих дней, строго меньших |g(D)|; NaN — в окне есть день без g (в том числе меньше `okno` дней истории)."""
    with np.errstate(invalid="ignore"):
        a = np.abs(razryv(vh, d))
        w = vn.okna(a, okno)
        p = (w < a[:, None]).sum(axis=1) / float(okno)
        return np.where(np.isfinite(w).all(axis=1) & np.isfinite(a), p, np.nan)


def signal(vh, d, r):
    """(длинная, короткая) по дням: p_i(D) ≥ q (q = `r.porog`), длинная — при g < 0, короткая — при g > 0 (NaN — условие ложно)."""
    with np.errstate(invalid="ignore"):
        g, p = razryv(vh, d), dolya(vh, d, r.okno)
        return (p >= r.porog) & (g < 0), (p >= r.porog) & (g > 0)
