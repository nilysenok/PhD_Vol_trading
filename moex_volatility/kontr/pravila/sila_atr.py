"""K53: сила `atr` блока `razryv_otkr` (только S1) — разрыв, нормированный на средний дневной диапазон.

Контракт — `KARTOCHKA_36.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K53».
Дневной бар — бары основной сессии дня (H — наибольший high, L — наименьший low, C — закрытие последнего бара; цены варианта, при `dividendy` скорректированные назад).
TR(d) = max(H − L, |H − C(d−1)|, |L − C(d−1)|); ATR(D) = среднее TR за `okno` дней D−okno … D−1 (день D не входит), делённое на C(D−1).
Разрыв g = O / C(D−1) − 1 (простой), s = |g| / ATR; покупка — g < 0 и s ≥ порога, продажа — g > 0 и s ≥ порога (порог — `porog`; при `porog_storon` его подставляет `storony.signal`).
Нет `okno` определённых TR либо ATR = 0 — сигнала нет.
"""
import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn

OPISANIE = "atr (только S1, K53; совместим с porog_storon, zapret_korotkih, ili, ves.mnozhitel, maks_signalov, cel, vyhod_vremya; прочие поля блока — ошибка загрузки): " \
           "ATR = среднее истинного диапазона дневных баров за okno дней D−okno … D−1 (день D не входит), делённое на C(D−1); s = |g| / ATR, g = O / C(D−1) − 1; сигнал при s ≥ порога стороны"


def proverit(p, r, d, v):
    """Ошибки загрузки при `sila = atr` блока r набора правил p (d — путь для сообщений)."""
    if r.sila == "atr":
        ob.obshchie(p, r, d, v, "sila = atr")


def atr(vh, d, okno):
    """ATR(D) / C(D−1) по дням ряда; NaN — нет окна."""
    hd, ld = np.maximum.reduceat(vh.h, d.nach), np.minimum.reduceat(vh.l, d.nach)
    cp = np.r_[np.nan, d.cl[:-1]]
    tr = np.maximum(hd - ld, np.maximum(np.abs(hd - cp), np.abs(ld - cp)))      # у первого дня cp = NaN — TR не определён
    with np.errstate(invalid="ignore", divide="ignore"):
        return vn.okna(tr, okno).mean(axis=1) / cp


def signal(vh, d, r):
    """(длинная, короткая) по дням: s = |g| / ATR ≥ r.porog (граница включена); ATR = 0 или NaN — сигнала нет."""
    if d.n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    a = atr(vh, d, r.okno)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0
        ok = (a > 0) & (np.abs(g) / a >= r.porog)
    return ok & (g < 0), ok & (g > 0)
