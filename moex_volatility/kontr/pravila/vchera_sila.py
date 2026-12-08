"""K46: `razryv_otkr.sila = vchera_z` (S1) и `vchera_polosa` (S2) — сигнал по вчерашнему дню D−1, сделка против вчерашнего движения в день D.

Контракт — `KARTOCHKA_30.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K46». Цены — ряда варианта (при дивидендах скорректированные назад, как у `sila = z`).
`vchera_z`: r(d) = C(d) / C(d−1) − 1, σ (ddof = 1) по `okno` значениям r(D−1−okno) … r(D−2) (r(D−1) в окно не входит); r(D−1) < −k·σ — длинная, > k·σ — короткая.
`vchera_polosa`: SMA и σ (ddof = 1) по `okno` закрытиям C(D−1−okno) … C(D−2); C(D−1) ниже SMA − k·σ — длинная, выше SMA + k·σ — короткая, при C(D−2) внутри той же полосы [SMA − k·σ, SMA + k·σ].
Нулевой размах окна — σ нет, сигнала нет. Всё известно до открытия дня D.
"""
import numpy as np

from . import vnutridnevnye as vn

SILY = ("vchera_z", "vchera_polosa")
OPISANIE = {      # дополнение к описанию `razryv_otkr.sila` (подмешивается в `razryv_otkr.DOPUSTIMO`)
    "razryv_otkr.sila": "vchera_z (только S1, K46): r(d) = C(d) / C(d−1) − 1, σ (ddof = 1) по okno значениям r(D−1−okno)…r(D−2); r(D−1) < −porog·σ — длинная, r(D−1) > porog·σ — короткая | "
                               "vchera_polosa (только S2, K46): SMA и σ (ddof = 1) по okno закрытиям C(D−1−okno)…C(D−2); C(D−1) < SMA − porog·σ при C(D−2) внутри полосы — длинная, зеркально — короткая; "
                               "вход — как у разрыва на открытии, цель cel — доля вчерашнего движения от C(D−1), открытие за целью — сделки нет",
}


def proverit(r, d, v):
    """Ошибки загрузки блока r при `sila` из `SILY` (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka."""
    if r.sila not in SILY:
        return
    v(r.maks is None and r.stop is None and r.otn_10 is None and r.otnositelno_indeksa is None and r.vnutri is None and r.podtverzhdenie is None,
      f"{d}: при sila = {r.sila} maks, stop, otn_10, otnositelno_indeksa, vnutri, podtverzhdenie не определены")
    v(r.vchera is None and r.vchera_sigma is None and r.obem_otkr is None and r.ili is None, f"{d}: при sila = {r.sila} vchera, vchera_sigma, obem_otkr, ili не определены")


def okno_vcherashnee(x, okno):
    """Строка k — x[k−1−okno : k−1] (день k−1 и день k в окно не входят); k < okno + 1 — NaN."""
    w = vn.okna(x, okno)
    return np.r_[np.full((1, okno), np.nan), w[:-1]]


def signal(d, r):
    """(длинная, короткая) по дням ряда `d` (`vn.Dni`) для блока r с `sila` из `SILY`."""
    cl = d.cl
    c1, c2 = np.r_[np.nan, cl[:-1]][:len(cl)], np.r_[np.nan, np.nan, cl[:-2]][:len(cl)]
    with np.errstate(invalid="ignore", divide="ignore"):
        if r.sila == "vchera_z":
            w = okno_vcherashnee(np.r_[np.nan, cl[1:] / cl[:-1] - 1.0], r.okno)
            s = np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))
            rr = c1 / c2 - 1.0
            return rr < -r.porog * s, rr > r.porog * s
        w = okno_vcherashnee(cl, r.okno)
        sma, s = w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))
        niz, verh = sma - r.porog * s, sma + r.porog * s
        vnutri = (c2 >= niz) & (c2 <= verh)
        return (c1 < niz) & vnutri, (c1 > verh) & vnutri


def uroven(vh, d, k, s, cel):
    """Цель дня k для стороны s: U = C(D−1) + cel·(C(D−2) − C(D−1)); (годится, U). Открытие дня D уже за целью (длинная — O ≥ U, короткая — O ≤ U) — сделки нет; cel = None — цели нет."""
    if cel is None:
        return True, None
    u = d.cl[k - 1] + cel * (d.cl[k - 2] - d.cl[k - 1])
    return s * (vh.o[d.nach[k]] - u) < 0, u
