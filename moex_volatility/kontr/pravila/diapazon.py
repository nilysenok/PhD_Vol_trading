"""K48: `razryv_otkr.sila = diapazon` (только S1) — открытие дня D за границей диапазона последних `okno` дней, сделка против выхода (возврат к вчерашнему закрытию).

Контракт — `KARTOCHKA_32.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K48». Цены — ряда варианта (при дивидендах скорректированные назад).
Hmax, Lmin — наибольший максимум и наименьший минимум баров основной сессии за дни D−`okno` … D−1 (день D в окно не входит). O(D) > Hmax — короткая, O(D) < Lmin — длинная (строго);
дополнительно |g| ≥ `porog`·σ, g = ln(O / C(D−1)), σ (ddof = 1) — по SIGMA_OKNO = 20 дневным доходностям ln(C(d) / C(d−1)), d ≤ D−1 (как у `z` с окном 20); `porog` = 0 — без условия на размер.
"""
import math

import numpy as np

from . import vnutridnevnye as vn

SIGMA_OKNO = 20
OPISANIE = {      # дополнение к описанию `razryv_otkr.sila` (подмешивается в `razryv_otkr.DOPUSTIMO`)
    "razryv_otkr.sila": "diapazon (только S1, K48): Hmax, Lmin — максимум и минимум баров за дни D−okno … D−1; O(D) > Hmax — короткая, O(D) < Lmin — длинная; дополнительно |ln(O / C(D−1))| ≥ porog·σ, "
                                 "σ (ddof = 1) по 20 дневным доходностям до D; porog = 0 — без условия на размер; совместим с maks_signalov, cel, ves; с ili, maks, stop, otn_10, otnositelno_indeksa, vnutri, "
                                 "podtverzhdenie, obem_otkr, vchera, vchera_sigma, limit, pereryv, bez_otsechki, porog_storon, filtr_dlinnyh, zapret_korotkih — ошибка загрузки",
}


def proverit(r, d, v):
    """Ошибки загрузки блока r при `sila = diapazon` (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka."""
    if r.sila != "diapazon":
        return
    v(math.isfinite(r.porog) and r.porog >= 0, f"{d}.porog: {r.porog!r} при sila = diapazon (нужно число ≥ 0)")
    pusto = (r.maks, r.stop, r.otn_10, r.otnositelno_indeksa, r.vnutri, r.podtverzhdenie, r.obem_otkr, r.vchera, r.vchera_sigma, r.ili, r.limit, r.pereryv, r.bez_otsechki, r.porog_storon, r.filtr_dlinnyh, r.zapret_korotkih)
    v(all(x is None for x in pusto), f"{d}: при sila = diapazon допустимы только okno, porog, cel, vyhod_vremya, maks_signalov (остальные поля блока не определены)")


def signal(vh, d, r):
    """(длинная, короткая) по дням ряда `d` (`vn.Dni`) для блока r с `sila = diapazon`."""
    hmax = vn.okna(np.maximum.reduceat(vh.h, d.nach), r.okno).max(axis=1) if d.n else np.zeros(0)
    lmin = vn.okna(np.minimum.reduceat(vh.l, d.nach), r.okno).min(axis=1) if d.n else np.zeros(0)
    O = vh.o[d.nach]
    with np.errstate(invalid="ignore", divide="ignore"):
        dl, kr = O < lmin, O > hmax                                  # NaN (нет окна) — сравнение ложно
        if r.porog > 0:
            razmer = np.abs(np.log(O / np.r_[np.nan, d.cl[:-1]])) >= r.porog * vn.sigma_dnej(d.cl, SIGMA_OKNO)
            dl, kr = dl & razmer, kr & razmer
    return dl, kr
