"""K39: поле `ves` набора правил — размер сделки бумаги в `mnozhitel` раз больше обычного рукава 1/17.

Контракт — `KARTOCHKA_26.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K39».
Умножаются бары бумаги до расчёта показателей: позиция (экспозиция), доход и комиссия; столбцы «доход» и «комиссия» массива сделок — тоже
(средняя сделка в таблицах — в единицах умноженного результата). Дальше всё считают общие функции (`pokazateli`, срезы, «без лучших дней», ворота).
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import ves_na_den as vnd, ves_po_sigme as vsg, ves_po_sile as vps, ves_posle as vpo, ves_storon as vst, ves_tormoz as vtz

RUKAVOV = 17            # число бумаг: в любой день сумма позиций не больше 100 % капитала


@dataclass(frozen=True)
class Ves:
    mnozhitel: float = 1.0                       # K49: по умолчанию 1 (допустимо только вместе с po_sile)
    po_sile: Optional[vps.PoSile] = None         # K49: null | {maks | stupen} — размер по силе сигнала (`ves_po_sile.py`; в хэш при null не входит)
    storony: Optional[vst.Storony] = None        # K51: null | {dlinnye, korotkie} — размер по стороне сделки (`ves_storon.py`; в хэш при null не входит)
    na_den: Optional[vnd.NaDen] = None           # K56: null | {byudzhet, predel} — бюджет дня: вес сделки = min(predel, byudzhet / n) (`ves_na_den.py`; в хэш при null не входит)
    posle: Optional[vpo.Posle] = None            # K56: null | {ishod, dnej, koef} — вес после исхода прошлых торговых дней (`ves_posle.py`; в хэш при null не входит)
    po_sigme: Optional[vsg.PoSigme] = None       # K57: null | {okno, znak, predel} — множитель размера по σ бумаги относительно медианы по составу (`ves_po_sigme.py`; в хэш при null не входит)
    tormoz: Optional[vtz.Tormoz] = None          # K59: null | {prosadka, koef} — вес сделок дня × koef при просадке ряда стратегии на закрытие D−1 не меньше prosadka (`ves_tormoz.py`; в хэш при null не входит)


DOPUSTIMO = {
    "ves.mnozhitel": "число > 1 (K39; только при `razryv_otkr.maks_signalov` или `impuls.maks_signalov`, K41: либо `maks_pozicij` дневного варианта; K50: либо `razryv_otkr.maks_signalov_storony` n — тогда mnozhitel · 2n ≤ 17; mnozhitel · maks_signalov (maks_pozicij) ≤ 17) — дневной результат и экспозиция бумаги "
                     "(позиция, доход, комиссия, столбцы дохода и комиссии сделок) умножаются на mnozhitel до расчёта показателей; K49: при ves.po_sile ключ можно опустить (1) — размер только по силе сигнала",
    **vps.DOPUSTIMO, **vst.DOPUSTIMO, **vnd.DOPUSTIMO, **vpo.DOPUSTIMO, **vsg.DOPUSTIMO, **vtz.DOPUSTIMO,      # K56: + na_den, posle; K57: + po_sigme; K59: + tormoz
}


def maks_signalov(p):
    """`maks_signalov` блока набора правил (`razryv_otkr` либо `impuls`); у дневного варианта (без блоков, K41) — его `maks_pozicij`; None — поля нет.
    K50: у `razryv_otkr.maks_signalov_storony` n — 2n (в день могут идти n покупок и n продаж): условие загрузки `mnozhitel · 2n ≤ 17`."""
    for b in (p.razryv_otkr, p.impuls, p.polosa_chas, p.polosa_den):          # K54b: + блоки `polosa_chas`, `polosa_den` (поля `maks_signalov_storony` у них нет)
        if b is not None:
            n = getattr(b, "maks_signalov_storony", None)
            return b.maks_signalov if n is None else 2 * n
    return p.maks_pozicij


def proverit(p, imya, v):
    """Ошибки загрузки `ves` (контракт 26). v(условие, сообщение) бросает VariantOshibka. p.ves = null — ничего не проверяется."""
    r = p.ves
    if r is None:
        return
    d, m = f"{imya}.ves", maks_signalov(p)
    if r.tormoz is not None:                                       # K59: тормоз по просадке — свои проверки (`ves_tormoz.py`); вместе с `posle`, `po_sigme` — ещё и их проверки ниже
        vtz.proverit(p, imya, v, m, RUKAVOV)
        if r.po_sigme is None and r.posle is None:
            return
    if r.po_sigme is not None:                                    # K57: множитель по σ бумаги — свои проверки (`ves_po_sigme.py`); вместе с `posle` — ещё и проверки `posle` ниже
        vsg.proverit(p, imya, v, m, RUKAVOV)
        if r.posle is None:
            return
    if r.na_den is not None:                                       # K56: бюджет дня — свои проверки (`ves_na_den.py`)
        return vnd.proverit(p, imya, v)
    if r.posle is not None:                                        # K56: вес после исхода — свои проверки (`ves_posle.py`)
        return vpo.proverit(p, imya, v, m, RUKAVOV)
    if r.storony is not None:                                      # K51: размер по стороне сделки — свои проверки (`ves_storon.py`)
        return vst.proverit(p, imya, v, m, RUKAVOV)
    if r.po_sile is not None:                                      # K49: размер по силе сигнала — свои проверки (`ves_po_sile.py`)
        return vps.proverit(p, imya, v, m, RUKAVOV)
    v(math.isfinite(r.mnozhitel) and r.mnozhitel > 1, f"{d}.mnozhitel: {r.mnozhitel!r} (нужно число > 1)")
    v(m is not None, f"{d}: нужен razryv_otkr.maks_signalov, impuls.maks_signalov или maks_pozicij (дневной вариант)")
    v(m is None or r.mnozhitel * m <= RUKAVOV * (1 + 1e-12),
      f"{d}.mnozhitel: {r.mnozhitel!r} · maks_signalov / maks_pozicij {m} ={r.mnozhitel * (m or 0):g} >{RUKAVOV} (сумма позиций больше 100 % капитала)")


def umnozhit(x, p):
    """(pos, gro, kom, sdel) блока набора правил p — каждый {e: {тикер: …}} (sdel — списки массивов сделок (k, 4)) — с множителем `ves`; p.ves = null — те же объекты."""
    if p.ves is None:
        return x
    m = p.ves.mnozhitel
    pos, gro, kom, sdel = x
    def sd(a):
        return a * np.array([1.0, 1.0, m, m]) if len(a) else a
    return (*({e: {t: m * a for t, a in d.items()} for e, d in y.items()} for y in (pos, gro, kom)),
            {e: {t: [sd(a) for a in s] for t, s in d.items()} for e, d in sdel.items()})
