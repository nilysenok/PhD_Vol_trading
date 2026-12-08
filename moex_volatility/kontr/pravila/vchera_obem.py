"""K59: поле `razryv_otkr.vchera_obem` — отбор сделок по вчерашнему дневному объёму бумаги.

Контракт — `KARTOCHKA_42.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K59».
V(D−1) — дневной объём бумаги (сумма объёмов баров основной сессии) предыдущего дня бумаги; M — медиана дневных объёмов за `okno` дней D−1−`okno` … D−2 (день D−1 в медиану не входит, день D не используется).
ρ = V(D−1) / M (M = 0, нехватка дней или объём не определён — сделки нет). `maks`: сделка при ρ ≤ q; `min`: при ρ ≥ q. Известно до открытия дня D.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import obshchee_k53 as ob53, vnutridnevnye as vn

DOPUSTIMO = {
    "razryv_otkr.vchera_obem.okno": "целое 5..250 (K59; блок vchera_obem — okno и ровно одно из maks, min; при sila = z | polosa_doh | atr | z_mad | polosa_mad; совместимо с porog_storon, zapret_korotkih, ili, zapas_do_celi, maks_signalov, "
                                    "ves.mnozhitel, ves.posle, ves.tormoz, otrasl_odin; прочие необязательные поля блока — ошибка загрузки) — число дней, по которым берётся медиана дневных объёмов: D−1−okno … D−2 (день D−1 не входит)",
    "razryv_otkr.vchera_obem.maks": "число > 0 или null (K59; ровно одно из maks, min) — сделка разрешена при V(D−1) / M ≤ maks; V — дневной объём бумаги вчера (основная сессия), M — медиана дневных объёмов за okno дней до вчерашнего; M = 0 или нехватка — сделки нет; отбор после maks_signalov и zapas_do_celi",
    "razryv_otkr.vchera_obem.min": "число > 0 или null (K59; ровно одно из maks, min) — сделка разрешена при V(D−1) / M ≥ min",
}


@dataclass(frozen=True)
class VcheraObem:
    okno: int               # без умолчания: пропущенный ключ — ошибка загрузки
    maks: Optional[float] = None
    min: Optional[float] = None


def proverit(p, r, d, v):
    """Ошибки загрузки `vchera_obem` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.vchera_obem
    if o is None:
        return
    v(not isinstance(o.okno, bool) and 5 <= o.okno <= 250, f"{d}.vchera_obem.okno: {o.okno!r} вне 5..250")
    v((o.maks is None) != (o.min is None), f"{d}.vchera_obem: ровно одно из maks, min")
    q = o.maks if o.maks is not None else o.min
    v(q is not None and not isinstance(q, bool) and math.isfinite(q) and q > 0, f"{d}.vchera_obem: порог {q!r} (нужно число > 0)")
    ob53.obshchie(p, r, d, v, "vchera_obem")


def dnevnoj_obem(vh, d):
    """Дневной объём бумаги по дням ряда: сумма объёмов баров дня (NaN — объём бара не определён)."""
    return np.add.reduceat(np.asarray(vh.v, dtype=float), d.nach) if d.n else np.zeros(0)


def otnoshenie(vh, d, okno):
    """ρ(D) = V(D−1) / M(D) по дням ряда; M — медиана дневных объёмов за дни D−1−okno … D−2; NaN — нет `okno` дней до вчерашнего, объём не определён либо M = 0."""
    vd = dnevnoj_obem(vh, d)
    if not len(vd):
        return np.zeros(0)
    vchera = np.r_[np.nan, vd[:-1]]
    with np.errstate(invalid="ignore"):
        m = np.r_[np.nan, np.median(vn.okna(vd, okno), axis=1)[:-1]]
        ok = np.isfinite(vchera) & np.isfinite(m) & (m > 0)
        return np.divide(vchera, m, out=np.full(len(vd), np.nan), where=ok)


def maska(vh, d, o):
    """Допуск по дням (True — сделка разрешена); NaN — нет."""
    rho = otnoshenie(vh, d, o.okno)
    with np.errstate(invalid="ignore"):
        return rho <= o.maks if o.maks is not None else rho >= o.min
