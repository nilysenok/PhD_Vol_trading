"""K44: поле `razryv_otkr.obem_otkr` — отбор сделок по объёму первого бара дня.

Контракт — `KARTOCHKA_29.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K44».
V(D) — объём первого бара дня D; M(D) — медиана V по `okno` прошлым дням D−okno … D−1 (день D в окно не входит; нет окна или M = 0 — сигнала нет). ρ = V / M; `maks`: ρ ≤ q, `min`: ρ ≥ q.
Объём бара известен на его закрытии: при «закрытии t» вход — по закрытию первого бара (`vhod`), цель, достигнутая в этом баре, сделку отменяет.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import vnutridnevnye as vn

DOPUSTIMO = {
    "razryv_otkr.obem_otkr.okno": "целое 5..250 (K44) — число прошлых дней, по которым берётся медиана объёма первого бара дня",
    "razryv_otkr.obem_otkr.maks": "число > 0 или null (K44; ровно одно из maks, min) — сделка разрешена при V(D) / M(D) ≤ maks; V — объём первого бара дня, M — медиана V по okno прошлым дням",
    "razryv_otkr.obem_otkr.min": "число > 0 или null (K44; ровно одно из maks, min) — сделка разрешена при V(D) / M(D) ≥ min",
}


@dataclass(frozen=True)
class ObemOtkr:
    okno: int = 20
    maks: Optional[float] = None
    min: Optional[float] = None


def proverit(r, d, v):
    """Ошибки загрузки `obem_otkr` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.obem_otkr
    if o is None:
        return
    v(5 <= o.okno <= 250, f"{d}.obem_otkr.okno: {o.okno} вне 5..250")
    v((o.maks is None) != (o.min is None), f"{d}.obem_otkr: ровно одно из maks, min")
    q = o.maks if o.maks is not None else o.min
    v(q is not None and math.isfinite(q) and q > 0, f"{d}.obem_otkr: порог {q!r} (нужно число > 0)")


def otnoshenie(vh, d, okno):
    """ρ(D) = V(D) / M(D) по дням ряда; NaN — нет `okno` прошлых дней, объём не определён либо M = 0."""
    v = vh.v[d.nach]
    m = np.median(vn.okna(v, okno), axis=1)
    ok = np.isfinite(v) & np.isfinite(m) & (m > 0)
    return np.divide(v, m, out=np.full(len(v), np.nan), where=ok)


def maska(vh, d, o):
    """Допуск по дням (True — сделка разрешена); NaN — нет."""
    rho = otnoshenie(vh, d, o.okno)
    with np.errstate(invalid="ignore"):
        return rho <= o.maks if o.maks is not None else rho >= o.min


def vhod(vh, f, s, U):
    """(бар входа, цена входа, сдвиг цели) при исполнении «закрытие t» либо None — сделки нет. Вход — по закрытию первого бара f (объём известен на закрытии), цель — с бара f + 1;
    цель U достигнута в баре f (high ≥ U для покупки, low ≤ U для продажи) — сделки нет. U = None — цели нет."""
    if U is not None and ((vh.h[f] >= U) if s > 0 else (vh.l[f] <= U)):
        return None
    return f, vh.c[f], 1
