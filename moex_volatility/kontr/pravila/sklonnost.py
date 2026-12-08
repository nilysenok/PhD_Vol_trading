"""K60: поле `razryv_otkr.sklonnost` — отбор по склонности бумаги к возврату: корреляция разрыва с движением дня за прошлый год.

Контракт — `KARTOCHKA_43.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K60».
g(t) — разрыв O(t) / C(t−1) − 1 (`kvantil.razryv`: тот же расчёт, что у `ili`, цены ряда варианта — при `dividendy` с дивидендной поправкой); v(t) = C(t) / O(t) − 1 — движение дня t (содержит закрытие t).
ρ(D) — корреляция Пирсона g и v по `okno` дням бумаги D−`okno` … D−1 (день D не входит: v(D) содержит закрытие D). Меньше `okno` пар (в том числе первый день ряда без g) или нулевая дисперсия — NaN — сделки нет.
Сделка (обеих сторон) в день D — только при ρ(D) ≤ `maks` (граница включена). Отбор — допуск баров, после `maks_signalov` и `zapas_do_celi`.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import kvantil, obshchee_k53 as ob53, vnutridnevnye as vn

DOPUSTIMO = {
    "razryv_otkr.sklonnost.okno": "целое 20..1000 (K60; блок sklonnost — оба ключа обязательны; при sila = z | polosa_doh | atr | z_mad | polosa_mad; совместимо с porog_storon, zapret_korotkih, ili, zapas_do_celi, maks_signalov, "
                                  "ves.mnozhitel, ves.posle, ves.tormoz, otrasl_odin, vchera_obem, filtr_korotkih, bez_bumag; прочие необязательные поля блока — ошибка загрузки) — число предыдущих торговых дней бумаги D−okno … D−1 для корреляции "
                                  "разрыва g = O / C(D−1) − 1 и движения дня v = C / O − 1; меньше okno пар или нулевая дисперсия — сделки нет",
    "razryv_otkr.sklonnost.maks": "число в [−1, 1] (K60) — сделка разрешена при ρ(D) ≤ maks (граница включена; сделки обеих сторон); отбор после maks_signalov и zapas_do_celi",
}


@dataclass(frozen=True)
class Sklonnost:
    okno: int               # без умолчаний: пропущенный ключ — ошибка загрузки
    maks: float


def proverit(p, r, d, v):
    """Ошибки загрузки `sklonnost` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    s = r.sklonnost
    if s is None:
        return
    v(not isinstance(s.okno, bool) and 20 <= s.okno <= 1000, f"{d}.sklonnost.okno: {s.okno!r} вне 20..1000")
    v(not isinstance(s.maks, bool) and math.isfinite(s.maks) and -1.0 <= s.maks <= 1.0, f"{d}.sklonnost.maks: {s.maks!r} (число в [−1, 1])")
    ob53.obshchie(p, r, d, v, "sklonnost")


def rho(vh, d, okno):
    """ρ(D) по дням ряда: корреляция Пирсона g и v по дням D−okno … D−1; NaN — меньше okno пар либо нулевая дисперсия."""
    g = kvantil.razryv(vh, d)
    dv = d.cl / vh.o[d.nach] - 1.0
    a, b = vn.okna(g, okno), vn.okna(dv, okno)
    with np.errstate(invalid="ignore", divide="ignore"):
        ac, bc = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        r = (ac * bc).sum(axis=1) / np.sqrt((ac ** 2).sum(axis=1) * (bc ** 2).sum(axis=1))
        return np.where((np.ptp(a, axis=1) == 0.0) | (np.ptp(b, axis=1) == 0.0), np.nan, r)


def maska(vh, d, s):
    """Допуск по барам ряда: сделка разрешена при ρ(D) ≤ maks (NaN — нет)."""
    with np.errstate(invalid="ignore"):
        return np.repeat(rho(vh, d, s.okno) <= s.maks, d.baru)
