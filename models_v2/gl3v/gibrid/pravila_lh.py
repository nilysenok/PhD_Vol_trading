"""Слой Лх (Z24, карточка К17): хвостовая поправка на разброс ошибок.

v = σ²_d − σ̄²_d — как в слое Лп круга 9 (`pravila_l.mnozhiteli_l`: ошибки e = ln(rv/f) ИТОГОВОЙ цепочки f до Лх, известные строки tp ≤ d, полураспад 22 даты календаря, центр — расширяющееся среднее, v определено с 126 известных дат).
τ — хвостовой порог v (`hvost.porog`: квантиль 95 % v строк с датой строго раньше d). Множитель exp(0,5·max(0, v − τ)); умножает готовый прогноз последним; до 252 известных дат слой не действует.
Контроль: ряд v по датам календаря циклически сдвинут на 250 дат, τ пересчитан по сдвинутому ряду. Мутации — функция-крючок `odnostoronnij` ((в) — множитель двусторонний); граница прошлого квантиля — `hvost.konec_proshlogo`.
"""
from __future__ import annotations

import numpy as np

from . import hvost as HV, pravila_l as PL

SDVIG_KONTROL = PL.SDVIG_KONTROL


def odnostoronnij(u) -> np.ndarray:
    """max(0, v − τ): поправка только вверх (мутация (в) — тождественная, множитель двусторонний)."""
    return np.maximum(0.0, u)


def sloj_lh(date, tp, rv, f, sdvig: int = 0) -> dict:
    """Множитель Лх на строку m (n,); v и τ по строкам; маска срабатывания `srab`. `sdvig` > 0 — контроль (ряд v сдвинут по датам циклически)."""
    r = PL.mnozhiteli_l(date, tp, rv, f)
    v, D, dj, nk = r["s2"] - r["sb2"], r["D"], r["dj"], r["nk"]
    if sdvig:
        v = np.roll(v, sdvig)
    vs = v[dj]
    tau = HV.porog(dj, vs, len(D))[dj]
    ok = np.isfinite(vs) & np.isfinite(tau)
    u = odnostoronnij(np.where(ok, vs - tau, 0.0))
    m = np.where(ok & HV.dejstvuet(nk)[dj], np.exp(0.5 * u), 1.0)
    return dict(m=m, v=vs, tau=tau, srab=m > 1.0)
