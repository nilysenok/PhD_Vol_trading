"""Слой Рх (Z25, карточка К18): хвостовое расхождение компонент (три горизонта).

s² — как в слое Рс круга 11 (`pravila_rs.s2_ryada`: дисперсия ln прогнозов HAR-J, XGBoost, LightGBM строки; известна на дату d). τ — хвостовой порог s² (`hvost.porog`: квантиль 95 % s² строк всех бумаг с датой СТРОГО раньше d).
Множитель exp(γ·max(0, s² − τ)) умножает ансамбль без слагаемого g² (Э⁰); Э — на то же отношение, g² не трогается. γ — общая, сетка 0…3 шаг 0,25 (как у Рс): на первый торговый день месяца — минимум среднего QLIKE ряда Э* по известным строкам
(`tp` ≤ d₀, `pravila_m.ocenit_po_mesyacam`; до 126 известных дат γ = 0). Применение — только при ≥ 252 известных датах (`hvost.dejstvuet`), оценка копится с начала. Место — как у Рс (до слоёв выходных сессий и ДК).
Контроль: ряд s² циклически сдвинут на 250 строк внутри бумаги, τ пересчитан по сдвинутому ряду, γ — настоящая. Мутации — граница прошлого квантиля `hvost.konec_proshlogo` ((в) — по всей выборке), `vhod_rh` ((е) — ансамбль с g²).
"""
from __future__ import annotations

import numpy as np

from . import hvost as HV, pravila_kr as PK, pravila_l as PL, pravila_m as PM, pravila_rs as PS

GAMMA, SDVIG_KONTROL = PS.GAMMA, PL.SDVIG_KONTROL


def vhod_rh(E, E0) -> np.ndarray:
    """Ряд, к которому применяется слой: Э⁰; слагаемое g² слоем не трогается (мутация (е) — ансамбль с g²)."""
    return E0


def sloj_rh(date, tp, rv, tid, E, E0, s2, sdvig: int = 0, gamma=None) -> dict:
    """Слой Рх на строках (по бумаге и дате): Э*, Э⁰*, γ по датам календаря (`gamma`) и по строкам (`gamma_row`), u = max(0, s² − τ) там, где слой действует, s², τ, таблица месяцев. `sdvig` > 0 — контроль; `gamma` — готовая γ по датам."""
    E, E0, tid, s2 = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid), np.asarray(s2, float)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, nk = PL.kalendar(date, tp)
    if sdvig:
        s2 = PK.sdvig_po_bumagam(s2, tid, sdvig)
    tau = HV.porog(dj, s2, len(D))[dj]
    u = np.where(HV.dejstvuet(nk)[dj], HV.prevyshenie(s2, tau), 0.0)
    lnE0, tab = np.log(vhod_rh(E, E0)), None
    if gamma is None:
        r = PM.ocenit_po_mesyacam(date, tp, rv, E, lnE0, lnE0[:, None] + GAMMA[None, :] * u[:, None], GAMMA)
        gamma, tab = r["param"], r["tab"]
    gamma = np.asarray(gamma, float)
    ln0 = lnE0 + gamma[dj] * u
    return dict(E=E * np.exp(ln0 - lnE0), E0=np.exp(ln0), gamma=gamma, gamma_row=gamma[dj], u=u, s2=s2, tau=tau, tab=tab)
