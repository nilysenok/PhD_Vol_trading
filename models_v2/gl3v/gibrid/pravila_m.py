"""Слой М (Z15, карточка К13): стягивание прогноза бумаги к рыночному, по бумагам шагом вперёд.

ln F*_i = (1 − λ)·ln F_i + λ·(ln F̄ + a_i), F — ансамбль без слагаемого g² (Э⁰), ln F̄ — среднее ln F по бумагам панели на дату d, a_i — расширяющееся среднее (ln F_i − ln F̄) бумаги по строкам с датой ≤ d.
λ — общая для бумаг, сетка 0…1 шаг 0,05; на первый торговый день месяца — минимум среднего QLIKE ряда Э* (Э с g² × то же отношение) по известным строкам (`tp` ≤ d₀); до 126 известных дат λ = 0.
Ансамбль с g² (Э) умножается на отношение Э⁰*/Э⁰: слагаемое g² не стягивается. Контроль: ряд ln F̄ циклически сдвинут по датам на 250, a_i пересчитан по сдвинутому ряду, λ — настоящая.
`ocenit_po_mesyacam` общая с Т (`pravila_t`): выбор параметра сетки по известным строкам.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_l as PL, smes as S

LAMBDA = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 2)
MIN_DAT, SDVIG_KONTROL = PL.MIN_DAT, PL.SDVIG_KONTROL


def rynok_srednee(lnF, dj, T) -> np.ndarray:
    """ln F̄ по датам календаря: среднее ln F строк этой даты (мутация (б) — среднее включает строки следующей даты)."""
    return np.bincount(dj, lnF, T) / np.bincount(dj, minlength=T)


def a_bumagi(dev, tid) -> np.ndarray:
    """Расширяющееся среднее dev по строкам бумаги (строки по бумаге и дате), включая текущую (мутация (б) — среднее по всей выборке бумаги)."""
    g = pd.Series(np.asarray(dev, float)).groupby(np.asarray(tid))
    return (g.cumsum() / (g.cumcount() + 1)).to_numpy()


def vhod_sloya(E, E0) -> np.ndarray:
    """Ряд, к которому применяется слой (М и Т): ансамбль без g² (Э⁰); слагаемое g² слоями не трогается (мутация (д) — ансамбль с g²)."""
    return E0


def proverit_poryadok(date, tid) -> None:
    """Строки обязаны идти по бумаге и по возрастанию даты внутри бумаги (a_i и сглаживание считаются по порядку строк)."""
    date, tid = np.asarray(date, "datetime64[ns]"), np.asarray(tid)
    if len(date) > 1 and not np.all((np.diff(tid) > 0) | ((np.diff(tid) == 0) & (np.diff(date) > np.timedelta64(0)))):
        raise ValueError("строки не отсортированы по бумаге и дате или есть повтор (ticker, date)")


def nachala_mesyacev(D) -> np.ndarray:
    """Номера первых дат месяцев календаря D."""
    m = np.asarray(D, "datetime64[ns]").astype("datetime64[M]")
    return np.flatnonzero(np.r_[True, m[1:] != m[:-1]])


def ocenit_po_mesyacam(date, tp, rv, E, lnE0, kand, setka) -> dict:
    """Параметр сетки по месяцам: kand (n, K) — ln F* кандидатов на строках; потеря кандидата — rv/f + ln f, f = Э·exp(kand − ln Э⁰); сумма по известным строкам (tp ≤ d₀, `smes.chislo_izvestnyh`).
    Меньше 126 известных дат на d₀ или нет известных строк — первый элемент сетки (0). Возвращает параметр по датам календаря и таблицу месяцев."""
    D, dj, nk = PL.kalendar(date, tp)
    tp = np.asarray(tp, "datetime64[ns]")
    f = np.asarray(E, float)[:, None] * np.exp(kand - np.asarray(lnE0, float)[:, None])
    L = np.asarray(rv, float)[:, None] / f + np.log(f)
    o = np.argsort(tp, kind="stable")
    cs = np.vstack([np.zeros((1, L.shape[1])), np.cumsum(L[o], axis=0)])
    cnt = S.chislo_izvestnyh(tp[o], D)
    j0, par, rows = nachala_mesyacev(D), np.full(len(D), float(setka[0])), []
    for q, a in enumerate(j0):
        b = int(j0[q + 1]) if q + 1 < len(j0) else len(D)
        k = int(cnt[a])
        p = float(setka[int(np.argmin(cs[k]))]) if (k > 0 and nk[a] >= MIN_DAT) else float(setka[0])
        par[a:b] = p
        rows.append(dict(d0=pd.Timestamp(D[a]), nk=int(nk[a]), n_izvestnyh=k, n_dat=b - a, param=p))
    return dict(param=par, tab=pd.DataFrame(rows), D=D, dj=dj)


def sloj_m(date, tp, rv, tid, E, E0, sdvig: int = 0, lam=None) -> dict:
    """Слой М на строках (по бумаге и дате): Э*, Э⁰*, λ по датам календаря (`lam`) и по строкам (`lam_row`), z = ln F̄ + a_i − ln F, таблица месяцев.
    `sdvig` > 0 — контроль (ряд ln F̄ сдвинут на `sdvig` дат); `lam` — готовая λ по датам календаря (контроль берёт настоящую)."""
    E, E0, tid = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    lnE0 = np.log(vhod_sloya(E, E0))
    rd = rynok_srednee(lnE0, dj, len(D))
    if sdvig:
        rd = np.roll(rd, sdvig)
    z = rd[dj] + a_bumagi(lnE0 - rd[dj], tid) - lnE0
    tab = None
    if lam is None:
        r = ocenit_po_mesyacam(date, tp, rv, E, lnE0, lnE0[:, None] + LAMBDA[None, :] * z[:, None], LAMBDA)
        lam, tab = r["param"], r["tab"]
    lam = np.asarray(lam, float)
    ln0 = lnE0 + lam[dj] * z
    return dict(E=E * np.exp(ln0 - lnE0), E0=np.exp(ln0), lam=lam, lam_row=lam[dj], z=z, tab=tab)
