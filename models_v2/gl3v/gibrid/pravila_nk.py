"""Слой Нк (Z37, карточка К21, часть Б): наклон кривой горизонтов (h5, h22; на h1 пуст) и общий код «наклонных» слоёв Нк и Зн (`pravila_zn`).

s = ln F1 − ln Fh: F1 — геометрическое среднее прогнозов закрытых рядов h1 пула той же строки (`f_h1_*`, только k = 1), Fh — ансамбль без g² (Э⁰). Множитель exp(β̂·(s − s̄)): s̄ — расширяющееся среднее s по строкам всех бумаг с датой ≤ d (включая d).
β̂ — общая для бумаг, сетка 0…1 шаг 0,1; на первую дату месяца — минимум среднего QLIKE ряда Э* (Э с g² × множитель) по известным строкам (tp ≤ d₀, `smes.chislo_izvestnyh`); до 252 известных дат β̂ = 0 (множитель 1); ничья — значение, ближайшее к нейтральному.
Множитель применяется к Э и Э⁰ (g² не масштабируется: в строках гэпа ДК берёт Э⁰* и прибавляет c·g²); место — после ансамбля, до слоёв выходных сессий и дивидендного слагаемого (`primenit`). Контроль: s сдвинут на 250 строк внутри бумаги, s̄ пересчитан, β̂ настоящая.
Мутации — функции-крючки: `chislo_izvestnyh` ((а): β̂ оценена со строками tp > d), `s_proshloe` ((б): s̄ по всей выборке), `primenit_posle` ((е): множитель после дивидендного слагаемого).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import krug7_g7 as G7, pravila_kr as PK, pravila_l as PL, pravila_m as PM, smes as S

BETA = np.round(np.arange(0.0, 1.0 + 1e-9, 0.1), 2)
MIN_DAT, SDVIG_KONTROL = 252, PL.SDVIG_KONTROL
_IMYA = re.compile(r"f_h1_.+")


def stolbcy_f1(cols) -> list:
    """Столбцы пула `f_h1_*` (прогнозы закрытых рядов горизонта h1 той же даты; порядок пула)."""
    return [c for c in cols if _IMYA.fullmatch(c)]


def ln_f1(df, cols):
    """ln F1 по строкам — среднее ln столбцов `f_h1_*`; нет столбцов (h1) — None (слой пуст)."""
    s = stolbcy_f1(cols)
    if not s:
        return None
    X = df[s].to_numpy(float)
    if not (np.isfinite(X).all() and (X > 0).all()):
        raise ValueError("ряды h1 пула должны быть конечными и > 0")
    return np.log(X).mean(axis=1)


def vhod_sloya(E, E0) -> np.ndarray:
    """Ряд Fh, к которому применяется слой: Э⁰ (без g²)."""
    return E0


def chislo_izvestnyh(tp, d):
    """Сколько строк (tp отсортирован) известно на дату d: tp ≤ d (мутация (а) — все строки)."""
    return S.chislo_izvestnyh(tp, d)


def s_proshloe(x, dj, T) -> np.ndarray:
    """s̄ на дату строки: расширяющееся среднее по строкам с датой ≤ d (мутация (б) — по всей выборке)."""
    return PK.nakopitelnoe_srednee(x, dj, T)


def ocenit_param(date, tp, L, setka, nejtr: float = 0.0) -> dict:
    """Параметр сетки по месяцам: `L` (n, K) — потери кандидатов на строках; на первую дату месяца — минимум суммы потерь по известным строкам (tp ≤ d₀); меньше 252 известных дат (`pravila_l.kalendar`) или нет известных строк — `nejtr`.
    Ничья — значение, ближайшее к `nejtr`. Возвращает параметр по датам календаря и таблицу месяцев."""
    setka, L = np.asarray(setka, float), np.asarray(L, float)
    D, dj, nk = PL.kalendar(date, tp)
    tp = np.asarray(tp, "datetime64[ns]")
    o = np.argsort(tp, kind="stable")
    cs = np.vstack([np.zeros((1, L.shape[1])), np.cumsum(L[o], axis=0)])
    cnt = chislo_izvestnyh(tp[o], D)
    pr = np.argsort(np.abs(setka - nejtr), kind="stable")
    j0, par, rows = PM.nachala_mesyacev(D), np.full(len(D), float(nejtr)), []
    for q, a in enumerate(j0):
        b = int(j0[q + 1]) if q + 1 < len(j0) else len(D)
        k = int(cnt[a])
        p = float(setka[pr][int(np.argmin(cs[k][pr]))]) if (k > 0 and nk[a] >= MIN_DAT) else float(nejtr)
        par[a:b] = p
        rows.append(dict(d0=pd.Timestamp(D[a]), nk=int(nk[a]), n_izvestnyh=k, n_dat=b - a, param=p))
    return dict(param=par, tab=pd.DataFrame(rows), D=D, dj=dj)


def sloj_u(date, tp, rv, tid, E, E0, x, setka, proshloe, sdvig: int = 0, beta=None) -> dict:
    """Общий код слоёв Нк и Зн: u = x − x̄, множитель m = exp(β·u), Э* = Э·m, Э⁰* = Э⁰·m; β — по датам календаря (`beta`) или оценка (`ocenit_param`, сетка `setka`, QLIKE ряда Э·exp(β·u)).
    `x` — None: слой пуст (m = 1). `sdvig` > 0 — контроль (x сдвинут на `sdvig` строк внутри бумаги, x̄ — по сдвинутому ряду); `beta` — готовая β (контроль берёт настоящую)."""
    E, E0, tid, rv = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid), np.asarray(rv, float)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    n = len(E)
    if x is None:
        return dict(E=E, E0=E0, m=np.ones(n), beta=np.zeros(len(D)), beta_row=np.zeros(n), u=np.zeros(n), tab=None)
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("признак слоя не число")
    if sdvig:
        x = PK.sdvig_po_bumagam(x, tid, sdvig)
    u = x - proshloe(x, dj, len(D))
    tab = None
    if beta is None:
        f = E[:, None] * np.exp(np.asarray(setka, float)[None, :] * u[:, None])
        r = ocenit_param(date, tp, rv[:, None] / f + np.log(f), setka)
        beta, tab = r["param"], r["tab"]
    beta = np.asarray(beta, float)
    m = np.exp(beta[dj] * u)
    return dict(E=E * m, E0=E0 * m, m=m, beta=beta, beta_row=beta[dj], u=u, tab=tab)


def sloj_nk(date, tp, rv, tid, E, E0, lnF1, sdvig: int = 0, beta=None) -> dict:
    """Слой Нк на строках (по бумаге и дате): Э*, Э⁰*, множитель m, β по датам календаря и по строкам (`beta_row`), u = s − s̄, таблица месяцев. `lnF1` — None: слой пуст."""
    s = None if lnF1 is None else np.asarray(lnF1, float) - np.log(vhod_sloya(np.asarray(E, float), np.asarray(E0, float)))
    return sloj_u(date, tp, rv, tid, E, E0, s, BETA, s_proshloe, sdvig, beta)


def primenit(E, E0, c: dict, m) -> tuple:
    """Множитель слоя к Э и Э⁰ до слоёв выходных сессий и дивидендного слагаемого, далее ДК и В4 (`krug7_g7.cepochka7`): (прогноз, составляющие)."""
    return G7.cepochka7(np.asarray(E, float) * m, np.asarray(E0, float) * m, c, 1, 1)


def primenit_posle(E, E0, c: dict, m) -> tuple:
    """Мутация (е): множитель применён к готовому прогнозу — масштабирует и слагаемое c·g² гэпа."""
    f, e = G7.cepochka7(E, E0, c, 1, 1)
    return f * m, e
