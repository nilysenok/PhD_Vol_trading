"""Р8c-CAL: определения механизмов (маски строк по дате цели) и PIT-слой класса. Чистые функции; ничего не пишет.

Механизм — функция f(fr, target) -> bool-маска: событие механизма приходится на сессию `target` (обычно t⁺; для межгоризонтного
профиля — t⁺ − j сессий) и известно на дату строки d (PIT: known_from <= d < known_to). Строки K1 (g² > 0) исключаются вызывающим.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import callib as C

DAY = np.timedelta64(1, "D")


def brk_days(target: np.ndarray) -> np.ndarray:
    """Календарных дней от предыдущей сессии общего календаря до target (NaN, если нет)."""
    p = C.prev_session(target)
    k = (target - p) / DAY
    return np.where(np.isnat(p) | np.isnat(target), np.nan, k)


def after_days(target: np.ndarray) -> np.ndarray:
    n = C.next_session(target)
    k = (n - target) / DAY
    return np.where(np.isnat(n) | np.isnat(target), np.nan, k)


def _ev(kind, after=False):
    tab = C.with_sess(C.ev_table(kind), after=after)

    def f(fr, target, pit=True):
        return C.mask_on(fr, tab, target, pit)
    return f


def _ev_before(kind):
    """Событие на сессии, следующей за target (target = сессия накануне события: фонды торгуют на закрытии)."""
    tab = C.with_sess(C.ev_table(kind))

    def f(fr, target, pit=True):
        return C.mask_on(fr, tab, C.next_session(target), pit)
    return f


def _ev_after(kind):
    """Событие на сессии перед target (target — первая сессия после события)."""
    tab = C.with_sess(C.ev_table(kind))

    def f(fr, target, pit=True):
        return C.mask_on(fr, tab, C.prev_session(target), pit)
    return f


def _brk(lo, hi=np.inf, month=None, not_month=None):
    def f(fr, target, pit=True):
        k = brk_days(target)
        m = (k >= lo) & (k <= hi)
        if month is not None:
            m &= pd.DatetimeIndex(target).month == month
        if not_month is not None:
            m &= pd.DatetimeIndex(target).month != not_month
        return np.asarray(m, bool)
    return f


def _sat(fr, target, pit=True):
    return np.asarray(pd.DatetimeIndex(target).weekday == 5, bool)


def _pre(fr, target, pit=True):
    return np.asarray(after_days(target) >= 4, bool)


MECHS = {  # id: (группа задания, описание, функция)
    "BRK2": ("а", "перерыв 2 календарных дня перед t⁺ (праздник среди недели, понедельник после рабочей субботы)", _brk(2, 2)),
    "BRK4": ("а", "длинный перерыв ≥ 4 календарных дней перед t⁺ (праздники)", _brk(4)),
    "BRK4NY": ("а", "то же, январь (новогодние каникулы)", _brk(4, month=1)),
    "BRK4O": ("а", "то же, кроме января (майские, 23.02, 8.03, 12.06, 4.11)", _brk(4, not_month=1)),
    "EXPI": ("б", "t⁺ — квартальная экспирация индексных фьючерсов (MIX/RTS, `events.csv`)", _ev("EXPI")),
    "EXPI_CAL": ("б", "то же по `calendar/expirations.csv` (known_from/known_to)", _ev("EXPI_CAL")),
    "EXPI1": ("б", "t⁺ — сессия после индексной экспирации", _ev_after("EXPI")),
    "EXPS": ("б", "t⁺ — экспирация фьючерса на свою акцию", _ev("EXPS")),
    "REB": ("г", "t⁺ — вступление в силу ребалансировки IMOEX", _ev("REB")),
    "REB_1": ("г", "t⁺ — сессия накануне ребалансировки (сделки фондов на закрытии)", _ev_before("REB")),
    "REBT": ("г", "t⁺ — изменение веса/состава своей бумаги в IMOEX (free float, включение, исключение)", _ev("REBT")),
    "REBT_1": ("г", "t⁺ — сессия накануне изменения своей бумаги", _ev_before("REBT")),
    "SAT": ("д", "t⁺ — рабочая суббота", _sat),
    "PRE": ("д", "t⁺ — сессия перед перерывом ≥ 4 календарных дней (предпраздничная)", _pre),
    "CBR": ("е", "t⁺ — заседание ЦБ по ключевой ставке (плановое известно с known_from)", _ev("CBR")),
    "FOMC1": ("е", "t⁺ — первая сессия после решения ФРС (решение после закрытия основной сессии)", _ev("FOMC", after=True)),
    "CPIUS": ("е", "t⁺ — публикация CPI США (15:30/16:30 МСК, внутри сессии)", _ev("CPIUS")),
}
WIN_MECHS = ("BRK4", "EXPI", "EXPS", "REB", "SAT", "PRE", "CBR", "FOMC1", "CPIUS")
MIN_EV, MIN_DATES = 100, 252


def qlike(y, lnf):
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def pit_shift(fr: pd.DataFrame, lnf, m: np.ndarray, kind: str = "l", pool: np.ndarray | None = None) -> np.ndarray:
    """PIT-сдвиг ln F строк класса m: s(M) = ū_ev − ū_rest (kind 'l', среднее ln y/F) или ln(r̄_ev/r̄_rest) (kind 'a'),
    по закрытым парам t⁺ < начала месяца даты строки (панель 17 бумаг); < MIN_EV пар класса или < MIN_DATES закрытых дат — 0.
    Возвращает ln F слоя: на строках вне m — ln F побитно (копия)."""
    lnf = np.asarray(lnf, float)
    y = fr["y"].to_numpy(float)
    u = np.log(y) - lnf
    r = np.exp(u)
    tp = fr["tp"].to_numpy("datetime64[ns]")
    mon = fr["date"].dt.to_period("M").dt.to_timestamp().to_numpy("datetime64[ns]")
    out = lnf.copy()
    if not m.any():
        return out
    pool = np.ones(len(fr), bool) if pool is None else pool
    order = np.flatnonzero(pool)[np.argsort(tp[pool], kind="stable")]
    tps, ms, us, rs = tp[order], m[order], u[order], r[order]
    ctp = np.cumsum(np.ones(len(tps)))
    cev, cu_ev, cr_ev = np.cumsum(ms), np.cumsum(np.where(ms, us, 0)), np.cumsum(np.where(ms, rs, 0))
    cu_all, cr_all = np.cumsum(us), np.cumsum(rs)
    udates = np.unique(tps)
    for M in np.unique(mon[m]):
        k = np.searchsorted(tps, M, side="left")  # пары с t⁺ < M
        nd = np.searchsorted(udates, M, side="left")
        if k == 0:
            continue
        ne, na = cev[k - 1], ctp[k - 1]
        if ne < MIN_EV or nd < MIN_DATES or na - ne < 1:
            continue
        if kind == "l":
            s = cu_ev[k - 1] / ne - (cu_all[k - 1] - cu_ev[k - 1]) / (na - ne)
        else:
            s = np.log((cr_ev[k - 1] / ne) / ((cr_all[k - 1] - cr_ev[k - 1]) / (na - ne)))
        sel = m & (mon == M)
        out[sel] = lnf[sel] + s
    return out


def oracle_class(fr: pd.DataFrame, lnf, m: np.ndarray) -> np.ndarray:
    """Оракул класса (в выборке dev, потолок): ln F + ln(r̄_ev) на строках m, r̄ — среднее y/F строк класса (QLIKE-оптимальный общий множитель)."""
    lnf = np.asarray(lnf, float)
    out = lnf.copy()
    if m.any():
        r = fr["y"].to_numpy(float)[m] / np.exp(lnf[m])
        out[m] = lnf[m] + np.log(r.mean())
    return out


def class_layer_hg1(fr: pd.DataFrame, lnf) -> np.ndarray:
    """HG1 (C9) над текущей базой: класс перерыва перед t⁺ (1 / 3 / иначе), ln F + (ū_c − ū) по закрытым парам t⁺ < начала месяца, класс < 150 — 0, < 252 дат — 0."""
    lnf = np.asarray(lnf, float)
    tp = fr["tp"].to_numpy("datetime64[ns]")
    k = brk_days(tp)
    cls = np.where(k == 1, 0, np.where(k == 3, 1, 2))
    y = fr["y"].to_numpy(float)
    u = np.log(y) - lnf
    mon = fr["date"].dt.to_period("M").dt.to_timestamp().to_numpy("datetime64[ns]")
    udates = np.unique(tp)
    out = lnf.copy()
    for M in np.unique(mon):
        closed = tp < M
        if np.searchsorted(udates, M) < MIN_DATES:
            continue
        ua = u[closed].mean()
        for c in (0, 1, 2):
            cc = closed & (cls == c)
            if cc.sum() < 150:
                continue
            sel = (mon == M) & (cls == c)
            out[sel] = lnf[sel] + (u[cc].mean() - ua)
    return out
