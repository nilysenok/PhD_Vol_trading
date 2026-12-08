"""Слой Пс (Z19, карточка К15): состояние «после скачка бумаги»; общие части трёх слоёв круга 12 (определение скачка, множитель ячейки).

Неожиданный скачок бумаги в день t: rv дня t не меньше 4 прогнозов Г7п горизонта 1 на этот день (строка h1 с `tp` = t; прогноз сделан в предыдущую торговую дату). Известен на закрытии t:
в состояние строки с датой прогноза d входят скачки t ≤ d. Календарь бумаги — даты (date ∪ tp) строк h1. Ячейка Пс — число дат бумаги от последнего скачка до d: 0 → 1, 1–5 → 2, 6–22 → 3; иначе 0 (слой не действует).
Множитель ячейки (общий для бумаг, свой на горизонт) — `pravila_v.mnozhiteli` (слой В), пересчёт на первую дату календаря месяца по строкам tp ≤ d₀, постоянен месяц; строки дивидендного слагаемого и ячеек выходных сессий
не входят ни в оценку, ни в применение; множитель умножает ансамбль без g² (Э⁰) и Э (g² не трогается). Мутации — функции-крючки: `granica_izvestnosti`, `data_ocenki`, `maska_primeneniya`, параметр `sdvig_f` у `skachki`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_l as PL, pravila_m as PM, pravila_v as V

POROG, OKNA, SDVIG_KONTROL = 4.0, ((0, 0), (1, 5), (6, 22)), 250


def skachki(H: pd.DataFrame, sdvig_f: int = 0) -> pd.DataFrame:
    """Неожиданные скачки: строки (ticker, t) из ряда h1 Г7п `H` (ticker, date, tp, rv, f): rv ≥ 4·f той же строки (мутация (в) — f из строки на `sdvig_f` дат позже, то есть прогноз, сделанный в день t)."""
    H = H.sort_values(["ticker", "date"]).reset_index(drop=True)
    if not ((H["rv"] > 0).all() and (H["f"] > 0).all()):
        raise ValueError("rv и f ряда h1 должны быть > 0")
    f = H.groupby("ticker")["f"].shift(-sdvig_f) if sdvig_f else H["f"]
    return H.loc[(H["rv"] >= POROG * f).to_numpy(), ["ticker", "tp"]].rename(columns={"tp": "t"}).reset_index(drop=True)


def kalendari(H: pd.DataFrame) -> dict:
    """Календарь каждой бумаги: отсортированные даты (date ∪ tp) строк h1."""
    return {t: np.unique(np.r_[g["date"].to_numpy("datetime64[ns]"), g["tp"].to_numpy("datetime64[ns]")]) for t, g in H.groupby("ticker")}


def kalendar_obshchij(H: pd.DataFrame) -> np.ndarray:
    """Торговые даты ленты: date ∪ tp всех строк h1."""
    return np.unique(np.r_[H["date"].to_numpy("datetime64[ns]"), H["tp"].to_numpy("datetime64[ns]")])


def granica_izvestnosti(poz):
    """Номер даты, до которого (включительно) скачки известны строке с номером даты `poz`: скачок дня t известен на закрытии t (мутация (а) — poz + 1: скачок следующего дня)."""
    return poz


def chislo_dat(tick, date, skach: pd.DataFrame, cal: dict, sdvig: int = 0) -> np.ndarray:
    """k по строкам: число дат календаря бумаги от последнего известного скачка до d (−1 — скачка не было). `sdvig` ≠ 0 — контроль: номера дат скачков циклически сдвинуты."""
    tick, date, k = np.asarray(tick), np.asarray(date, "datetime64[ns]"), np.full(len(tick), -1)
    for t in np.unique(tick):
        idx, c = np.flatnonzero(tick == t), cal[t]
        poz = np.searchsorted(c, date[idx])
        if not (poz < len(c)).all() or not (c[poz] == date[idx]).all():
            raise ValueError(f"{t}: дата строки не из календаря ряда h1")
        ps = np.unique(np.searchsorted(c, skach.loc[skach["ticker"] == t, "t"].to_numpy("datetime64[ns]")))
        if not len(ps):
            continue  # скачков у бумаги не было: k = −1
        if sdvig:
            ps = np.unique((ps + sdvig) % len(c))
        j = np.searchsorted(ps, granica_izvestnosti(poz), side="right") - 1
        k[idx] = np.where(j >= 0, poz - ps[np.maximum(j, 0)], -1)
    return k


def yach_ps(k) -> np.ndarray:
    """Ячейка Пс по k: 0 → 1, 1–5 → 2, 6–22 → 3, иначе 0."""
    k = np.asarray(k)
    return np.select([(k >= a) & (k <= b) for a, b in OKNA], [1, 2, 3], 0)


def data_ocenki(D) -> np.ndarray:
    """Дата оценки на каждую дату календаря D: первая дата календаря её месяца (мутация (б) — последняя дата месяца: в оценку входят строки с tp > d)."""
    D = np.asarray(D, "datetime64[ns]")
    return pd.Series(D).groupby(D.astype("datetime64[M]")).transform("first").to_numpy("datetime64[ns]")


def maska_primeneniya(gap, ex) -> np.ndarray:
    """Строки, где слой оценивается и применяется: не строки дивидендного слагаемого и не ячейки выходных сессий (мутация (е) — все строки: множитель ложится и на g²)."""
    return ~((np.asarray(gap) == 1) | np.asarray(ex, bool))


def sloj_yacheek(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Множитель ячеек на строках (по бумаге и дате): Э*, Э⁰*, множитель m и число известных строк ячейки n на строку, ячейка с учётом исключений. Э⁰ — ряд после предыдущих слоёв; оценка по строкам с tp ≤ d₀ месяца."""
    E, E0, tid, yach = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid), np.asarray(yach)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    yach = np.where(maska_primeneniya(gap, ex), yach, 0)
    m, n = V.mnozhiteli(tid, data_ocenki(D)[dj], tp, rv, E0, yach)
    return dict(E=E * m, E0=E0 * m, m=m, n=n, yach=yach)
