"""Слой Ср (Z23, карточка К16): окно ожидаемой рекомендации по дивидендам.

Флаг строки (бумага, d, tp): у бумаги есть событие набора с датой рекомендации a (`announce_pit` свода — не дата доступности слоя Дд) в календарном году, предшествующем году tp, такое что |a + 1 год − tp| ≤ 5 календарных суток
(a + 1 год — `pandas.DateOffset(years=1)`, 29 февраля → 28 февраля), a ≤ d, и на дату d у бумаги нет события набора с `announce_pit` в промежутке (a + 1 год − 45 суток, d] (рекомендация этого сезона ещё не объявлена).
Всё известно на d. Один множитель на горизонт (общий для бумаг); оценка и стягивание — `pravila_ps.sloj_yacheek`, как у слоя Пс: прошлые известные строки с флагом (tp ≤ d₀), пересчёт на первую дату календаря месяца,
стягивание 1 + n/(n + 30)·(m − 1); строки дивидендного слагаемого и ячеек выходных сессий в слой не входят, множитель — к прогнозу без g².
Контроль: флаг берётся у строки той же бумаги на 60 торговых дат раньше (даты строки d и tp заменены датами календаря на 60 позиций раньше; без цикла).
Мутации — функции-крючки: `godov_nazad` (год годовщины), `blokirovka` (проверка «рекомендация сезона ещё не объявлена»), `pravila_ps.maska_primeneniya` (множитель на строки g²).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_ps as PPS

DOPUSK_DNEJ, BLOK_DNEJ, SDVIG_KONTROL = 5, 45, 60


def godov_nazad() -> int:
    """На сколько лет назад смотрит годовщина (мутация (д) — 0: тот же год)."""
    return 1


def blokirovka(e, A, d) -> np.ndarray:
    """Событие рекомендации сезона уже объявлено: есть e с A − 45 суток < e ≤ d. e — даты событий (m,), A — годовщины подходящих событий (m,), d — даты строк (n,) → (n, m) по A
    (мутация (д) — проверки нет: всегда False)."""
    e, A, d = (np.asarray(x, "datetime64[ns]") for x in (e, A, d))
    nizhe = A - np.timedelta64(BLOK_DNEJ, "D")
    return ((e[None, None, :] > nizhe[None, :, None]) & (e[None, None, :] <= d[:, None, None])).any(axis=2)


def sdvinut(date, tp, cal, sdvig: int) -> tuple:
    """Контроль: даты d и tp заменены датами календаря на `sdvig` позиций раньше (NaT, если раньше начала календаря)."""
    cal = np.asarray(cal, "datetime64[ns]")
    out = []
    for x in (np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")):
        poz = np.searchsorted(cal, x)
        out.append(np.where(poz >= sdvig, cal[np.maximum(poz - sdvig, 0)], np.datetime64("NaT")))
    return out[0], out[1]


def flag(tick, date, tp, sob: pd.DataFrame, cal=None, sdvig: int = 0) -> np.ndarray:
    """Флаг Ср по строкам; `sob` — события набора (ticker, announce_pit); `sdvig` > 0 — контроль (нужен календарь `cal` торговых дат ленты)."""
    tick = np.asarray(tick)
    date, tp = (np.asarray(x, "datetime64[ns]") for x in (date, tp))
    if sdvig:
        date, tp = sdvinut(date, tp, cal, sdvig)
    g, out = godov_nazad(), np.zeros(len(tick), bool)
    for t in np.unique(tick):
        a = pd.DatetimeIndex(np.unique(sob.loc[sob["ticker"] == t, "announce_pit"].to_numpy("datetime64[ns]")))
        idx = np.flatnonzero((tick == t) & ~np.isnat(tp) & ~np.isnat(date))
        if not len(a) or not len(idx):
            continue
        d, p = date[idx], tp[idx]
        A = (a + pd.DateOffset(years=g)).to_numpy("datetime64[ns]")
        blizko = np.abs((A[None, :] - p[:, None]) / np.timedelta64(1, "D")) <= DOPUSK_DNEJ
        blizko &= a.year.to_numpy()[None, :] == (pd.DatetimeIndex(p).year.to_numpy() - g)[:, None]
        blizko &= a.to_numpy("datetime64[ns]")[None, :] <= d[:, None]
        out[idx] = (blizko & ~blokirovka(a.to_numpy("datetime64[ns]"), A, d)).any(axis=1)
    return out


def yach_sr(fl) -> np.ndarray:
    """Ячейка Ср: 1 — флаг, иначе 0."""
    return np.asarray(fl, bool).astype(int)


def sloj_sr(date, tp, rv, tid, E, E0, fl, gap, ex) -> dict:
    """Множитель Ср на строках (по бумаге и дате): Э*, Э⁰*, m, n — `pravila_ps.sloj_yacheek` с одной ячейкой."""
    return PPS.sloj_yacheek(date, tp, rv, tid, E, E0, yach_sr(fl), gap, ex)
