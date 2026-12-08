"""Слой Сб (Z19, карточка К15): годовщина скачка бумаги.

Флаг строки: в календарном году, предшествующем календарному году даты цели `tp`, у бумаги был неожиданный скачок (`pravila_ps.skachki`) в дату t′, для которой |t′ + 1 год − tp| ≤ 5 календарных суток
(t′ + 1 год — `pandas.DateOffset(years=1)`, 29 февраля → 28 февраля). t′ ≤ tp − 360 дней, поэтому флаг известен задолго до d (на любом горизонте до 22 дат). Одна ячейка (флаг = 1), один множитель на горизонт;
оценка и применение — `pravila_ps.sloj_yacheek`. Контроль: флаг циклически сдвинут на 125 строк внутри бумаги. Мутация (г) — `godov_nazad` = 0: «годовщина» из того же года (скачок возле самой tp, в том числе после d).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DOPUSK_DNEJ, SDVIG_KONTROL = 5, 125


def godov_nazad() -> int:
    """На сколько лет назад смотрит годовщина (мутация (г) — 0: тот же год)."""
    return 1


def flag(tick, tp, skach: pd.DataFrame, sdvig: int = 0) -> np.ndarray:
    """Флаг годовщины по строкам (строки по бумаге и дате); `sdvig` > 0 — контроль: флаг циклически сдвинут на `sdvig` строк внутри бумаги."""
    tick, tp = np.asarray(tick), np.asarray(tp, "datetime64[ns]")
    g, out = godov_nazad(), np.zeros(len(tick), bool)
    for t in np.unique(tick):
        idx = np.flatnonzero(tick == t)
        s = pd.DatetimeIndex(skach.loc[skach["ticker"] == t, "t"].to_numpy("datetime64[ns]"))
        if not len(s):
            continue
        god_tp = pd.DatetimeIndex(tp[idx]).year.to_numpy()
        sdv = (s + pd.DateOffset(years=g)).to_numpy("datetime64[ns]")
        blizko = np.abs((sdv[None, :] - tp[idx][:, None]) / np.timedelta64(1, "D")) <= DOPUSK_DNEJ
        out[idx] = (blizko & (s.year.to_numpy()[None, :] == (god_tp - g)[:, None])).any(axis=1)
        if sdvig:
            out[idx] = np.roll(out[idx], sdvig)
    return out


def yach_sb(fl) -> np.ndarray:
    """Ячейка Сб: 1 — флаг годовщины, иначе 0."""
    return np.asarray(fl, bool).astype(int)
