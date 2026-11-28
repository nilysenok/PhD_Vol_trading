"""Блок В9: результаты по режимам волатильности. Определение — PROTOKOL.md разд. 4: терцили RV рынка прошлого дня, пороги по данным ≤ t (диагностика)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17
from . import spec

MIN_PAST = 250  # дней истории RV рынка до первого режима (≈ год); раньше — «не определён», в таблицу не входит
NAMES = ("низкий", "средний", "высокий")


def day_regimes(m: np.ndarray, min_past: int = MIN_PAST) -> np.ndarray:
    """Режим каждой даты: 0/1/2 — терциль RV рынка дня относительно значений до этой даты включительно (известны на закрытии), −1 — не определён.
    `m[i]` — RV рынка последнего известного дня на дату i (NaN — нет). Пороги дня i — только по m[:i + 1]."""
    out = np.full(len(m), -1, dtype=int)
    for i in range(len(m)):
        past = m[: i + 1]
        past = past[np.isfinite(past)]
        if not np.isfinite(m[i]) or len(past) < min_past:
            continue
        q1, q2 = np.quantile(past, (1 / 3, 2 / 3))
        out[i] = 0 if m[i] <= q1 else (2 if m[i] > q2 else 1)
    return out


def market_rv(keys: pd.DataFrame) -> pd.Series:
    """RV рынка дня d (известна на закрытии d): среднее по бумагам цели h = 1 предыдущей даты ряда (цель строки d′ — RV следующего дня). Индекс — дата."""
    g = keys.groupby("date")["rv"].mean().sort_index()
    return g.shift(1)


def labels(keys1: pd.DataFrame) -> pd.Series:
    """Режим по датам из ряда h = 1 (дневной RV есть только у него); индекс — дата."""
    m = market_rv(keys1)
    return pd.Series(day_regimes(m.to_numpy(float)), index=m.index)


def by_regime(res: dict) -> tuple:
    """({h: {модель: [М17 в режиме 0, 1, 2]}}, {h: [число строк в режимах 0, 1, 2, не определён]}); М17 — среднее по 17 бумагам средней потери бумаги в режиме."""
    lab = labels(res[1]["keys"])
    tab, cnt = {}, {}
    for h in spec.HS:
        keys = res[h]["keys"]
        reg = keys["date"].map(lab).fillna(-1).astype(int).to_numpy()
        cnt[h] = [int((reg == k).sum()) for k in (0, 1, 2, -1)]
        tab[h] = {}
        for m, loss in res[h]["ql_rows"].items():
            L = keys.assign(a=np.asarray(loss))
            tab[h][m] = [float(m17.m17(m17.per_ticker(L[reg == k], ["a"], spec.YEARS))["a"]) for k in (0, 1, 2)]
    return tab, cnt
