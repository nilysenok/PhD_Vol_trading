"""Круг 8 (лист К8-Л1): синтетическая панель для тестов опоры (в сеть и к данным проекта не ходит). Столбцы — как у `st25_ryad.load_panel`: date, ticker, rv, close, jump, rsv_neg, volume, y{h}, tp{h};
отсортирована по (бумага, дата), индекс 0…n−1. Цели — как в панели проекта: y{h} = rv строки t + h той же бумаги, tp{h} — её дата."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 22)


def with_targets(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("ticker", sort=False)
    for h in HORIZONS:
        df[f"y{h}"] = g["rv"].shift(-h)
        df[f"tp{h}"] = g["date"].shift(-h)
    return df


def synthetic_panel(tickers=("AAA", "BBB", "CCC"), start="2014-06-09", end="2022-12-30", seed=7, spike=None) -> pd.DataFrame:
    """Панель из рабочих дней [start, end]; ln rv — авторегрессия, jump = rv · U(0; 0,3), rsv_neg = rv · U(0,3; 0,7), volume — логнормальный, close — случайное блуждание.
    spike = (бумага, дата, столбец, множитель) умножает значение одного дня (до расчёта целей)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    parts = []
    for t in tickers:
        e = rng.normal(0.0, 0.45, len(days))
        x = np.zeros(len(days))
        for i in range(1, len(days)):
            x[i] = 0.8 * x[i - 1] + e[i]
        rv = np.exp(-8.5 + x)
        parts.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "close": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))),
                                   "jump": rv * rng.uniform(0.0, 0.3, len(days)), "rsv_neg": rv * rng.uniform(0.3, 0.7, len(days)),
                                   "volume": np.exp(rng.normal(12.0, 0.5, len(days)))}))
    df = pd.concat(parts, ignore_index=True)
    if spike is not None:
        t, d, col, k = spike
        df.loc[(df["ticker"] == t) & (df["date"] == pd.Timestamp(d)), col] *= k
    return with_targets(df.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True))


def perturb(p: pd.DataFrame, cut: str, factor: float, close_factor: float = 0.1) -> pd.DataFrame:
    """Копия панели, где все значения с датой не раньше `cut` изменены (rv, jump, rsv_neg, volume · factor; close · close_factor) и цели, закрытые не раньше `cut`, — тоже (· factor)."""
    c, q = pd.Timestamp(cut), p.copy()
    m = (q["date"] >= c).to_numpy()
    for col in ("rv", "jump", "rsv_neg", "volume"):
        q.loc[m, col] = q.loc[m, col] * factor
    q.loc[m, "close"] = q.loc[m, "close"] * close_factor
    for h in HORIZONS:
        q[f"y{h}"] = np.where((q[f"tp{h}"] >= c).to_numpy(), q[f"y{h}"] * factor, q[f"y{h}"])
    return q
