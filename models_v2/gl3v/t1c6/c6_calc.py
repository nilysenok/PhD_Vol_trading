"""T1 цикл 6: калибровка уровня по наблюдаемому рыночному режиму (карточка `T1/C6/C6_CARD.md`).

Закрытая пара для прогноза с датой d — пара (дата s, бумага) с t⁺ ≤ d; режим пары — Z на дате s; границы групп — квантили режимов закрытых пар на d.
Модуль самодостаточен (numpy/pandas): его функции `n_closed`, `edges`, `regime` подменяются в тестах-мутантах.
Кадр: столбцы date, ticker, rv (факт y), f (прогноз F), tp (t⁺ цели)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_G = 60  # меньше закрытых пар в группе — c = 1
VARIANTS = ("R3", "R1", "R2")  # простое → сложное
WIN = {"R3": 22, "R1": 22, "R2": 66}  # окно режима, рыночных дат
NG = {"R3": 2, "R1": 3, "R2": 3}  # число групп
N_DRAWS, SEED, LAG_MARGIN = 20, 20261201, 252


def market_mrv(p: pd.DataFrame) -> pd.Series:
    """MRV_t: среднее rv > 0 по бумагам даты t; индекс — рыночные даты по возрастанию."""
    g = p[(p["rv"] > 0) & np.isfinite(p["rv"])]
    return g.groupby("date")["rv"].mean().sort_index()


def regime(mrv: pd.Series, win: int) -> pd.Series:
    """Z_d = ln среднего MRV за `win` последних рыночных дат ≤ d (NaN, пока дат меньше окна)."""
    return np.log(mrv.rolling(win).mean())


def n_closed(tp_sorted: np.ndarray, d) -> int:
    """Число пар с t⁺ ≤ d."""
    return int(np.searchsorted(tp_sorted, d, side="right"))


def edges(zs: np.ndarray, ngroups: int) -> np.ndarray:
    """Границы групп — выборочные квантили режимов закрытых пар."""
    return np.quantile(zs, [k / ngroups for k in range(1, ngroups)])


def _bin(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    return (np.asarray(x, float)[..., None] > e).sum(-1)


def _good(df: pd.DataFrame) -> np.ndarray:
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    return (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)


def factor(df: pd.DataFrame, z: pd.Series, ngroups: int) -> np.ndarray:
    """Множитель c строки: среднее y/F по закрытым парам той же группы режима, что Z на дате строки; < MIN_G пар — 1."""
    d = df["date"].to_numpy("datetime64[ns]")
    tp = pd.to_datetime(df["tp"]).to_numpy("datetime64[ns]")
    zo = z.reindex(df["date"]).to_numpy(float)
    ok = _good(df) & np.isfinite(zo)
    o = np.argsort(tp[ok], kind="stable")
    tps, zp = tp[ok][o], zo[ok][o]
    q = (df["rv"].to_numpy(float) / df["f"].to_numpy(float))[ok][o]
    c = np.ones(len(df))
    for u, ix in pd.Series(np.arange(len(df))).groupby(d).indices.items():
        zq = zo[ix[0]]
        n = n_closed(tps, pd.Timestamp(u).to_datetime64())
        if n < MIN_G or not np.isfinite(zq):
            continue
        e = edges(zp[:n], ngroups)
        m = _bin(zp[:n], e) == _bin(zq, e)
        if m.sum() >= MIN_G:
            c[ix] = q[:n][m].mean()
    return c


def calibrate(df: pd.DataFrame, z: pd.Series, ngroups: int) -> pd.DataFrame:
    """Кадр с f·c и столбцом c."""
    c = factor(df, z, ngroups)
    return df.assign(f=df["f"].to_numpy(float) * c, c=c)


def common_c(df: pd.DataFrame) -> np.ndarray:
    """Контроль CL: одна общая c = среднее y/F по всем закрытым парам (КЛ3, `kal.calc`-определение, < MIN_G пар — 1)."""
    tp = pd.to_datetime(df["tp"]).to_numpy("datetime64[ns]")
    g = _good(df)
    o = np.argsort(tp[g], kind="stable")
    q = (df["rv"].to_numpy(float) / df["f"].to_numpy(float))[g][o]
    cs = np.concatenate([[0.0], np.cumsum(q)])
    n = np.searchsorted(tp[g][o], df["date"].to_numpy("datetime64[ns]"), side="right")
    return np.where(n >= MIN_G, cs[n] / np.maximum(n, 1), 1.0)


def lags(n_dates: int, k: int = N_DRAWS, seed: int = SEED) -> np.ndarray:
    """k различных лагов из [LAG_MARGIN; n − LAG_MARGIN] (seed объявлен в карточке)."""
    return np.random.default_rng(seed).choice(np.arange(LAG_MARGIN, n_dates - LAG_MARGIN + 1), size=k, replace=False)


def shifted(z: pd.Series, lag: int) -> pd.Series:
    """Плацебо-режим: ряд Z, циклически сдвинутый на lag дат (сохраняет распределение и автокорреляцию, рвёт связь со временем)."""
    return pd.Series(np.roll(z.to_numpy(float), -int(lag)), index=z.index)
