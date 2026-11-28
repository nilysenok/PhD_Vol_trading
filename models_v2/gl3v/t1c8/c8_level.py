"""T1 цикл 8, ступень (а): обратное log-преобразование по закрытым парам скользящего окна (карточка `T1/C8/C8_CARD.md`, разд. 1).

Закрытая пара для прогноза даты d — пара (дата, бумага) с t⁺ ≤ d; окно — пары с t⁺ в последних `window` сессиях (сессия — различная дата ряда или цели).
e = ln(y/F); A1: c = exp(σ̂²/2); A2: c = exp(m̂ + σ̂²/2); σ̂² — дисперсия e с ddof = 1; меньше MIN_PAIRS пар — c = 1.
Кадр: столбцы date, ticker, rv (факт y), f (прогноз F), tp (t⁺ цели). Функции принимают кадр — тесты на синтетике; `factor` подменяется в тестах-мутантах."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import c8_spec as S


def _dt(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).to_numpy("datetime64[ns]")


def factor(df: pd.DataFrame, kind: str, window: int = S.A_W) -> np.ndarray:
    """Множитель c каждой строки по закрытым парам окна (kind: var — A1, meanvar — A2)."""
    d, tp = _dt(df["date"]), _dt(df["tp"])
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    g = (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)
    grid = np.unique(np.concatenate([d, tp]))
    o = np.argsort(tp[g], kind="stable")
    tps, e = tp[g][o], np.log(y[g] / f[g])[o]
    s1, s2 = np.concatenate([[0.0], np.cumsum(e)]), np.concatenate([[0.0], np.cumsum(e * e)])
    k = np.searchsorted(grid, d)
    hi = np.searchsorted(tps, d, side="right")
    lo = np.where(k >= window, np.searchsorted(tps, grid[np.maximum(k - window, 0)], side="right"), 0)
    n = (hi - lo).astype(float)
    a, b = s1[hi] - s1[lo], s2[hi] - s2[lo]
    nn = np.maximum(n, 2.0)
    var = np.maximum((b - a * a / nn) / (nn - 1.0), 0.0)
    c = np.exp(var / 2.0) if kind == "var" else np.exp(a / nn + var / 2.0)
    return np.where(n >= S.MIN_PAIRS, c, 1.0)


def apply(df: pd.DataFrame, kind: str, window: int = S.A_W) -> pd.DataFrame:
    """Кадр с f·c и столбцом c."""
    c = factor(df, kind, window)
    return df.assign(f=df["f"].to_numpy(float) * c, c=c)


def shifted(df: pd.DataFrame, c: np.ndarray, lag: int) -> pd.DataFrame:
    """Контроль CU ступени (а): множитель каждой даты заменён множителем даты, лежащей на `lag` сессий раньше (циклически по датам ряда):
    распределение и автокорреляция сохранены, привязка ко времени разрушена. Множитель общий для бумаг даты."""
    cd = pd.Series(c, index=pd.to_datetime(df["date"])).groupby(level=0).first().sort_index()
    sh = pd.Series(np.roll(cd.to_numpy(), int(lag)), index=cd.index)
    c2 = sh.reindex(pd.to_datetime(df["date"])).to_numpy()
    return df.assign(f=df["f"].to_numpy(float) * c2, c=c2)
