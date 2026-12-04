"""H22B: относительные признаки и цель (карточка H22-3). Чистые функции, без обучения.

Относительное = значение минус среднее по бумагам за ту же дату (дата с < NMIN бумаг — не определено).
Цель: z = ln(y + eps) − среднее по бумагам ln(y + eps) в группе одной даты цели t⁺, только по парам t⁺ ≤ границы обучения.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

EPS = 1e-10
NMIN = 12
OWN = list(data.OWN_FEATURES)
RELCOLS = [f"r_{c}" for c in OWN] + ["r_lm252", "r_lg504"]


def anchors(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """ln m252 (среднее RV за 252 сессии бумаги по день d, ≥126) и ln g504 (среднее ln RV за 504, ≥126): только строки ≤ d."""
    g = df.groupby("ticker", sort=False)["rv"]
    m = g.transform(lambda s: s.rolling(252, min_periods=126).mean())
    lr = np.log(df["rv"].where(df["rv"] > 0))
    lg = lr.groupby(df["ticker"], sort=False).transform(lambda s: s.rolling(504, min_periods=126).mean())
    return np.log(m.where(m > 0)), lg


def rel_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """(относительные признаки RELCOLS, маска даты ≥ NMIN бумаг, ln m252). df — панель (date, ticker, rv, 23 собственных)."""
    lm, lg = anchors(df)
    raw = df[OWN].copy()
    raw.columns = [f"r_{c}" for c in OWN]
    raw["r_lm252"], raw["r_lg504"] = lm, lg
    rel = raw - raw.groupby(df["date"]).transform("mean")
    ok = df.groupby("date")["ticker"].transform("count") >= NMIN
    return rel.where(ok), ok, lm


def train_target(pr: pd.DataFrame, edge: pd.Timestamp) -> pd.Series:
    """Относительная цель по парам t⁺ ≤ edge (индекс — строки pr); группа даты цели с < NMIN бумаг — NaN."""
    sub = pr.loc[pr["tp"] <= edge]
    ly = pd.Series(np.log(sub["y"].to_numpy(float) + EPS), index=sub.index)
    n = ly.groupby(sub["tp"]).transform("count")
    return (ly - ly.groupby(sub["tp"]).transform("mean")).where(n >= NMIN)


def perm_in_blocks(z: np.ndarray, grp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Контроль: внутри каждой группы (дата цели) значения цели циклически сдвинуты по случайному порядку бумаг на k ≥ 1."""
    out = np.array(z, float, copy=True)
    for g in np.unique(grp):
        ix = np.flatnonzero(grp == g)
        if len(ix) < 2:
            continue
        o = rng.permutation(ix)
        out[o] = z[np.roll(o, int(rng.integers(1, len(ix))))]
    return out


def combine(lf3: pd.Series, zhat: pd.Series, date: pd.Series) -> pd.Series:
    """ln F = M_d + ẑ, ẑ центрирован по бумагам даты; M_d — среднее ln F3 за дату (не пересчитывается).

    Дата, где бумаг < NMIN или у какой-то бумаги ẑ нет, остаётся как у F3.
    """
    m = lf3.groupby(date).transform("mean")
    zc = zhat - zhat.groupby(date).transform("mean")
    good = (date.map(date.value_counts()) >= NMIN) & zhat.notna().groupby(date).transform("all")
    return (m + zc).where(good, lf3)
