"""K26: коэффициенты по зрелым ошибкам на скользящем окне."""
from __future__ import annotations

import numpy as np
import pandas as pd

SLOI = ("G23_a", "G23_b", "G23_v")
KONTROLI = tuple(f"{name}_k" for name in SLOI)


def yachejki(df: pd.DataFrame) -> dict:
    """Состояние рынка и бумаги по прогнозам на доступных датах."""
    level = df.groupby("date", sort=True)["f"].median()
    previous = level.shift(1).rolling(63).median()
    market = (level > previous).astype(float).where(previous.notna(), -1)
    return {
        "G23_a": np.zeros(len(df), dtype=int),
        "G23_b": df["date"].map(market).to_numpy(int),
        "G23_v": df["f"].gt(df["date"].map(level)).to_numpy(int),
    }


def kalibrovat(df: pd.DataFrame) -> pd.DataFrame:
    """Окно заканчивается строго перед d по дате созревания tp."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    valid = np.isfinite(df["rv"]) & df["rv"].gt(0) & df["tp"].notna()
    mature = pd.Index(df.loc[valid, "tp"].unique()).sort_values()
    hi = mature.searchsorted(df["date"], side="left")
    lo = np.maximum(0, hi - 252)
    ratio = (df["rv"] / df["f"]).clip(upper=10)
    multipliers = pd.DataFrame(index=df.index)
    for name, cells in yachejki(df).items():
        values = np.ones(len(df))
        for cell in np.unique(cells[cells >= 0]):
            same = cells == cell
            history = ratio[valid & same].groupby(df["tp"]).agg(["sum", "count"])
            prefix = np.vstack((np.zeros((1, 2)), history.reindex(mature, fill_value=0).cumsum()))
            sums, n = (prefix[hi[same]] - prefix[lo[same]]).T
            values[same] = np.where(n >= 170, np.clip((sums + 170) / (n + 170), 0.8, 1.25), 1)
        multipliers[name] = values
        multipliers[f"{name}_k"] = multipliers[name].groupby(df["ticker"]).shift(250, fill_value=1)
    df["G22"] = df["f"]
    for name in multipliers:
        df[name] = df["f"] * multipliers[name]
    return df.drop(columns="f")


def proverka_budushchego(raw: pd.DataFrame, df: pd.DataFrame) -> None:
    """Меняются и цели, созревающие в d, и прогнозы всего будущего."""
    dates = raw["date"].drop_duplicates().sort_values().reset_index(drop=True)
    for cutoff in dates.iloc[[len(dates) // 3, 2 * len(dates) // 3]]:
        changed = raw.copy()
        changed.loc[changed["tp"] >= cutoff, "rv"] *= 97
        changed.loc[changed["date"] > cutoff, "f"] *= 11
        result = kalibrovat(changed)
        before = df["date"] <= cutoff
        cols = list(SLOI + KONTROLI)
        np.testing.assert_array_equal(df.loc[before, cols], result.loc[before, cols])
