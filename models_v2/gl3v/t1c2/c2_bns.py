"""T1 цикл 2, К6c: значимые скачки по ratio-тесту Huang–Tauchen из 10-минутных баров M10 (карточка C2_CARD 3.2).
Доля скачка s = max(1 − BV/RV, 0)·I[z > Z_CRIT] — безразмерна, применяется к RV панели. Читает только даты <= 2021-12-31."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BARS = ROOT / "data/iss_check/bars_10m_full"
CUT = pd.Timestamp("2021-12-31 23:59:59")  # dev: ни одного бара 2022+
Z_CRIT = 3.0902  # односторонний α = 0,001 `[Н]`
MIN_BARS = 10
THETA = math.pi ** 2 / 4 + math.pi - 5
MU43 = 2 ** (2 / 3) * math.gamma(7 / 6) / math.gamma(0.5)


def day_stats(r: np.ndarray) -> tuple:
    """RV, BV, TP, z по внутридневным доходностям r (n баров). n < MIN_BARS → z = nan (день не значим)."""
    n = len(r)
    rv = float((r ** 2).sum())
    if n < MIN_BARS or rv <= 0:
        return rv, np.nan, np.nan, np.nan
    a = np.abs(r)
    bv = (math.pi / 2) * (n / (n - 1)) * float((a[1:] * a[:-1]).sum())
    q = a ** (4 / 3)
    tp = n * MU43 ** -3 * (n / (n - 2)) * float((q[2:] * q[1:-1] * q[:-2]).sum())
    if bv <= 0:
        return rv, bv, tp, np.nan
    z = ((rv - bv) / rv) / math.sqrt(THETA * max(1.0, tp / bv ** 2) / n)
    return rv, bv, tp, z


def jump_share(rv: float, bv: float, z: float) -> float:
    """s = max(1 − BV/RV, 0), если z > Z_CRIT, иначе 0 (z = nan — не значим)."""
    return float(max(1.0 - bv / rv, 0.0)) if (z == z and z > Z_CRIT) else 0.0


def daily(ticker: str, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    """Таблица дней бумаги: date, n, rv_m10, bv, tp, z, s. Доходности — разности ln close подряд (как в k6c_gate.py)."""
    b = pd.read_parquet(BARS / f"{ticker}.parquet") if bars is None else bars
    b = b[b["begin"] <= CUT]
    assert b["begin"].max() <= CUT
    lr = np.log(b["close"].to_numpy(dtype=float))
    r = np.r_[np.nan, np.diff(lr)]
    day = b["begin"].dt.normalize().to_numpy()
    rows = []
    for d, ix in pd.Series(np.arange(len(b))).groupby(day, sort=True):
        x = r[ix.to_numpy()]
        x = x[np.isfinite(x)]
        rv, bv, tp, z = day_stats(x)
        rows.append((pd.Timestamp(d), len(x), rv, bv, tp, z, jump_share(rv, bv, z) if bv == bv else 0.0))
    return pd.DataFrame(rows, columns=["date", "n", "rv_m10", "bv", "tp", "z", "s"])


def share_for_panel(p: pd.DataFrame) -> np.ndarray:
    """Доля s для каждой строки панели p (ключ бумага+дата). Расхождение набора дней — отказ (карточка: «число дней»)."""
    out = np.zeros(len(p))
    for t, ix in p.groupby("ticker", sort=False).indices.items():
        d = daily(t)
        m = pd.DataFrame({"date": p["date"].to_numpy()[ix]}).merge(d[["date", "s"]], on="date", how="left", validate="one_to_one")
        if m["s"].isna().any():
            raise ValueError(f"{t}: {int(m['s'].isna().sum())} дней панели без M10-дня")
        out[ix] = m["s"].to_numpy()
    return out
