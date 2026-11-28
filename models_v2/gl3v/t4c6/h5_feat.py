"""Р5-C6H5: семь признаков RB «недельная динамика» (карточка C6_CARD_h5.md разд. 3 S1). Только PIT: окна кончаются днём d.

Вход — панель шкалы О (`date, ticker, rv, close, rsv_neg, jump`), по строкам бумаги. RV ≤ 0 или нет значения — NaN в признаке (строка = база), без `ffill` (Д4).
Рынок: M_d — среднее RV бумаг с наблюдением дня d, нужно не меньше MIN_MKT из 17, иначе NaN; M^w, M^m — окна 5 и 22 даты (все нужны).
Без регистрации и счёта (83).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_MKT, W5, W22 = 12, 5, 22
NAMES = ("shape_wm", "d_rvw", "lev_w", "rsv_share", "jump_share", "mkt_wm", "rel_mkt")
PANEL_COLS = ("date", "ticker", "rv", "close", "rsv_neg", "jump")


def _ln(s: pd.Series) -> pd.Series:
    """ln только положительных значений; иначе NaN (без clip и без заполнения)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(s.where(s > 0))


def market(p: pd.DataFrame, min_mkt: int = MIN_MKT) -> pd.DataFrame:
    """По датам: M, Mw, Mm. M_d = среднее RV (> 0) бумаг дня d при n ≥ min_mkt; окна 5 и 22 последних дат ≤ d, все значения нужны."""
    rv = p["rv"].where(p["rv"] > 0)
    wide = rv.groupby([p["date"], p["ticker"]]).first().unstack("ticker").sort_index()
    m = wide.mean(axis=1).where(wide.notna().sum(axis=1) >= min_mkt)
    return pd.DataFrame({"M": m, "Mw": m.rolling(W5, min_periods=W5).mean(), "Mm": m.rolling(W22, min_periods=W22).mean()})


def features(p: pd.DataFrame, min_mkt: int = MIN_MKT) -> pd.DataFrame:
    """7 признаков RB на строках `p` (индекс сохраняется). Внутри бумаги строки упорядочены по дате."""
    miss = [c for c in PANEL_COLS if c not in p.columns]
    if miss:
        raise ValueError(f"панель без столбцов {miss}")
    q = p.sort_values(["ticker", "date"])
    if q.duplicated(["ticker", "date"]).any():
        raise ValueError("дубль (бумага, дата)")
    g = q.assign(rv=q["rv"].where(q["rv"] > 0)).groupby("ticker", sort=False)
    rvw, rvm = g["rv"].transform(lambda x: x.rolling(W5, min_periods=W5).mean()), g["rv"].transform(lambda x: x.rolling(W22, min_periods=W22).mean())
    s5 = lambda col: g[col].transform(lambda x: x.rolling(W5, min_periods=W5).sum())
    lrw = _ln(rvw)
    with np.errstate(divide="ignore", invalid="ignore"):
        cl = np.log(q["close"].where(q["close"] > 0))
    mk = market(q, min_mkt)
    mw, mm = mk["Mw"].reindex(q["date"]).to_numpy(), mk["Mm"].reindex(q["date"]).to_numpy()
    out = pd.DataFrame(index=q.index)
    out["shape_wm"] = lrw - _ln(rvm)
    out["d_rvw"] = lrw - lrw.groupby(q["ticker"], sort=False).shift(W5)
    out["lev_w"] = np.minimum(cl - cl.groupby(q["ticker"], sort=False).shift(W5), 0.0)
    den = s5("rv")
    out["rsv_share"] = s5("rsv_neg") / den.where(den > 0)
    out["jump_share"] = s5("jump") / den.where(den > 0)
    out["mkt_wm"] = pd.Series(np.log(mw) - np.log(mm), index=q.index)
    out["rel_mkt"] = lrw - pd.Series(np.log(mw), index=q.index)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.loc[p.index, list(NAMES)]


def nan_share(f: pd.DataFrame) -> dict:
    """Доля NaN по признакам и доля строк с NaN хотя бы в одном признаке (такие строки = база)."""
    d = {c: float(f[c].isna().mean()) for c in f.columns}
    d["any"] = float(f.isna().any(axis=1).mean())
    return d
