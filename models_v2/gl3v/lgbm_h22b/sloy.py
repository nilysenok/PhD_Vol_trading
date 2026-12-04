"""H22B: срез H22-5 (сравнение) и метрики эффекта. Срез — по формуле карточки H22-5, свой код (модуль H22A не используется).

ln F = M_d + (1−w)(ln F3 − M_d) + w(ln m252 − A_d); w — PIT по закрытым парам (t⁺ ≤ d) из сетки GW; < MINP пар — w = 0; дата < 12 бумаг — как F3.
D — кадр dev: date, ticker, rv, f (F3), tp, lm252.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats

NMIN, MINP, H = 12, 60, 22
GW = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


def ql(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def xs_ln(D: pd.DataFrame, w) -> pd.Series:
    """ln F среза при весе w (число или массив по строкам)."""
    lf = np.log(D["f"])
    mk = lf.groupby(D["date"]).transform("mean")
    la = D["lm252"]
    ia = (la - la.groupby(D["date"]).transform("mean")).fillna(lf - mk)
    out = mk + (1 - w) * (lf - mk) + w * ia
    return out.where(D.groupby("date")["ticker"].transform("count") >= NMIN, lf)


def pit_w(D: pd.DataFrame) -> np.ndarray:
    """w дня d — минимум суммы QLIKE по парам с t⁺ ≤ d (нестрого по дате d); < MINP пар — 0."""
    d, tp = D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]")
    o = np.argsort(tp, kind="stable")
    n = np.searchsorted(tp[o], d, side="right")
    assert (tp[o][np.maximum(n, 1) - 1][n > 0] <= d[n > 0]).all()
    C = np.column_stack([np.concatenate([[0.0], np.cumsum(ql(D["rv"], np.exp(xs_ln(D, v)))[o])])[n] for v in GW])
    return np.where(n >= MINP, np.array(GW)[np.argmin(C, axis=1)], 0.0)


def slice_f(D: pd.DataFrame) -> np.ndarray:
    return np.exp(xs_ln(D, pit_w(D)).to_numpy())


def row(D: pd.DataFrame, fb, fc, years=range(2017, 2022)) -> dict:
    """Эффект кандидата fc против базы fb (М17, шкала О): %, по годам, лет лучше, худший год, бумаг лучше, NW-DM p1."""
    m = D["date"].dt.year.isin(list(years)).to_numpy()
    L = D.loc[m, ["date", "ticker", "rv"]].copy()
    L["year"], L["_b"], L["_c"] = L["date"].dt.year, ql(D["rv"][m], np.asarray(fb)[m]), ql(D["rv"][m], np.asarray(fc)[m])
    mb, mc = L.groupby("ticker")["_b"].mean(), L.groupby("ticker")["_c"].mean()
    by = (1 - L.groupby("year")["_c"].mean() / L.groupby("year")["_b"].mean()) * 100
    p = float(stats.dm(L, "_b", "_c", H)["nw"]["p1"]) if not np.allclose(np.asarray(fb)[m], np.asarray(fc)[m]) else float("nan")
    out = {"M17_base": mb.mean(), "M17": mc.mean(), "effect_pct": 100 * (1 - mc.mean() / mb.mean())}
    out.update({f"y{y}_pct": float(by[y]) for y in by.index})
    out.update({"years_better": int((by > 0).sum()), "n_years": len(by), "worst_year_pct": float(by.min()),
                "tickers_better": int((mc < mb).sum()), "n_tickers": len(mc), "dm_p1": p})
    return out
