"""Независимая реализация слоёв «срез» и «пол» по тексту карточек H22-2/4/5 (без импорта lgbm_h22a и diag_h22).
Стиль намеренно иной, чем у автора: цикл по датам и сортировка по t⁺, никаких bincount/searchsorted.
Читает только dev (date <= 2021-12-31); full не открывается."""
from __future__ import annotations

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/"
PANEL = ROOT + "moex_volatility/data/features/features_all.parquet"
T3 = ROOT + "data/regen/gl3v/T3/"
CUT = pd.Timestamp("2021-12-31")
H = 22
GW = [0, .125, .25, .375, .5, .625, .75, .875, 1.0]
GK = [0, .25, .5, .625, .75, .875, 1.0, 1.25, 1.5, 2.0]
TICK = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]


def ql(y, f):
    r = y / f
    return r - np.log(r) - 1.0


def read_panel():
    import pyarrow.dataset as ds
    t = ds.dataset(PANEL).to_table(columns=["date", "ticker", "rv"], filter=ds.field("date") <= CUT.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    assert t["date"].max() <= CUT
    return t[t["ticker"].isin(TICK)].sort_values(["ticker", "date"]).reset_index(drop=True)


def read_f(rel):
    assert "full" not in rel
    d = pd.read_parquet(T3 + rel)
    d["date"] = pd.to_datetime(d["date"])
    assert d["date"].max() <= CUT
    return d


def anchors(P, minobs=126):
    """Якоря СТРОГО по день d включительно, окно — последние N строк панели своей бумаги (сессии бумаги)."""
    out = []
    for t, g in P.groupby("ticker", sort=False):
        rv = g["rv"].to_numpy(float)
        n = len(rv)
        am = np.full(n, np.nan)
        ag = np.full(n, np.nan)
        tp = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
        dts = g["date"].to_numpy("datetime64[ns]")
        for i in range(n):
            w = rv[max(0, i - 251): i + 1]
            w = w[np.isfinite(w)]
            if len(w) >= minobs:
                am[i] = w.mean()
            w = rv[max(0, i - 503): i + 1]
            w = w[np.isfinite(w) & (w > 0)]
            if len(w) >= minobs:
                ag[i] = np.exp(np.log(w).mean())
            if i + H < n:
                tp[i] = dts[i + H]
        out.append(pd.DataFrame({"date": g["date"].to_numpy(), "ticker": t, "am": am, "ag": ag, "tp": tp}))
    return pd.concat(out, ignore_index=True)


def frame(P, F, A=None):
    """Кадр: ключи F, цель rv файла, t⁺ и якоря из панели."""
    A = anchors(P) if A is None else A
    D = F.merge(A, on=["date", "ticker"], how="left", validate="one_to_one")
    D = D[D["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    return D


def pit_pick(D, cand_fn, grid, nmin=60):
    """Для каждой даты d: значение сетки с минимальной суммой QLIKE пар с t⁺ <= d (ничья — первое = меньшее)."""
    dates = np.sort(D["date"].unique())
    ok = D["tp"].notna().to_numpy()
    tpv = D["tp"].to_numpy("datetime64[ns]")
    y = D["rv"].to_numpy(float)
    losses = np.column_stack([ql(y, cand_fn(v)) for v in grid])
    order = np.argsort(np.where(ok, tpv, np.datetime64("2200-01-01")), kind="stable")
    tps = tpv[order]
    L = losses[order]
    nvalid = int(ok.sum())
    cs = np.vstack([np.zeros(len(grid)), np.cumsum(L, axis=0)])
    res = {}
    for d in dates:
        n = int(np.sum(tps[:nvalid] <= d))   # перебор, не searchsorted
        if n < nmin:
            res[d] = 0.0
        else:
            res[d] = grid[int(np.argmin(cs[n]))]
    return D["date"].map(res).to_numpy(float)


def slice_(D, f, w, la_col="la"):
    f = np.asarray(f, float)
    out = f.copy()
    la = D[la_col].to_numpy(float)
    lf = np.log(f)
    w = np.broadcast_to(np.asarray(w, float), f.shape)
    for d, ix in D.groupby("date").indices.items():
        fin = np.isfinite(la[ix])
        if fin.sum() < 12:
            continue
        j = ix[fin]
        mk, ma = lf[j].mean(), la[j].mean()
        out[j] = np.exp(lf[j] + w[j] * ((la[j] - ma) - (lf[j] - mk)))
    out = np.where(w == 0, f, out)
    return out


def floor_(f, k, g):
    g = np.nan_to_num(np.asarray(g, float), nan=0.0)
    return np.maximum(f, np.asarray(k, float) * g)


def S1(D, f, g=None):
    g = D["ag"].to_numpy() if g is None else g
    k = pit_pick(D, lambda v: floor_(f, v, g), GK)
    return floor_(f, k, g), k


def S2(D, f, la_col="la", grid=GW):
    w = pit_pick(D, lambda v: slice_(D, f, v, la_col), grid)
    return slice_(D, f, w, la_col), w


def S3(D, f):
    s2, w = S2(D, f)
    s3, k = S1(D, s2)
    return s3, w, k


def prep(D):
    D = D.copy()
    D["la"] = np.log(D["am"])
    return D
