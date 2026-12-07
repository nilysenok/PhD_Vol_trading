"""К8-П1: независимая реализация опоры П1 (K14) и П2 (K14+) по карточке К8 п. 2 и ITOG.md разд. 1. Код листов st25_* не импортируется.
Панель читается прямо из features_all.parquet (даты ≤ 27.02.2026 по правилу пакета; опора считается для дат ≤ 31.12.2025, цели — по строкам панели до 27.02.2026)."""
from __future__ import annotations

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb"
FEAT = ROOT + "/moex_volatility/data/features/features_all.parquet"
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
LAM, LAGS, WIN_M, KUP, NMIN = 0.625, (5, 6, 8, 10, 12), 62, 1.25, 100
LN5 = np.log(5.0)
RAW = ["date", "ticker", "rv", "close", "jump", "rsv_neg", "volume"]


def with_targets(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        df[f"y{h}"] = g["rv"].shift(-h)
        df[f"tp{h}"] = g["date"].shift(-h)
    return df


def load_panel() -> pd.DataFrame:
    df = pd.read_parquet(FEAT, columns=RAW)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] <= "2026-02-27") & df["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = with_targets(df)
    return df[df["date"] <= "2025-12-31"].reset_index(drop=True)


def extra_cols(rv, neg, vol):
    """sn0 = rsv_neg/rv (rv>0, оба конечны, иначе 0,5); v0 = ln объёма − ln среднего объёма за 22 строки (min_periods=1), 0 при непригодных."""
    okr = np.isfinite(rv) & (rv > 0) & np.isfinite(neg)
    with np.errstate(all="ignore"):
        sn = np.where(okr, neg / np.where(okr, rv, 1.0), 0.5)
    sn = np.where(np.isfinite(sn), sn, 0.5)
    vm = pd.Series(vol).rolling(22, min_periods=1).mean().to_numpy()
    okv = np.isfinite(vol) & (vol > 0) & np.isfinite(vm) & (vm > 0)
    with np.errstate(all="ignore"):
        v0 = np.where(okv, np.log(np.where(okv, vol, 1.0)) - np.log(np.where(okv, vm, 1.0)), 0.0)
    return sn, np.where(np.isfinite(v0), v0, 0.0)


def ticker_block(d: pd.DataFrame, h: int, variant: str) -> dict:
    n = len(d)
    rv, jump, close = d["rv"].to_numpy(float), d["jump"].to_numpy(float), d["close"].to_numpy(float)
    rvp = pd.Series(np.where(rv > 0, rv, np.nan)).ffill()
    cols = [rvp.to_numpy(), rvp.rolling(5).mean().to_numpy(), rvp.rolling(22).mean().to_numpy(), jump]
    js = pd.Series(jump)
    cols += [js.shift(k).to_numpy() for k in LAGS]
    raw = np.column_stack(cols)
    ok = np.isfinite(raw).all(axis=1)
    X = np.clip(np.nan_to_num(raw), 0, None) ** LAM
    if variant == "p2":
        sn, v0 = extra_cols(rv, d["rsv_neg"].to_numpy(float), d["volume"].to_numpy(float))
        X = np.column_stack([X, sn, v0])
    y = d[f"y{h}"].to_numpy(float)
    tp = d[f"tp{h}"].to_numpy("datetime64[ns]")
    yt = np.clip(np.where(np.isfinite(y), y, 1.0), 0, None) ** LAM
    prev = np.r_[np.nan, close[:-1]]
    with np.errstate(all="ignore"):
        dday = np.abs(np.log(close / prev)) > LN5
    flag = np.zeros(n, bool)
    for j in np.flatnonzero(dday):
        flag[j:j + 22] = True
        if j - h >= 0:
            flag[j - h] = True
    valid = ok & np.isfinite(y) & ~np.isnat(tp) & ~flag
    return dict(X=X, ok=ok, yt=yt, tp=tp, valid=valid, dates=d["date"].to_numpy("datetime64[ns]"))


def fit_predict(B: dict, tr: np.ndarray, te: np.ndarray, variant: str):
    X, yt = B["X"], B["yt"]
    Z = np.column_stack([X[tr], np.ones(tr.sum())])
    b, _, rank, _ = np.linalg.lstsq(Z, yt[tr], rcond=None)
    if rank < Z.shape[1]:
        return None
    Xt = X[te].copy()
    if variant == "p2":
        Xt[:, -1] = np.clip(Xt[:, -1], X[tr, -1].min(), X[tr, -1].max())
    with np.errstate(all="ignore"):
        z = np.column_stack([Xt, np.ones(te.sum())]) @ b
    ytr = yt[tr]
    bad = ~np.isfinite(z) | (z < ytr.min()) | (z > KUP * ytr.max())
    z = np.where(bad, ytr.mean(), z)
    f = np.clip(np.clip(z, 0, None) ** (1 / LAM), 1e-10, None)
    return f, bad, b


def build(df: pd.DataFrame, h: int, variant: str) -> pd.DataFrame:
    """Кадр (ticker, date, f, opora, repl, yakor, pravilo, n_par) в порядке строк df (отсортирован по бумаге и дате)."""
    N = len(df)
    f, repl, npar = np.full(N, np.nan), np.zeros(N, bool), np.zeros(N, np.int64)
    rule = np.full(N, "net", dtype=object)
    yr = df["date"].dt.year.to_numpy()
    for t, ix in df.groupby("ticker", sort=False).indices.items():
        B = ticker_block(df.iloc[ix], h, variant)
        yy = yr[ix]
        for Y in np.unique(yy):
            D = np.datetime64(pd.Timestamp(int(Y), 1, 1))
            hi = np.datetime64(pd.Timestamp(int(Y) - 1, 1, 1))
            lo = np.datetime64(pd.Timestamp(int(Y) - 1, 1, 1) - pd.DateOffset(months=WIN_M))
            te = (yy == Y) & B["ok"]
            if not te.any():
                continue
            m1 = B["valid"] & (B["dates"] >= lo) & (B["dates"] < hi) & (B["tp"] < D)
            m2 = B["valid"] & (B["tp"] < D)
            for name, m in (("k14", m1), ("rannij", m2)):
                if m.sum() < NMIN:
                    continue
                r = fit_predict(B, m, te, variant)
                if r is None:
                    continue
                rows = ix[te]
                f[rows], repl[rows], rule[rows], npar[rows] = r[0], r[1], name, int(m.sum())
                break
    with np.errstate(all="ignore"):
        op = np.log(f)
    return pd.DataFrame({"ticker": df["ticker"].to_numpy(), "date": df["date"].to_numpy(), "f": f, "opora": op, "repl": repl,
                         "yakor": yr.astype(np.int64), "pravilo": rule.astype(str), "n_par": npar})
