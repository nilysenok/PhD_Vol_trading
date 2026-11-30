"""VERIFY_C10: h22 — DIR22, HD22, HD22L, HD22p, к1 (свой код по карточке `C10_CARD_h22.md` разд. 1, 3 и докстрингам модулей автора)."""
import numpy as np
import pandas as pd

import v10_core as C

H, WIN, SH = 22, 22, 252
GRID = np.linspace(0.0, 1.0, 21)


def frame22(scope):
    if scope == "dev":
        key, m22, _ = C.c8_unit(22)
        k5, b5, _ = C.c8_unit(5)
        key, k5 = key.copy(), k5.copy()
    else:
        d = C.c8_full(22)
        key, m22 = d[["date", "ticker", "y", "tp"]].reset_index(drop=True), d["lnf"].to_numpy(float)
        d5 = C.c8_full(5)
        k5, b5 = d5[["date", "ticker", "y", "tp"]], d5["lnf"].to_numpy(float)
    p5, ok = C.C9.join_by_date(key, k5, b5, m22)
    b0 = (2.0 * m22 + p5) / 3.0
    return dict(scope=scope, key=key, tk=C.codes(key["ticker"]), d=key["date"].to_numpy("datetime64[ns]"), tp=key["tp"].to_numpy("datetime64[ns]"),
                y=key["y"].to_numpy(float), m22=np.asarray(m22, float), p5=p5, b0=b0, n_in=int(ok.sum()))


def panel_rv():
    p = pd.read_parquet(C.FEAT, columns=["date", "ticker", "rv"], filters=[("date", "<=", C.END)])
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["ticker"].isin(C.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    bad = ~(p["rv"] > 0)
    p["rvx"] = p["rv"].where(~bad).groupby(p["ticker"]).ffill()
    return p


def dir22(years):
    p = panel_rv()
    W = np.full((len(p), WIN), np.nan)
    r_all = p["rvx"].to_numpy()
    for _, idx in p.groupby("ticker", sort=False).indices.items():
        idx = np.asarray(idx)
        r = r_all[idx]
        for j in range(WIN - 1, len(idx)):
            W[idx[j]] = r[j - WIN + 1: j + 1]
    X = np.column_stack([np.log(W[:, -1]), np.log(W[:, -5:].mean(1)), np.log(W[:, -22:].mean(1))])
    g = p.groupby("ticker", sort=False)
    yr = g["rv"].shift(-H).to_numpy()
    yh = np.where(yr > 0, yr, np.nan)
    tph = g["date"].shift(-H).to_numpy()
    tk = pd.factorize(p["ticker"], sort=True)[0]
    dt = p["date"].to_numpy()
    out = np.full(len(p), np.nan)
    for Y in years:
        jan = np.datetime64(f"{Y}-01-01")
        te = (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        tr = np.isfinite(X).all(1) & np.isfinite(yh) & (tph < jan)
        b, a = fit_within(X, np.log(yh), tk, tr)
        av = np.array([a.get(s, np.nan) for s in tk])
        lnf = av + X @ b
        out[te] = (lnf + level(yh, lnf, tk, tr))[te]
    return pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "dir": out})


def fit_within(X, yl, tk, tr):
    Xd, yd, t = X[tr].copy(), yl[tr].copy(), tk[tr]
    mx, my = {}, {}
    for s in np.unique(t):
        r = t == s
        mx[s], my[s] = Xd[r].mean(0), yd[r].mean()
        Xd[r] -= mx[s]
        yd[r] -= my[s]
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    return b, {s: my[s] - mx[s] @ b for s in mx}


def level(y, lnf, tk, tr):
    t = tk[tr]
    w = 1.0 / pd.Series(t).map(pd.Series(t).value_counts()).to_numpy()
    ok = np.isfinite(lnf[tr]) & np.isfinite(y[tr])
    r = (y[tr] / np.exp(lnf[tr]))[ok]
    r = np.minimum(r, np.quantile(r, 0.99))
    return float(np.log(np.sum(w[ok] * r) / w[ok].sum()))


def _q(y, lnf):
    r = y / np.exp(lnf)
    return r - np.log(r) - 1.0


def _m17(q, tk):
    s, n = np.bincount(tk, q), np.bincount(tk)
    return float((s[n > 0] / n[n > 0]).mean())


def kappa(d, tp, tk, y, la, lb, min_dates=252, pool_shift_days=0):
    ok = np.isfinite(la) & np.isfinite(lb)
    per = d.astype("datetime64[M]")
    w = np.zeros(len(y))
    for P in np.unique(per):
        start = P.astype("datetime64[ns]") + np.timedelta64(pool_shift_days, "D")
        pool = ok & (tp < start)
        if len(np.unique(tp[pool])) < min_dates:
            continue
        best, bw = np.inf, 0.0
        for g in GRID:
            v = _m17(_q(y[pool], (1 - g) * la[pool] + g * lb[pool]), tk[pool])
            if v < best:
                best, bw = v, g
        w[per == P] = bw
    return w


def mix(la, lb, w):
    return np.where(np.isfinite(lb) & np.isfinite(la), (1 - w) * la + w * lb, la)


def const_input(fr, years):
    d, tp, tk, y = fr["d"], fr["tp"], fr["tk"], fr["y"]
    out = np.full(len(y), np.nan)
    for Y in years:
        pool = tp < np.datetime64(f"{Y}-01-01")
        te = (d >= np.datetime64(f"{Y}-01-01")) & (d < np.datetime64(f"{Y + 1}-01-01"))
        if not pool.any():
            continue
        mu = np.full(tk.max() + 1, np.nan)
        for t in np.unique(tk[pool]):
            mu[t] = np.log(y[pool & (tk == t)]).mean()
        base = mu[tk]
        out[te] = (base + level(y, base, tk, pool))[te]
    return out


def series22(fr, dirv=None, with_c1k=True, years=None):
    key = fr["key"]
    yrs = range(2017, int(key["date"].max().year) + 1) if years is None else years
    if dirv is None:
        dr = dir22(yrs)
        dirv = key[["date", "ticker"]].merge(dr, on=["date", "ticker"], how="left", validate="one_to_one")["dir"].to_numpy(float)
    d, tp, tk, y, b0 = fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"]
    ser = {"B0": b0, "M22": fr["m22"], "DIR22": dirv}
    k = kappa(d, tp, tk, y, b0, dirv)
    ser["HD22"] = mix(b0, dirv, k)
    diff = np.asarray(dirv, float) - b0
    m = np.zeros(len(diff))
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i], kind="stable")]
        m[i] = pd.Series(diff[i]).shift(1).rolling(SH, min_periods=60).mean().fillna(0.0).to_numpy()
    ser["HD22L"] = b0 + k * m
    sh = C.shifted(np.where(np.isfinite(dirv), dirv, b0), tk, d, SH, fill=b0)
    kp = kappa(d, tp, tk, y, b0, sh)
    ser["HD22p"] = mix(b0, sh, kp)
    if with_c1k:
        ci = const_input(fr, yrs)
        ser["C1k"] = mix(b0, ci, kappa(d, tp, tk, y, b0, ci))
    ser["_kappa"], ser["_kappa_p"] = k, kp
    return ser
