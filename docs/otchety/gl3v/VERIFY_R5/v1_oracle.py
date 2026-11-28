"""G1: оракулы DX5 (б), (в), (г), (д1) — своя реализация. Сравнение с T4/DX5/DX5_ORACLE.csv. Один процесс."""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5")
import vr5  # noqa: E402

R = vr5.ROOT
ORDER = ("HAR-J", "HAR-C", "XGBoost", "LightGBM", "GRU", "LSTM")


def load_table(h, with_hybrid):
    ex = vr5.fix_exact(h)
    comps = {}
    for n in ORDER:
        if n in ex:
            comps[n] = vr5.component(ex[n][2])
        elif n in ("GRU", "LSTM"):
            comps[n] = vr5.component([f"data/regen/gl3v/KAL/KAL.{n}.KL1.full.h{h}.parquet"])
    if with_hybrid:
        comps["Гибрид"] = vr5.hybrid_h1()
    T = None
    for n, c in comps.items():
        c = c.rename(columns={"lnF": "lnF_" + n})[["date", "ticker", "rv", "lnF_" + n]]
        if T is None:
            T = c
        else:
            T = T.merge(c, on=["date", "ticker"], how="inner", suffixes=("", "_x"))
            assert np.allclose(T["rv"], T["rv_x"], rtol=1e-9, atol=0)
            T = T.drop(columns="rv_x")
    T["year"] = T["date"].dt.year
    T["dev"] = pd.MultiIndex.from_frame(T[["date", "ticker"]]).isin(vr5.dev_keys(h))
    return T.sort_values(["ticker", "date"]).reset_index(drop=True), list(comps)


# ---- режимы (PIT) --------------------------------------------------------------------------------------------------
def month_thresholds(dates, x, qs, min_n=500):
    ms = dates.dt.to_period("M").dt.to_timestamp()
    ok = np.isfinite(x)
    out = np.full((len(x), len(qs)), np.nan)
    for m in ms.unique():
        past = ok & (dates < m).to_numpy()
        if past.sum() >= min_n:
            out[(ms == m).to_numpy()] = np.quantile(x[past], qs)
    return out


def lab(x, thr):
    k = thr.shape[1]
    mid = k // 2 if k > 1 else 0
    r = (x[:, None] > thr).sum(axis=1)
    r = np.where(np.isnan(thr[:, 0]), mid, r)
    return np.where(np.isfinite(x), r, mid).astype(int)


def regimes(T):
    P = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv_m", "jump_lag1", "rv_d"],
                        filters=[("date", "<=", vr5.LAST)])
    P["date"] = pd.to_datetime(P["date"])
    P = P[P["ticker"].isin(vr5.TICKERS) & (P["date"] <= vr5.LAST)].sort_values(["ticker", "date"]).reset_index(drop=True)
    rvm, rvd, j = P["rv_m"].to_numpy(float), P["rv_d"].to_numpy(float), P["jump_lag1"].to_numpy(float)
    ln_sig = np.log(np.where(rvm > 0, rvm, np.nan))
    js = np.where(rvd > 0, np.clip(j, 0, None) / np.where(rvd > 0, rvd, 1.0), np.nan)
    P["sig"] = lab(ln_sig, month_thresholds(P["date"], ln_sig, (1 / 3, 2 / 3)))
    P["jmp"] = lab(js, month_thresholds(P["date"], js, (0.75,)))
    m = T[["date", "ticker"]].merge(P[["date", "ticker", "sig", "jmp"]], on=["date", "ticker"], how="left")
    sig, jmp = m["sig"].fillna(1).astype(int), m["jmp"].fillna(0).astype(int)
    return (2 * sig + jmp).to_numpy()


# ---- оракулы -------------------------------------------------------------------------------------------------------
def fit(lnrv, X, w):
    k = X.shape[1]
    if k == 1:
        return np.ones(1)

    def mx(a):
        out = np.zeros(X.shape[0])
        for i in range(k):
            out = out + X[:, i] * a[i]
        return out

    def f(a):
        x = lnrv - mx(a)
        return float(np.sum(w * (np.exp(x) - x - 1)))

    def g(a):
        x = lnrv - mx(a)
        u = w * (np.exp(x) - 1)
        return -np.array([np.sum(X[:, i] * u) for i in range(k)])
    best = None
    for s in [np.full(k, 1.0 / k)] + [np.eye(k)[i] for i in range(k)]:
        r = minimize(f, s, jac=g, method="SLSQP", bounds=[(0, 1)] * k, constraints=({"type": "eq", "fun": lambda a: a.sum() - 1, "jac": lambda a: np.ones(k)},),
                     options={"ftol": 1e-13, "maxiter": 300})
        a = np.clip(r.x, 0, 1)
        a /= a.sum()
        if best is None or f(a) < f(best) - 1e-15:
            best = a
    return best


def grp_fit(lnrv, X, w, g):
    lnf = np.zeros(len(lnrv))
    for lab_ in np.unique(g):
        m = g == lab_
        a = fit(lnrv[m], X[m], w[m] / w[m].sum())
        lnf[m] = sum(X[m][:, i] * a[i] for i in range(X.shape[1]))
    return lnf


def level(lnrv, lnf, w, g):
    r = np.exp(lnrv - lnf)
    out = np.zeros(len(r))
    for lab_ in np.unique(g):
        m = g == lab_
        out[m] = np.log(np.sum(w[m] * r[m]) / np.sum(w[m]))
    return out


def oracle_values(S, names):
    lnrv = np.log(S["rv"].to_numpy(float))
    X = S[["lnF_" + n for n in names]].to_numpy(float)
    tk = S["ticker"].to_numpy()
    w = vr5.row_w(tk)
    M = lambda lnf: float(np.sum(w * vr5.qlike(lnrv, lnf)))  # noqa: E731
    comp = [M(X[:, i]) for i in range(X.shape[1])]
    lb = grp_fit(lnrv, X, w, np.zeros(len(S), int))
    lc = grp_fit(lnrv, X, w, tk)
    lg = grp_fit(lnrv, X, w, S["reg"].to_numpy())
    ld1 = lg + level(lnrv, lg, w, S["year"].to_numpy())
    return {"best": min(comp), "comp": dict(zip(names, comp)), "b": M(lb), "c": M(lc), "g": M(lg), "d1": M(ld1)}


KEY = {"b": "(б) лучший постоянный выпуклый вес", "c": "(в) вес по бумаге", "g": "(г) вес по режиму σ×скачок (PIT-пороги)",
       "d1": "(д1) (г) + идеальная калибровка уровня по году", "best": "лучший одиночный компонент"}


def main():
    ref = pd.read_csv(R + "docs/otchety/gl3v/T4/DX5/DX5_ORACLE.csv")
    rows = []
    for h in (1, 22):
        for label, hyb in (("компоненты", False), ("компоненты+гибрид", True)):
            if hyb and h != 1:
                continue
            T, nm = load_table(h, hyb)
            T["reg"] = regimes(T)
            names = [n for n in nm if n != "Гибрид"] if not hyb else nm
            T["reg"] = T["reg"]
            for win in ("dev", "full"):
                S = T[T["dev"]] if win == "dev" else T
                v = oracle_values(S, names)
                for k, nmk in KEY.items():
                    a = ref[(ref["h"] == h) & (ref["окно"] == win) & (ref["набор"] == label) & (ref["оракул"] == nmk)]["М17"].iloc[0]
                    rows.append({"h": h, "окно": win, "набор": label, "оракул": nmk, "строк": len(S), "автор": a, "мой": v[k], "разн": v[k] - a})
                if label == "компоненты":
                    print(h, win, "строк", len(S), "М17 компонентов", {k: round(x, 4) for k, x in v["comp"].items()}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(vr5.OUT + "v1_result.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(out.to_string())
    print("max |разн| =", out["разн"].abs().max())


if __name__ == "__main__":
    main()
