"""Р4-V п.1: независимая реализация D1-прохода (гребневая QLIKE-поправка над B0 = L + оператор S) по описанию спецификации.
Вход: ряд parquet (rv, tp, f_L), склад состояний (xD). Сравнение с f_F, f_D1r. Без импорта модулей gl3v."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
d = pd.read_parquet(R + "data/regen/gl3v/T4/T4C3H1.full_h1_O.parquet")
w = pd.read_parquet(R + "data/regen/gl3v/T4/C1_m10_tables.full.parquet", columns=["date", "ticker", "xD", "xDr"])
w["date"] = pd.to_datetime(w["date"])
print("склад: строк", len(w), "строк с датой ≥ 2026:", int((w.date >= "2026-01-01").sum()), "дубли", int(w.duplicated(["date", "ticker"]).sum()),
      "NaN xD", int(w.xD.isna().sum()))
w = w[w.date < "2026-01-01"]
m = d.merge(w, on=["date", "ticker"], how="left", validate="1:1")
print("строк без строки склада:", int(m.xD.isna().sum()), "из них xDr NaN", int(m.xDr.isna().sum()))
nos = m[m.xD.isna()]
print("без состояния по годам:", nos.groupby(nos.date.dt.year).size().to_dict())
print("без состояния: дат", nos.date.nunique(), " бумаг", nos.ticker.nunique())
print("дат где нет состояния ни у одной бумаги:", int((nos.groupby("date").size() == 17).sum()))
# даты в кадре, которых нет в складе по всем бумагам: что это за дни
alld = set(m.date)
print("дат в кадре", len(alld), "дат в складе (≤2025)", w.date.nunique())
dow = nos.date.dt.dayofweek.value_counts().sort_index().to_dict()
print("дни недели строк без состояния (0=пн):", dow)

ZC, LAM = 4.0, 1e-3


def fit_ridge(X, U):
    pen = np.r_[0.0, np.ones(X.shape[1] - 1)]
    def f(g):
        h = X @ g; e = U * np.exp(-h)
        return float(np.mean(e + h) + LAM * np.sum(pen * g ** 2)), X.T @ (1.0 - e) / len(U) + 2 * LAM * pen * g
    g0 = np.zeros(X.shape[1]); g0[0] = np.log(np.mean(U))
    r = minimize(lambda g: f(g)[0], g0, jac=lambda g: f(g)[1], method="L-BFGS-B", options=dict(maxiter=1000, ftol=1e-12, gtol=1e-9))
    return r.x


def walk(col):
    x = m[col].to_numpy(float); ok = np.isfinite(x)
    y = m.rv.to_numpy(float); lf0 = np.log(m.f_L.to_numpy(float))
    out = lf0.copy()
    ym = m.date.dt.to_period("M")
    tp = m.tp.to_numpy("datetime64[ns]")
    for per in sorted(ym.unique()):
        te = np.flatnonzero((ym == per).to_numpy())
        start = np.datetime64(per.start_time)
        tr = np.flatnonzero((tp < start) & ok)       # t⁺ ≤ конца предыдущего месяца, только строки с состоянием
        if m.date.to_numpy()[tr].size == 0 or len(np.unique(m.date.to_numpy()[tr])) < 252:
            continue
        xt = x[tr]
        mu, sd = np.nanmean(xt), np.nanstd(xt, ddof=1)
        z = lambda v: np.nan_to_num(np.clip((v - mu) / sd, -ZC, ZC), nan=0.0) if sd > 0 else np.zeros_like(v)
        Xt = np.c_[np.ones(len(tr)), z(xt)]
        g = fit_ridge(Xt, y[tr] / np.exp(lf0[tr]))
        ht = Xt @ g
        Xr = np.c_[np.ones(len(te)), z(x[te])]
        hr = Xr @ g
        lo, hi = ht.min(), ht.max()
        k = np.log(np.mean(np.exp(np.clip(ht, lo, hi))))
        lnA = np.clip(hr, lo, hi) - k
        out[te] = np.where(ok[te], lf0[te] + lnA, lf0[te])
    return np.exp(out)


for col, name in (("xD", "f_F"), ("xDr", "f_D1r")):
    f = walk(col)
    rel = np.abs(f / m[name].to_numpy() - 1)
    print(col, "→", name, "max |rel diff|", float(rel.max()), " строк с diff>1e-6:", int((rel > 1e-6).sum()), " >1e-9:", int((rel > 1e-9).sum()))
    q = lambda ff: ff
    # M17 из моего ряда
    ql = m.rv / f - np.log(m.rv / f) - 1
    print("   M17 моего ряда", float(ql.groupby(m.ticker).mean().mean()))
