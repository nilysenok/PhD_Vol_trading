"""Р4-V п.1: независимый пересчёт М17 гибрида h1 full шкалы О из ряда parquet (без импорта модулей gl3v)."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
d = pd.read_parquet(R + "data/regen/gl3v/T4/T4C3H1.full_h1_O.parquet")
S = ["F", "B0", "H", "X", "L", "D1r", "C1k"]
print("строк", len(d), "дат", d.date.nunique(), "бумаг", d.ticker.nunique(), "дубли ключа", d.duplicated(["date", "ticker"]).sum())
print("date min/max", d.date.min(), d.date.max(), "tp max", d.tp.max(), "rv<=0", (d.rv <= 0).sum())
print("NaN/inf в рядах", int((~np.isfinite(d[["rv"] + ["f_" + s for s in S]].to_numpy())).sum()))
print("tp<=date", (d.tp <= d.date).sum(), "tp>2025-12-31", (d.tp > "2025-12-31").sum())
print("B0==L побитно", bool((d.f_B0 == d.f_L).all()), "строк F==B0", int((d.f_F == d.f_B0).sum()))
for s in S:
    f = d["f_" + s]
    d["q_" + s] = d.rv / f - np.log(d.rv / f) - 1
d["year"] = d.date.dt.year


def m17(x, cols):
    return x.groupby("ticker")[cols].mean().mean()


def d1(x, cols):
    return x.groupby("year")[cols].mean().mean()


qc = ["q_" + s for s in S]
M = m17(d, qc); print("M17 full\n", M.round(5))
M2 = m17(d[d.year != 2022], qc); print("M17 без 2022\n", M2.round(5))
D1 = d1(d, qc); print("D1\n", D1.round(5))
base = {"L": "q_L", "X": "q_X", "H": "q_H"}
for k, c in [("goal", None)]:
    print("vs goal 0.3 %", ((M / 0.3 - 1) * 100).round(3).to_dict())
for k, c in base.items():
    print("F vs", k, "%", round((M["q_F"] / M[c] - 1) * 100, 3), " B0 vs", k, round((M["q_B0"] / M[c] - 1) * 100, 3))
print("годы F<H,X,L")
Y = d.groupby("year")[qc].mean()
Y["F<H"] = Y.q_F < Y.q_H; Y["F<X"] = Y.q_F < Y.q_X; Y["F<L"] = Y.q_F < Y.q_L
print(Y.round(5)); print(Y[["F<H", "F<X", "F<L"]].sum().to_dict())
T = d.groupby("ticker")[qc].mean()
for k in "HXL":
    print("бумаг F лучше", k, int((T.q_F < T["q_" + k]).sum()), "хуже", int((T.q_F > T["q_" + k]).sum()))
# DM по D_t: D_t = sum_i d_it/(17 n_i), NW Bartlett, лаг h-1+ceil(4(T/100)^(2/9)), HLN, односторонний
from math import ceil, sqrt, erf


def tcdf(t, df):
    # регуляризованная неполная бета через численное интегрирование (без scipy)
    xs = np.linspace(-60, t, 400001)
    pdf = np.exp(-(df + 1) / 2 * np.log1p(xs ** 2 / df))
    c = np.exp(np.lgamma(0) if False else 0)
    from math import lgamma, pi
    c = np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    return float(np.trapezoid(pdf * c, xs))


def dm(a, b, h=1):
    g = d.groupby("ticker")["date"].transform("size")
    dd = (d["q_" + b] - d["q_" + a]) / (17 * g)   # >0 : a лучше
    D = dd.groupby(d.date).sum().sort_index()
    T_ = len(D); L = h - 1 + ceil(4 * (T_ / 100) ** (2 / 9))
    x = D.to_numpy() - D.mean()
    g0 = (x @ x) / T_
    v = g0 + 2 * sum((1 - l / (L + 1)) * (x[l:] @ x[:-l]) / T_ for l in range(1, L + 1))
    se = sqrt(v / T_)
    t = D.mean() / se
    hln = sqrt((T_ + 1 - 2 * h + h * (h - 1) / T_) / T_)
    th = t * hln
    return dict(T=T_, L=L, sumD=float(D.sum()), t=t, t_hln=th, p1_hln=1 - tcdf(th, T_ - 1))


for k in "HXL":
    print("DM F vs", k, dm("F", k))
