"""Р4-V п.1 (продолжение): М17 по годам, строки F==B0, DM при разных лагах."""
import numpy as np, pandas as pd
from math import ceil, sqrt, lgamma, pi
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
d = pd.read_parquet(R + "data/regen/gl3v/T4/T4C3H1.full_h1_O.parquet")
for s in ["F", "B0", "H", "X", "L"]:
    f = d["f_" + s]; d["q_" + s] = d.rv / f - np.log(d.rv / f) - 1
d["year"] = d.date.dt.year
# М17 по годам (бумага -> среднее 17)
yy = d.groupby(["year", "ticker"])[["q_F", "q_H", "q_X", "q_L"]].mean().groupby("year").mean()
print("М17 по годам\n", yy.round(5))
print("F<H,X,L (М17 года):", (yy.q_F < yy.q_H).sum(), (yy.q_F < yy.q_X).sum(), (yy.q_F < yy.q_L).sum())
# строки F==B0
e = d.f_F == d.f_B0
print("F==B0 побитно:", int(e.sum()), "по годам", d[e].groupby("year").size().to_dict())
print("по бумагам", d[e].groupby("ticker").size().to_dict())
dd = d[e].groupby("date").size()
print("дат где F==B0 по всем 17:", int((dd == 17).sum()), "дат частично:", int(((dd < 17)).sum()))
close = (d.f_F / d.f_B0 - 1).abs()
print("доля |F/B0-1|<1e-6:", float((close < 1e-6).sum()), " |F/B0-1|<1e-3:", int((close < 1e-3).sum()))
print("макс |ln F/B0|", float(np.log(d.f_F / d.f_B0).abs().max()))
# даты без F!=B0: подряд
full = dd[dd == 17].index
print("первые/последние даты полностью F==B0:", list(full[:5]), list(full[-5:]))
print("кол-во дат до 2018-01-01 F==B0 (все)", int((dd[dd.index < '2018-01-01']).sum()))
# DM вариации
def tcdf(t, df):
    xs = np.linspace(-60, t, 400001)
    pdf = np.exp(-(df + 1) / 2 * np.log1p(xs ** 2 / df)) * np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    return float(np.trapezoid(pdf, xs))
g = d.groupby("ticker")["date"].transform("size")
for k in "HXL":
    D = (((d["q_" + k] - d.q_F) / (17 * g)).groupby(d.date).sum()).sort_index().to_numpy()
    n = len(D); x = D - D.mean()
    for L in (1, 9):
        v = x @ x / n + 2 * sum((1 - l / (L + 1)) * (x[l:] @ x[:-l]) / n for l in range(1, L + 1))
        t = D.mean() / sqrt(v / n)
        print(k, "лаг", L, "t", round(t, 4), "p1", round(1 - tcdf(t, n - 1), 5))
    # t простой по пулу
    dr = (d["q_" + k] - d.q_F).to_numpy()
    print(k, "простое t по пулу", dr.mean() / (dr.std(ddof=1) / sqrt(len(dr))))
