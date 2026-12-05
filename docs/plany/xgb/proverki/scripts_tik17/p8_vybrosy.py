"""Дополнительно к п. 1–2: выбросы v0 (|v0| > 3): сколько по бумагам; влияние на коэффициент при v0 (h1, якорь 2019 и 2025): с выбросами и без них (строки с |v0| > 3 исключены из регрессии).
IRAO: 20.01.2015 (консолидация акций, объём в акциях упал в ~170 раз). Запуск: OMP_NUM_THREADS=1 python3 -W ignore p8_vybrosy.py -> V17_VYBROSY.csv"""
import numpy as np, pandas as pd
from lib17 import *

df = panel()
big = df[df["v0"].abs() > 3]
print("строк с |v0| > 3:", len(big), "; по бумагам:", big.groupby("ticker").size().to_dict())
print("годы этих строк:", big.groupby(big["date"].dt.year).size().to_dict())
rows = []
for Y in (2019, 2025):
    for t in TK:
        d, rv, y = prep(df, t, 1)
        tr, va, fin, te = windows(d, 1, Y)
        c1, n1 = fit_base(d, y, fin, "o")
        keep = fin & (d["v0"].abs().to_numpy() <= 3)
        c2, n2 = fit_base(d, y, keep, "o")
        rows.append(dict(Y=Y, ticker=t, n_all=n1, n_without=n2, n_big_in_train=n1 - n2, v0_all=float(c1[5]), v0_without=float(c2[5]), dv0=float(c2[5] - c1[5]),
                         max_dcoef_other=float(np.abs(c2[:5] - c1[:5]).max())))
O = pd.DataFrame(rows)
O.to_csv("V17_VYBROSY.csv", index=False)
print(O.sort_values("dv0", key=np.abs, ascending=False).head(8).round(4).to_string())
print("max |Δ v0-коэф.| по 34 (бумага, якорь):", float(O["dv0"].abs().max()), "; медиана |Δ|:", float(O["dv0"].abs().median()))
ir = df[(df["ticker"] == "IRAO") & (df["date"] >= "2015-01-14") & (df["date"] <= "2015-02-24")][["date", "volume", "v0"]]
print("IRAO вокруг 20.01.2015: volume до/после:", float(ir["volume"].iloc[0]), "→", float(ir["volume"].iloc[-1]), "; строк с v0 < -3:", int((ir["v0"] < -3).sum()), "; min v0:", float(ir["v0"].min()))
