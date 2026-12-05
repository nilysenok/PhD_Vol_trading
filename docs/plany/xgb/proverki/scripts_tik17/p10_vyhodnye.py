"""Дополнительно: строки на выходные дни (сб/вс) в панели, особенно 2025 (торги по выходным): сколько их по годам; в какие строки попадает |v0| > 3;
разность потерь T12_17o·T2p − T12_16s·T2p по годам и в 2025 отдельно для будних / выходных дат (h1, h5, h22); M17 h1 full без выходных строк у обеих ступеней.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p10_vyhodnye.py -> V17_VYHODNYE.csv"""
import numpy as np, pandas as pd
from lib17 import *
from loss17 import *

df = panel()
df["wk"] = df["date"].dt.weekday >= 5
print("строк на сб/вс по годам:", df[df["wk"]].groupby(df["date"].dt.year).size().to_dict())
print("строк всего по годам:", df.groupby(df["date"].dt.year).size().to_dict())
w = df[df["wk"]]
print("выходные строки: |v0| > 3 :", int((w["v0"].abs() > 3).sum()), "из", len(w), "; всего |v0| > 3 :", int((df["v0"].abs() > 3).sum()), "; у будних:", int((df[~df["wk"]]["v0"].abs() > 3).sum()))
print("медиана v0 выходных строк:", round(float(w["v0"].median()), 3), "; будних 2025:", round(float(df[(~df["wk"]) & (df["date"] >= "2025-01-01")]["v0"].median()), 3))
rows = []
for h in (1, 5, 22):
    la, lb = losses(load("T12_17o", h)), losses(load("T12_16s", h))
    m = la[["ticker", "date", "tdate", "year", "L"]].merge(lb[["ticker", "date", "L"]], on=["ticker", "date"], suffixes=("_a", "_b"), validate="one_to_one")
    m["wk"] = m["date"].dt.weekday >= 5
    m["dL"] = m["L_a"] - m["L_b"]
    for y in range(2017, 2026):
        s = m[m["year"] == y]
        rows.append(dict(h=h, group=str(y), n=len(s), L_17o=s["L_a"].mean(), L_16s=s["L_b"].mean(), dL=s["dL"].mean()))
    s = m[(m["year"] == 2025)]
    for nm, g in (("2025_budni", s[~s["wk"]]), ("2025_vyhodnye", s[s["wk"]])):
        rows.append(dict(h=h, group=nm, n=len(g), L_17o=g["L_a"].mean(), L_16s=g["L_b"].mean(), dL=g["dL"].mean()))
    nw = m[~m["wk"]]
    t17, t16 = nw.groupby("ticker")["L_a"].mean(), nw.groupby("ticker")["L_b"].mean()
    rows.append(dict(h=h, group="full_bez_vyhodnyh_M17", n=len(nw), L_17o=t17.mean(), L_16s=t16.mean(), dL=t17.mean() - t16.mean()))
    rows.append(dict(h=h, group="full_s_vyhodnymi_M17", n=len(m), L_17o=m.groupby("ticker")["L_a"].mean().mean(), L_16s=m.groupby("ticker")["L_b"].mean().mean(),
                     dL=m.groupby("ticker")["L_a"].mean().mean() - m.groupby("ticker")["L_b"].mean().mean()))
    # M17 по годам-вариантам: dev не содержит выходных
    print(f"h{h}: строк прогнозов на выходные дни:", int(m["wk"].sum()), "из", len(m), "; их доля в 2025:", round(float(m[m["year"] == 2025]["wk"].mean()), 3))
O = pd.DataFrame(rows)
O.to_csv("V17_VYHODNYE.csv", index=False)
print(O.round(5).to_string())
