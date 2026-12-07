"""Q1 шаг 1: сверка М17 full (чтение А) с отчётом и разложение разности st -> X по годам и бумагам (h1)."""
from __future__ import annotations

import pandas as pd

from r02_lib import BEST, diff_rows, load, m17

pd.set_option("display.width", 200)
print("сверка М17 full h1, форма по dev:")
D = {o: load(f"T27{o}_0", 1, BEST[o]) for o in BEST}
for o, d in D.items():
    print(f"  {o:6s} {BEST[o]:6s} full {m17(d):.4f}  2019 {m17(d, [2019]):.4f}  dev {m17(d[d.date <= '2021-12-31'], range(2017, 2022)):.4f} строк {len(d)}")

print("\nразность М17 (X - st) по годам, h1:")
rows = {}
for o in ("lpeg", "lp62g", "l062k", "lpek"):
    m = diff_rows(D["st"], D[o])
    rows[o] = m.groupby("year")["dc"].sum()
    rows[o].loc["сумма"] = m["dc"].sum()
print(pd.DataFrame(rows).round(4).to_string())

print("\nразность М17 (X - st) по бумагам, h1:")
rows = {}
for o in ("lpeg", "lp62g", "l062k", "lpek"):
    m = diff_rows(D["st"], D[o])
    rows[o] = m.groupby("ticker")["dc"].sum()
print(pd.DataFrame(rows).round(4).to_string())

print("\nконцентрация: доля разности, дающаяся k самыми большими строками (h1):")
for o in ("lpeg", "lp62g", "l062k", "lpek"):
    m = diff_rows(D["st"], D[o]).sort_values("dc", ascending=False)
    tot = m["dc"].sum()
    s = m["dc"].cumsum()
    print(f"  {o}: итог {tot:.4f}; топ-1 {s.iloc[0]:.4f}, топ-5 {s.iloc[4]:.4f}, топ-20 {s.iloc[19]:.4f}, топ-100 {s.iloc[99]:.4f}, топ-1000 {s.iloc[999]:.4f}; строк с dc>0: {(m.dc > 0).sum()} из {len(m)}")
