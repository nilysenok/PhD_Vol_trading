"""Одна дата 24.01.2022: что за строки (y, F, потеря), t+ (цель — 24.02.2022?), и как доля выборок >= 1,100 зависит от числа раз, что дата попала в выборку."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import v2_boot as VB
import vlib as V

SP = VB.SP
OUT = Path(__file__).parent.parent
L = pd.read_pickle(SP / "L_l6.pkl")
d0 = pd.Timestamp("2022-01-24")
row = L[L.date == d0].set_index("ticker")[["y", "a"]]
fr = V.seed_frames(V.l6_files())[42]
f = fr[fr.date == d0].set_index("ticker")["F"]
row["F42"] = f
row["ratio_y_over_F"] = row["y"] / row["F42"]
print(row.round(5).to_string())
print("вклад даты в М17:", float((L[L.date == d0]["a"] / (L.groupby("ticker")["a"].transform("size")[L.date == d0] * 17)).sum()))
# t+ каждой бумаги: дата через 22 строки
g = L.sort_values(["ticker", "date"])
g["tp"] = g.groupby("ticker")["date"].shift(-22)
print("t+ для строки 24.01.2022:", g[g.date == d0]["tp"].dt.date.value_counts().to_dict())
# распределение числа вхождений даты d0 и доля >= 1.1 по числу вхождений
A, P, dates, _ = V.wide(L)
pos = int(np.searchsorted(dates, np.datetime64(d0)))
rng = np.random.default_rng(VB.SEED)
T = len(A)
ks, ms = [], []
for s in range(0, VB.B, 250):
    idx = VB.stationary(T, 44, min(250, VB.B - s), rng)
    for r in idx:
        w = np.bincount(r, minlength=T).astype(float)
        ks.append(w[pos])
        ms.append(((w @ A) / (w @ P)).mean())
ks, ms = np.array(ks), np.array(ms)
rows = []
for lab, m in (("k=0", ks == 0), ("k=1", ks == 1), ("k=2", ks == 2), ("k>=3", ks >= 3)):
    r = {"group": lab, "n": int(m.sum()), "freq": float(m.mean()), "share_ge_1.1": float((ms[m] >= 1.1).mean()) if m.any() else np.nan, "median": float(np.median(ms[m])) if m.any() else np.nan}
    rows.append(r)
    print(r)
print("P(k>=2) =", float((ks >= 2).mean()), " доля >=1.1 всего =", float((ms >= 1.1).mean()), " из них при k>=2:", float(((ms >= 1.1) & (ks >= 2)).sum() / (ms >= 1.1).sum()))
# точное число выборок >= 1.1 при исключении 5 худших дат
pd.DataFrame(rows).to_csv(OUT / "V22_ONE_DATE.csv", index=False)
