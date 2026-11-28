"""Р4-V3: таблица 3.2 (HAR-J по годам) и сверка таблиц 3.6/3.8/3.9 с v4_result_HARJ.pkl."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
TAB = H.parents[1] / "TAB"
res = pickle.load(open(H / f"v4_result_{sys.argv[1] if len(sys.argv) > 1 else 'HARJ'}.pkl", "rb"))


def num(x):
    return float(str(x).replace(",", ".")) if str(x) not in ("", "nan") else np.nan


# ---- 3.2
t = pd.read_csv(TAB / "TAB_ITOG_3.2.csv")
bad = 0
n_chk = 0
for _, r in t.iterrows():
    h = int(r["столбец"].split("=")[1])
    try:
        y = int(r["строка"])
    except ValueError:
        continue
    o = res[("HAR-J", h)]
    fin, cor = num(r["итоговый"]), num(r["исправленный"])
    if y <= 2025:
        for name, pub, mine in (("итог", fin, o["yr_m17"][y]), ("испр", cor, o["own_yr_m17"][y])):
            if np.isnan(pub):
                continue
            n_chk += 1
            if abs(pub - mine) > 5e-7:
                bad += 1
                print("РАСХ 3.2", name, y, h, pub, mine)
        if int(r["n"] or 0) != o["yr_n"][y] and not np.isnan(num(r["n"])):
            bad += 1
            print("РАСХ n", y, h, r["n"], o["yr_n"][y])
        print(f"3.2 h{h} {y}: итог {fin} мой(общие) {o['yr_m17'][y]:.6f} пул {o['yr_pool'][y]:.6f}; испр {cor} мой(свои) {o['own_yr_m17'][y]:.6f}; n {r['n']} / {o['yr_n'][y]}")
    else:
        pass
for h in (1, 5, 22):
    o = res[("HAR-J", h)]
    print(f"3.2 среднее h{h}: D1 {o['d1']:.6f}, mean(yr_m17) {np.mean(list(o['yr_m17'].values())):.6f}, М17 общие {o['m17']:.6f}, М17 свои {o['own_m17']:.6f}")
print("3.2: проверено ячеек", n_chk, "расхождений", bad)
