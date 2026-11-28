"""Р4-V3: таблицы 3.6, 3.8, 3.9 против пересчёта из рядов (v4_result_<ГИБРИД22>.pkl). Печатает расхождения и сводку."""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import v3_core as C

H = Path(__file__).resolve().parent
TAB = H.parents[1] / "TAB"
mode = sys.argv[1] if len(sys.argv) > 1 else "HARJ"
res = pickle.load(open(H / f"v4_result_{mode}.pkl", "rb"))
MAP = {"Гибридная": "Гибрид"}


def num(x):
    s = str(x).replace(",", ".").replace("−", "-")
    try:
        return float(s)
    except ValueError:
        return np.nan


tot = bad = 0
# ---- 3.6
t = pd.read_csv(TAB / "TAB_ITOG_3.6.csv")
exact = {"HAR-J": "T1-FULL-FINAL", "XGBoost": None, "LightGBM": None}
for _, r in t.iterrows():
    m, h = r["строка"], int(r["столбец"].split("=")[1])
    o = res[(m, h)]
    pub = num(r["итоговый"])
    tot += 1
    if abs(pub - o["m17"]) > 5e-7:
        bad += 1
        print("РАСХ 3.6 итог", m, h, pub, o["m17"])
    # исправленный = М17 версии с ролью exact на своих ключах
    if not np.isnan(num(r["исправленный"])):
        vs = [v for v in C.SNAP["fix"][str(h)]["versions"] if v["model"] == m and "exact" in v["roles"]]
        b, fs = C.load_ver(vs[0])
        mine = C.m17(C.loss_frame(b, fs))
        tot += 1
        if abs(num(r["исправленный"]) - mine) > 5e-5:
            bad += 1
            print("РАСХ 3.6 испр", m, h, r["исправленный"], mine, vs[0]["series_id"])
    # утверждение о цели
    g = re.search(r"цель (не )?достигнута \(([+-][\d,]+) %; цель ([\d,]+)\)", str(r["объяснение"]))
    if g:
        tgt = num(g.group(3))
        d = 100 * (pub / tgt - 1)
        ok = pub <= tgt
        tot += 1
        if abs(d - num(g.group(2))) > 0.051 or ok != (g.group(1) is None):
            bad += 1
            print("РАСХ 3.6 цель", m, h, g.group(0), "мой Δ%", d)
print("3.6: ячеек", tot, "расхождений", bad)

# ---- 3.8
t = pd.read_csv(TAB / "TAB_ITOG_3.8.csv")
tot = bad = 0
for _, r in t.iterrows():
    met, rest = r["строка"].split(" ", 1) if r["строка"].startswith("QLIKE") else (r["строка"].rsplit(" ", 1)[0].split(" ")[0], None)
    s = r["строка"]
    if s.startswith("QLIKE"):
        key, mod = "m17", s[6:]
    elif s.startswith("RMSE"):
        key, mod = "rmse", s.split(") ", 1)[1]
    else:
        key, mod = "mae", s.split(") ", 1)[1]
    mod = MAP.get(mod, mod)
    h = int(r["столбец"].split("=")[1].split()[0])
    pub = num(r["итоговый"])
    mine = res[(mod, h)][key]
    tot += 1
    if abs(pub - mine) > 5e-5 * max(1, abs(mine)):
        bad += 1
        print("РАСХ 3.8", s, h, pub, mine)
print("3.8: ячеек", tot, "расхождений", bad)

# ---- 3.9
t = pd.read_csv(TAB / "TAB_ITOG_3.9.csv")
tot = bad = 0
for _, r in t.iterrows():
    h = int(r["строка"].split("=")[1])
    tot += 1
    if abs(num(r["итоговый"]) - res[("HAR-J", h)]["m17"]) > 5e-7:
        bad += 1
        print("РАСХ 3.9", h, r["итоговый"], res[("HAR-J", h)]["m17"])
print("3.9: ячеек", tot, "расхождений", bad)
