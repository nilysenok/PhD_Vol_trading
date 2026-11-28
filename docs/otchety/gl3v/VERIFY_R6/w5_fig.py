"""Р5-VER6: данные рисунков 3.7–3.9 (FIG_ITOG_3.{7,8,9}.csv) против пересчёта из рядов: годовые М17 четырёх моделей, версии, полная М17."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import w1_core as C

H = Path(__file__).parent
res, _ = pickle.load(open(H / "w2_result.pkl", "rb"))
tot = bad = 0
for n, h in ((7, 1), (8, 5), (9, 22)):
    d = pd.read_csv(C.FIG / f"FIG_ITOG_3.{n}.csv")
    cnt = len(d)
    t = b = 0
    exp_ver = {m: f"{C.rec(h, m)['series_id']} ({C.rec(h, m)['kl']})" for m in ("HAR-J", "XGBoost", "LightGBM")}
    print(f"--- рис. 3.{n} (h={h}): точек {cnt}; ряды {sorted(d['ряд'].unique())}; годы {d.x.min()}…{d.x.max()}; подписи версий: {d.groupby('ряд')['версия'].first().to_dict()}")
    assert cnt == 36 and set(d["ряд"]) == {"HAR-J", "XGBoost", "LightGBM", "Гибрид"} and sorted(d.x.unique()) == list(range(2017, 2026))
    for _, r in d.iterrows():
        m, y = r["ряд"], int(r["x"])
        o = res[(m, h)]
        mine = o["own_yr_m17"][y] if y == 2017 else o["yr_m17"][y]
        t += 1
        if abs(r["итоговая"] - mine) > 6e-7:
            b += 1
            print("РАСХ", n, m, y, r["итоговая"], mine)
        t += 1
        if abs(r["полная_М17_табл_3.6"] - o["m17"]) > 6e-7:
            b += 1
            print("РАСХ полная", n, m, y, r["полная_М17_табл_3.6"], o["m17"])
        t += 1
        if (y == 2017) != str(r["статус"]).startswith("свои ключи"):
            b += 1
            print("РАСХ статус", n, m, y, r["статус"])
    for m, v in exp_ver.items():
        t += 1
        got = d[d["ряд"] == m]["версия"].iloc[0]
        if not got.startswith(v):
            b += 1
            print("РАСХ версия", n, m, got, "ожидалась", v)
    hy = d[d["ряд"] == "Гибрид"]["версия"].iloc[0]
    t += 1
    want = {1: "D1 (цикл 2) на ключах FIX_h1", 5: "HAR-C T1-C3B-HARC-F (KL1)", 22: "LightGBM T3c3.F3 (KL0)"}[h]
    if want not in hy:
        b += 1
        print("РАСХ подпись гибрида", n, hy, want)
    print(f"    гибрид: {hy}")
    print(f"    проверено {t}, расхождений {b}")
    tot += t
    bad += b
print("итого:", tot, bad)
