"""Р4-V3: таблица 3.7 (итоговый: DM / p1 / p Холма / p бутстрапа) против v8_dm_cal.csv и v8_dm_raw.csv (US.L4 без КЛ1 — как у автора)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
TAB = H.parents[1] / "TAB"
t = pd.read_csv(TAB / "TAB_ITOG_3.7.csv")
cal = pd.read_csv(H / "v8_dm_cal.csv")
raw = pd.read_csv(H / "v8_dm_raw.csv")
MAP = {"GJR-GARCH (M7-GJRZ)": "GJR-GARCH", "GRU (M7)": "GRU", "LSTM (M7)": "LSTM"}


def f(x):
    return float(str(x).replace(",", ".")) if str(x) not in ("не определён",) else np.nan


for name, ref in (("с КЛ1 для US.L4 (моя версия)", cal), ("US.L4 без КЛ1 (как у автора)", raw)):
    tot = bad = 0
    print("=== сверка 3.7 с вариантом:", name)
    for _, r in t.iterrows():
        if "DM (HLN" not in r["столбец"]:
            continue
        h = int(r["строка"].split("=")[1].split(":")[0])
        m = r["строка"].split(": ", 1)[1]
        m = MAP.get(m, m)
        if str(r["итоговый"]) == "nan":
            continue   # «нет ряда» — строк нет
        a = [f(x) for x in str(r["итоговый"]).split(" / ")]
        mine = ref[(ref.h == h) & (ref.base == m)].iloc[0]
        tot += 1
        okdm = (np.isnan(a[0]) and np.isnan(mine.dm_hln)) or abs(a[0] - mine.dm_hln) < 6e-4
        okp1 = abs(a[1] - mine.p1) <= max(2e-3 * mine.p1, 2e-5)
        okh = abs(a[2] - mine.p_holm) <= max(2e-3 * mine.p_holm, 2e-5)
        sd = math.sqrt(max(mine.p_boot * (1 - mine.p_boot), 1e-4) / 9999) * math.sqrt(2) * 3 + 2e-4
        okb = abs(a[3] - mine.p_boot) <= sd
        if not (okdm and okp1 and okh and okb):
            bad += 1
            print(f"  РАСХ h{h} {m}: таблица {a}; мой DM {mine.dm_hln:.4f} p1 {mine.p1:.5f} Холм {mine.p_holm:.4f} бут {mine.p_boot:.4f} | dm {okdm} p1 {okp1} holm {okh} boot {okb}")
    print(f"  строк с числами {tot}, расхождений {bad}")
