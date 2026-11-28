"""Р4-V2 п.2: потеря L4 против последней принятой L3 (М17 dev, среднее потерь зёрен, КЛ1 каждого зерна). Ожидается −0.172 % (S_DEV)."""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q2c_m17 import load, kl1, m17s


def ser(pref):
    fr = []
    for s in (42, 43, 44):
        d = load(s, pref); d["fc"] = d.f * kl1(d); fr.append(d)
    return fr


W = ("2017-01-01", "2021-12-31", pd.Timestamp("2021-12-31"))
m = {k: m17s(ser("U/Us.%s.h5.s%%d.parquet" % k), *W, "loss")[0] for k in ("L2", "L3", "L4", "L5")}
print({k: round(v, 4) for k, v in m.items()})
print("L4 против L3, %:", 100 * (m["L4"] / m["L3"] - 1), " (S_DEV: −0.172);  L5 против L4, %:", 100 * (m["L5"] / m["L4"] - 1), " (S_DEV: +0.531);  L3 против L2:", 100 * (m["L3"] / m["L2"] - 1), "(−0.050)")
