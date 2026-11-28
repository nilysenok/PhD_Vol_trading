"""Р4-V2 п.2: потеря US.L4 против исходной точной (T3-FULL + КЛ4) по (61) — среднее потерь зёрен — и по первому зерну."""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q2c_m17 import load, kl1, m17s, G, raw


def kl4(d):
    c = np.ones(len(d))
    for t, ix in d.groupby("ticker").indices.items():
        g = d.iloc[ix]; ok = ((g.rv > 0) & (g.f > 0)).to_numpy()
        tp = g.tp.to_numpy()[ok]; r = (g.rv / g.f).to_numpy()[ok]
        o = np.argsort(tp, kind="stable"); tp, r = tp[o], r[o]
        cs = np.r_[0, np.cumsum(r)]
        k = np.searchsorted(tp, g.date.to_numpy(), side="right")
        c[ix] = np.where(k >= 60, cs[k] / np.maximum(k, 1), 1.0)
    return c


ex = []
for s in (42, 43, 44):
    d = load(s, "T3/T3-FULL.h5.s%d.parquet"); d["fc"] = d.f * kl4(d); ex.append(d)
l4 = []
for s in (42, 43, 44):
    d = load(s); d["fc"] = d.f * kl1(d); l4.append(d)
W = ("2017-01-01", "2021-12-31", pd.Timestamp("2021-12-31"))
for mode in ("loss", "s0"):
    a, b = m17s(l4, *W, mode)[0], m17s(ex, *W, mode)[0]
    print(mode, "М17 dev L4", a, "точная", b, "потеря против точной, %", 100 * (a / b - 1))
