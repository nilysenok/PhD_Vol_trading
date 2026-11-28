"""Р4-V п.3 (доп.): М17 full простейших версий: T1S S1 h1; US.L4 h5 (КЛ1 пересчитана своим кодом по закрытым парам на full); цели из толкований."""
import numpy as np, pandas as pd
import p3_simple as P


def m17(d, f):
    q = d.rv / f - np.log(d.rv / f) - 1
    return float(q.groupby(d.ticker).mean().mean())


# h1 S1 full и точная FINAL KL1 full
s1 = P.rd("T1/T1s.S1.KL1.full.h1.parquet"); ex = P.rd("KAL/KAL.HARJ.KL1.full.h1.parquet")
for cut in (None, pd.Timestamp("2025-12-31")):
    a = s1 if cut is None else s1[(s1.date <= cut) & (s1.tp <= cut)]
    e = ex if cut is None else ex[(ex.date <= cut) & (ex.tp <= cut)]
    a = a[a.rv > 0]; e = e[e.rv > 0]
    fe = np.exp(np.mean([np.log(e[c]) for c in e.columns if c.startswith("f_s")], axis=0))
    print("h1 full cut", cut, "S1 rows", len(a), "M17 S1", round(m17(a, a.f), 4), "FINAL+KL1", round(m17(e, fe), 4), "rows", len(e))

# h5 US.L4: КЛ1 по всем закрытым парам full
kp = P.rd("KAL/KAL.LGBU5.KL1.full.h5.parquet")[["date", "ticker", "tp"]]
parts = []
P.DEVEND = pd.Timestamp("2100-01-01")
res = {}
for cutname, cut in (("все строки", None), ("t⁺ ≤ 2025-12-31", pd.Timestamp("2025-12-31"))):
    ms = []
    for s in (42, 43, 44):
        d = P.rd("U/Us.L4.h5.s%d.parquet" % s).merge(kp, on=["date", "ticker"], how="left").dropna(subset=["tp"])
        if cut is not None:
            d = d[(d.date <= cut) & (d.tp <= cut)]
        c = P.calibrate(d, "KL1")
        ms.append(m17(c, c.fc))
    res[cutname] = (ms, float(np.mean(ms)))
    print("US.L4 h5 KL1 full", cutname, "M17 по зёрнам", [round(x, 4) for x in ms], "среднее", round(np.mean(ms), 4))
