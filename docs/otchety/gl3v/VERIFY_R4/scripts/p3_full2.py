import numpy as np, pandas as pd
import p3_simple as P
s1 = P.rd("T1/T1s.S1.KL1.full.h1.parquet"); ex = P.rd("KAL/KAL.HARJ.KL1.full.h1.parquet")
cut = pd.Timestamp("2025-12-31")
a = s1[(s1.date <= cut) & (s1.rv > 0)]; e = ex[(ex.date <= cut) & (ex.rv > 0)]
fe = np.exp(np.mean([np.log(e[c]) for c in e.columns if c.startswith("f_s")], axis=0))
q = lambda d, f: float(((d.rv / f - np.log(d.rv / f) - 1).groupby(d.ticker).mean()).mean())
print("date<=2025-12-31: rows", len(a), len(e), "S1", round(q(a, a.f), 4), "FINAL+KL1", round(q(e, fe), 4), "tp>cut rows", int((a.tp > cut).sum()))
print("goal 0.480:", "достигнута" if q(a, a.f) < 0.48 else "нет")
