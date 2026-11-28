"""Р4-V п.3: какая агрегация зёрен воспроизводит m17 в STAT/NI_FIX.csv (XGB h1/h5, LGB h5)."""
import numpy as np, pandas as pd
import p3_simple as P
ref = pd.read_csv(P.R + "../../../docs/otchety/gl3v/STAT/NI_FIX.csv")
print(P.rd("U/Us.X1.h5.s42.parquet").columns.tolist())


def m17_of(d, f):
    q = d.rv / f - np.log(d.rv / f) - 1
    return float(q.groupby(d.ticker).mean().mean())


cases = {"XGB h1 exact KL2": ("KAL/KAL.XGB.KL2.dev.h1.parquet", 0.2854018221),
         "XGB h1 simple KL1": ("KAL/KAL.XGBH.KL1.dev.h1.parquet", 0.2869465893),
         "XGB h5 exact KL4": ("KAL/KAL.XGB.KL4.dev.h5.parquet", 0.4122957653),
         "XGB h5 simple KL1": ("KAL/KAL.XGBU.KL1.dev.h5.parquet", 0.3805332826),
         "LGB h5 exact KL4": ("KAL/KAL.LGB.KL4.dev.h5.parquet", 0.4058085224),
         "LGB h5 simple KL1": ("KAL/KAL.LGBU5.KL1.dev.h5.parquet", 0.3765890292)}
for n, (p, tgt) in cases.items():
    d = P.rd(p)
    d = d[(d.tp <= P.DEVEND) & (d.rv > 0)]
    sc = sorted(c for c in d.columns if c.startswith("f_s"))
    out = {"geo(ln)": m17_of(d, np.exp(np.mean([np.log(d[c]) for c in sc], axis=0))),
           "arith": m17_of(d, np.mean([d[c] for c in sc], axis=0)),
           "s0": m17_of(d, d[sc[0]]), "mean_of_m17": float(np.mean([m17_of(d, d[c]) for c in sc]))}
    print(n, len(sc), "seeds; ref", tgt, {k: round(v, 10) for k, v in out.items()}, "rows", len(d))
