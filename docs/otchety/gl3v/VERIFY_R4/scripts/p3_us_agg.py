"""Р4-V п.3: какая агрегация зёрен воспроизводит М17 dev рядов US.* (U/S/S_DEV.md)."""
import numpy as np, pandas as pd
import p3_simple as P

tp = P.tp_panel(5)
cases = {"T3c6.U5s KL1": ("T3/T3c6.U5s.h5.s%d.parquet", "KL1", 0.3757), "US.L2 KL1": ("U/Us.L2.h5.s%d.parquet", "KL1", 0.3750),
         "US.L3 KL1": ("U/Us.L3.h5.s%d.parquet", "KL1", 0.3748), "US.L4 KL1": ("U/Us.L4.h5.s%d.parquet", "KL1", 0.3742),
         "US.L5 KL1": ("U/Us.L5.h5.s%d.parquet", "KL1", 0.3761), "US.X1 KL4": ("U/Us.X1.h5.s%d.parquet", "KL4", 0.3806)}


def m17(d, f):
    q = d.rv / f - np.log(d.rv / f) - 1
    return float(q.groupby(d.ticker).mean().mean())


for n, (pat, kind, ref) in cases.items():
    raws = []
    for s in (42, 43, 44):
        d = P.rd(pat % s).rename(columns={"F": "f", "y": "rv"})
        d = d.merge(tp.rename("tp").reset_index(), on=["date", "ticker"], how="left").dropna(subset=["tp"])
        raws.append(d)
    per = [P.calibrate(d, kind) for d in raws]
    A = m17(P.combine(per), P.combine(per)["f"])
    comb = raws[0].copy()
    comb["f"] = np.exp(np.mean([np.log(d["f"].to_numpy()) for d in raws], axis=0))
    cb = P.calibrate(comb, kind)
    B = m17(cb, cb["fc"])
    C = float(np.mean([m17(p, p["fc"]) for p in per]))
    comb2 = raws[0].copy()
    comb2["f"] = np.mean([d["f"].to_numpy() for d in raws], axis=0)
    cb2 = P.calibrate(comb2, kind)
    Dm = m17(cb2, cb2["fc"])
    print(f"{n:14s} ref {ref}  (A) калибр.зерно→geo {A:.4f}  (B) geo→калибр. {B:.4f}  (C) среднее М17 зёрен {C:.4f}  (D) арифм→калибр {Dm:.4f}  s0 {m17(per[0], per[0]['fc']):.4f}")
