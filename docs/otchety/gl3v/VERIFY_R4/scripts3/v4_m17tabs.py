"""Р4-V3: таблицы 3.2, 3.6, 3.8, 3.9, рисунки 3.7-3.9 — М17/D1/RMSE/MAE на общих ключах из рядов. Результат -> v4_result.pkl и печать."""
import pickle
import sys

import numpy as np
import pandas as pd

import v3_core as C

HYB22 = sys.argv[1] if len(sys.argv) > 1 else "HARJ"   # что считать резервом h22: HARJ (как в таблице сейчас) или LGB ((67))
MODELS = ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"]


def get(model, h):
    if model in ("GJR-GARCH", "LSTM", "GRU"):
        return C.load_m7(model, h)
    return C.load_ver(C.rec(h, model))


def hybrid(h):
    if h == 1:
        d = C.rd(C.SNAP["hyb_h1"]["files"][0])
        return d[["date", "ticker", "rv"]].reset_index(drop=True), [d["f_F"].to_numpy()]
    if h == 5:
        return C.load_ver(C.rec(5, "HAR-C"))
    if HYB22 == "LGB":
        return C.load_ver(C.rec(22, "LightGBM"))
    return C.load_ver(C.ver(22, "T1-FULL-FINAL"))


def build(h):
    fr = {}
    for m in MODELS + ["Гибрид"]:
        b, fs = hybrid(h) if m == "Гибрид" else get(m, h)
        fr[m] = C.loss_frame(b, fs)
    keys = C.common_keys(list(fr.values()))
    C.check_rv(list(fr.values()), keys)
    return {m: C.restrict(f, keys) for m, f in fr.items()}, fr, keys


if __name__ == "__main__":
    out = {}
    for h in (1, 5, 22):
        cm, own, keys = build(h)
        print(f"h={h}: общих ключей {len(keys)}")
        for m, f in cm.items():
            out[(m, h)] = dict(m17=C.m17(f), rmse=1e4 * np.sqrt(f.se.mean()), mae=1e4 * f.ae.mean(), n=len(f), d1=C.d1(f), pool=C.pool(f),
                               yr_m17=f.groupby([f.date.dt.year, "ticker"]).q.mean().groupby(level=0).mean().to_dict(),
                               yr_pool=f.groupby(f.date.dt.year).q.mean().to_dict(), yr_n=f.groupby(f.date.dt.year).size().to_dict(),
                               own_m17=C.m17(own[m]),
                               own_yr_m17=own[m].groupby([own[m].date.dt.year, "ticker"]).q.mean().groupby(level=0).mean().to_dict())
            o = out[(m, h)]
            print(f"  {m:10s} M17 {o['m17']:.6f} D1 {o['d1']:.6f} RMSE {o['rmse']:.4f} MAE {o['mae']:.4f} n {o['n']}  (свои ключи М17 {o['own_m17']:.6f})")
    pickle.dump(out, open(C.Path(__file__).parent / f"v4_result_{HYB22}.pkl", "wb"))
