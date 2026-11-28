"""Р5-VER6: пересчёт из рядов — М17 / D1 / RMSE / MAE / годовые М17 на общих ключах семи рядов, срез 2019. Результат -> w2_result.pkl."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import w1_core as C

MODELS = ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"]


def get(model, h):
    if model in C.M7N:
        return C.load_m7(model, h)
    return C.load_ver(C.rec(h, model))


def yearly(f):
    return f.groupby([f.date.dt.year, "ticker"]).q.mean().groupby(level=0).mean().to_dict()


def slice19(b, fs):
    y = b.rv.to_numpy()
    q = np.mean([y / f - np.log(y / f) - 1 for f in fs], axis=0)
    d = b.assign(q=q)
    d = d[(d.date >= "2019-01-01") & (d.date <= "2019-12-31") & (d.rv > 0)]
    assert not d.duplicated(["date", "ticker"]).any()
    return float(d.groupby("ticker").q.mean().mean()), len(d), d.ticker.nunique()


if __name__ == "__main__":
    out, s19 = {}, {}
    for h in (1, 5, 22):
        fr = {}
        for m in MODELS + ["Гибрид"]:
            b, fs = C.load_hyb(h) if m == "Гибрид" else get(m, h)
            fr[m] = C.loss_frame(b, fs)
            s19[(m, h)] = slice19(b, fs)
        keys = C.common_keys(list(fr.values()))
        C.check_rv(list(fr.values()), keys)
        print(f"h={h}: общих ключей семи рядов {len(keys)}; свои ключи:", {m: len(f) for m, f in fr.items()})
        for m, own in fr.items():
            f = C.restrict(own, keys)
            out[(m, h)] = dict(m17=C.m17(f), rmse=1e4 * np.sqrt(f.se.mean()), mae=1e4 * f.ae.mean(), n=len(f), d1=C.d1(f), pool=C.pool(f),
                               yr_m17=yearly(f), yr_pool=f.groupby(f.date.dt.year).q.mean().to_dict(), yr_n=f.groupby(f.date.dt.year).size().to_dict(),
                               own_m17=C.m17(own), own_yr_m17=yearly(own), own_n=len(own), n_tickers_year=f.groupby(f.date.dt.year).ticker.nunique().to_dict())
            o = out[(m, h)]
            print(f"  {m:10s} М17 {o['m17']:.6f} D1 {o['d1']:.6f} RMSE {o['rmse']:.4f} MAE {o['mae']:.4f} n {o['n']} (свои: М17 {o['own_m17']:.6f}, n {o['own_n']})")
    # HAR-J exact (исправленный столбец) — срез 2019
    for h in (1, 5, 22):
        for m in ("HAR-J", "XGBoost", "LightGBM"):
            s19[(m + "-exact", h)] = slice19(*C.load_ver(C.exact(h, m)))
    pickle.dump((out, s19), open(Path(__file__).parent / "w2_result.pkl", "wb"))
    print("срез 2019:", {k: round(v[0], 6) for k, v in s19.items()})
