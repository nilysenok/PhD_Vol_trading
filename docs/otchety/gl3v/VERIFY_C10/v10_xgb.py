"""VERIFY_C10: точная версия XGBoost h1 (T2S3.S1, КЛ1) своим кодом: файлы dev + add (files_by_window.full манифеста FIX R8, зерно 42) и КЛ1 по закрытым парам.
КЛ1 (PROTOKOL_KAL.md разд. 1): множитель exp(s^2/2), s^2 — дисперсия e = ln(y/F) (ddof = 1) по всем закрытым парам t+ <= d (все бумаги, расширяющееся окно с 2017, y > 0, F > 0); меньше 60 пар — 1.
t+ строки — из ключа full (v10_core.frame('full')); строки без t+ в ключе (y <= 0 или вне окна) в оценку не входят (y <= 0)."""
import json

import numpy as np
import pandas as pd

import v10_core as C

SER = ["data/regen/gl3v/U/T2S3/S1_h1_dev_s42.parquet", "data/regen/gl3v/U/T2S3/S1_h1_add_s42.parquet"]


def xgb_s1_kl1(key_full):
    """-> кадр date, ticker, y, q (QLIKE калиброванного ряда) на ключе full; m17 сверяется с манифестом."""
    d = pd.concat([pd.read_parquet(C.R / p, columns=["date", "ticker", "y", "F"]) for p in SER], ignore_index=True)
    d = d[(d.date >= "2017-01-01") & (d.date <= C.END)]
    tp = key_full[["date", "ticker", "tp"]]
    m = d.merge(tp, on=["date", "ticker"], how="left")
    good = (m["y"] > 0) & (m["F"] > 0) & m["tp"].notna()
    e = np.log(m["y"].to_numpy(float) / m["F"].to_numpy(float))
    tpv = m["tp"].to_numpy("datetime64[ns]")
    o = np.argsort(tpv[good.to_numpy()], kind="stable")
    tps = tpv[good.to_numpy()][o]
    cs0 = np.concatenate([[0.0], np.cumsum(e[good.to_numpy()][o])])
    cs1 = np.concatenate([[0.0], np.cumsum(e[good.to_numpy()][o] ** 2)])
    dd = m["date"].to_numpy("datetime64[ns]")
    n = np.searchsorted(tps, dd, side="right")               # число закрытых пар t+ <= d
    s0, s1 = cs0[n], cs1[n]
    nn = np.maximum(n, 2).astype(float)
    var = np.maximum((s1 - s0 ** 2 / nn) / (nn - 1.0), 0.0)
    c = np.where(n >= 60, np.exp(var / 2.0), 1.0)
    f = m["F"].to_numpy(float) * c
    out = m[["date", "ticker", "y"]].copy()
    out["f"] = f
    out = out[(out["y"] > 0)].reset_index(drop=True)
    out["q"] = C.qlike(out["y"].to_numpy(float), np.log(out["f"].to_numpy(float)))
    return out, int(m["tp"].isna().sum())


def check_manifest():
    v = [x for x in json.load(open(C.R / "docs/otchety/gl3v/FIX/FIX_h1.json"))["versions"] if x["model"] == "XGBoost" and x["role"] == "exact"][0]
    return v["numbers"]
