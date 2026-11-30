"""VUPR справочно (просмотр, не для выбора, 71): кризис 2022-02…03 и full М17 принятых кандидатов боосторов, по рядам автора (dev + добавка 2022–2025), КЛ1/КЛ0 — свой код.
Строки только ≤ 2025 (чтение фильтром по дате); данные ≥ 2026 не читаются."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
from models_v2.gl3v.common import data

R, U = V.R, V.R + "/UPR8"
S = V.SEEDS


def rd(path):
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp("2025-12-31"))])
    d["date"] = pd.to_datetime(d["date"])
    rv = next(c for c in ("rv", "y", "rv_actual") if c in d.columns)
    f = next(c for c in ("f_s0", "f", "F", "rv_pred") if c in d.columns)
    return d.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]]


def frames(files_per_seed):
    return [pd.concat([rd(p) for p in fs], ignore_index=True) for fs in files_per_seed]


def losses(frs, h, kl):
    k = data.pairs(data.load("full"), h)[["date", "ticker", "tp", "y"]]
    outs = []
    for fr in frs:
        d = fr.merge(k[["date", "ticker", "tp"]], on=["date", "ticker"], how="inner").sort_values(["date", "ticker"]).reset_index(drop=True)
        d = d[d["date"].dt.year.between(2017, 2025)].reset_index(drop=True)
        if kl == "KL1":
            d["f"] = d["f"] * V.kl1_factor(d)
        d["loss"] = V.qlike(d["rv"], d["f"])
        outs.append(d.set_index(["date", "ticker"])["loss"])
    L = pd.concat(outs, axis=1).dropna()
    return L.mean(axis=1).rename("loss").reset_index()


def crisis(La, Lb, lo, hi):
    m = La.merge(Lb, on=["date", "ticker"], suffixes=("_a", "_b"))
    w = m[(m["date"] >= lo) & (m["date"] <= hi)].groupby("ticker")[["loss_a", "loss_b"]].mean()
    return V.pct(w["loss_a"].mean(), w["loss_b"].mean())


def full_m17(La, Lb):
    m = La.merge(Lb, on=["date", "ticker"], suffixes=("_a", "_b"))
    m = m[m["date"].dt.year.between(2017, 2021)]
    return V.pct(m.groupby("ticker")["loss_a"].mean().mean(), m.groupby("ticker")["loss_b"].mean().mean())


CELLS = {
    "XG1": (1, "KL1", [[f"{U}/UPR8.XG1.I120_dev_s{s}.parquet", f"{U}/UPR8.XG1.I120_add_s{s}.parquet"] for s in S], [[f"{R}/T2/T2S5.D4_h1_dev_s{s}.parquet", f"{R}/T2/T2S5.D4_h1_add_s{s}.parquet"] for s in S]),
    "XG5": (5, "KL1", [[f"{U}/UPR8.XG5.I5_dev_s{s}.parquet", f"{U}/UPR8.XG5.I5_add_s{s}.parquet"] for s in S], [[f"{R}/T2/T2S5.K2_h5_dev_s{s}.parquet", f"{R}/T2/T2S5.K2_h5_add_s{s}.parquet"] for s in S]),
    "XG22": (22, "KL0", [[f"{U}/UPR8.XG22.L6_dev_s{s}.parquet", f"{U}/UPR8.XG22.L6_add_s{s}.parquet"] for s in S], [[f"{R}/U/T2S4/D3_h22_s{s}.parquet"] for s in S]),
    "LG5": (5, "KL1", [[f"{U}/UPR8.LG5.GF175_dev_s{s}.parquet", f"{U}/UPR8.LG5.GF175_add_s{s}.parquet"] for s in S], [[f"{R}/T3/T3S4.h5.K2.h5.s{s}.parquet", f"{R}/T3/T3S4.h5.K2.full.h5.s{s}.parquet"] for s in S]),
}
for c, (h, kl, cf, bf) in CELLS.items():
    La, Lb = losses(frames(cf), h, kl), losses(frames(bf), h, kl)
    print(c, "кризис 2022-02…03: %+.2f %%" % crisis(La, Lb, "2022-02-01", "2022-03-31"), "| (для сверки) кризис 2020-02…04: %+.2f %%" % crisis(La, Lb, "2020-02-01", "2020-04-30"))
