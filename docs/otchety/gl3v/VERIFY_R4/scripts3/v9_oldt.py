"""Р4-V3: старые t табл. 3.7 (13,55 / 3,41 / 7,03): простое t по пулу строк d = QLIKE(HAR-J) - QLIKE(гибрид диссертации), 2017-2025."""
import numpy as np
import pandas as pd

import v3_core as C

P = C.R / "moex_volatility/data/predictions/walk_forward/"
for h in (1, 5, 22):
    a = pd.read_parquet(P / f"har_h{h}_annual.parquet")
    b = pd.read_parquet(P / f"hybrid_adaptive_h{h}_annual.parquet")
    for d in (a, b):
        d["date"] = pd.to_datetime(d["date"])
    m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"))
    m = m[(m.date >= "2017-01-01") & (m.date <= "2025-12-31") & (m.rv_actual_a > 0)]
    y = m.rv_actual_a.to_numpy()
    qa = y / m.rv_pred_a - np.log(y / m.rv_pred_a) - 1
    qb = y / m.rv_pred_b - np.log(y / m.rv_pred_b) - 1
    d = (qa - qb).to_numpy()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    # по датам (ряд средних по дате) простое t без поправки на автокорреляцию
    dd = pd.Series(d).groupby(m.date.to_numpy()).mean()
    t2 = dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))
    print(f"h={h}: n={len(d)} t(пул строк)={t:.4f}  t(ряд по датам, без NW)={t2:.4f}")
