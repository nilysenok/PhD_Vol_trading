"""VERIFY_S7B (G5): независимая пересборка входов F8 h5 из сырой панели (мой vlib) и сверка со столбцами матрицы Ctx (закрытый движок).
Допуск: float32 матрицы — относительно 1e-6; доля строк с расхождением."""
import json

import numpy as np
import pandas as pd

from slib import *  # noqa: F401,F403
from vxlib import C, make_ctx  # noqa: F401

RAW = raw_file()
df = load("full", RAW)
s = df["rv"]
g = df.groupby("ticker", sort=False)
own = pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "rv_d0": s})
own["rv_w0"] = g["rv"].transform(lambda x: x.rolling(5).mean())
own["rv_m0"] = g["rv"].transform(lambda x: x.rolling(22).mean())
own["jump"] = df["jump"]
for k in (1, 5, 22):
    own[f"jump_lag{k}"] = g["jump"].shift(k)
cx = make_ctx(5)
mat = pd.DataFrame(cx.X, columns=cx.cols)
mat["date"] = pd.to_datetime(cx.date)
mat["ticker"] = cx.ticker
res = {}
m = mat.merge(own, on=["date", "ticker"], suffixes=("", "_own"), how="left")
for c in ["rv_d0", "rv_w0", "rv_m0", "jump", "jump_lag1", "jump_lag5", "jump_lag22"]:
    a, b = m[c].to_numpy(np.float64), m[c + "_own"].to_numpy(np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    rel = np.abs(a[both] - b[both]) / np.maximum(np.abs(b[both]), 1e-300)  # b = 0: расхождение бесконечно, если a ≠ 0
    rel = np.where((b[both] == 0) & (a[both] == 0), 0.0, rel)
    res[c] = {"n": int(len(a)), "оба конечны": int(both.sum()), "NaN только в Ctx": int((~np.isfinite(a) & np.isfinite(b)).sum()), "NaN только мои": int((np.isfinite(a) & ~np.isfinite(b)).sum()),
              "макс отн разн": float(rel.max()), "доля >1e-6": float((rel > 1e-6).mean())}
    print(c, res[c])
json.dump(res, open("vfeat_res.json", "w"), indent=1)
