"""Р5-VER7: подбор определения режима В9 по числу строк (h=1: низкий 12218, средний 9739, высокий 13279, не определён 4000) — только счёт строк, без потерь.
Запуск: python3 -W ignore y4c_regime_var.py"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

out, _, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
f1 = frames[1]["HAR-J"]
dts = np.sort(f1.date.unique())
mk = f1.groupby("date").rv.mean().reindex(dts).to_numpy()
com = C.restrict(frames[1]["HAR-J"], C.common_keys(list(frames[1].values())))
for lag in (0, 1):
    for incl in (True, False):
        for q in ("quantile", "rank"):
            v = np.r_[[np.nan] * (1 + lag), mk[:len(mk) - 1 - lag]]
            lab = {}
            for k, d in enumerate(dts):
                hist = v[: k + 1] if incl else v[:k]
                hist = hist[~np.isnan(hist)]
                if len(hist) < 250 or np.isnan(v[k]):
                    lab[d] = "н"
                    continue
                q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
                lab[d] = "н" if False else ("низ" if v[k] <= q1 else ("сред" if v[k] <= q2 else "выс"))
            c = com.date.map(pd.Series(lab)).value_counts().to_dict()
            print(f"lag={lag} incl={incl}: {c}")
