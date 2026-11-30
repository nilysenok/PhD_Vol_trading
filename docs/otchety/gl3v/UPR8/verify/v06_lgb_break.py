"""VUPR LG5: (1) матрица scope dev (без чтения строк ≥ 2022) даёт те же прогнозы побитно, что и full; (2) PIT-отравление целей пар с t⁺ ≥ 01.01.A — прогнозы лет с якорем ≤ A не меняются;
(3) мутант: обучение шире спецификации (до 31.12.(A−1)) — эффект на М17 против базы."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf

spec = S2.spec_of(f3.STATE)[0]
matf = eng.matrix(lf.H, spec["feat"], "full")
full = V.lgb_series(42, 175, mat=matf)
matd = eng.matrix(lf.H, spec["feat"], "dev")
dev = V.lgb_series(42, 175, mat=matd)
print("scope dev vs full (зерно 42, 175 деревьев), общие ключи:", V.cmp_frames(dev, full))
pr, X, y, cols = matd
y0 = y.copy()
rng = np.random.default_rng(7)
ref = dev
bad = {}
for A in (2017, 2019, 2021):
    m = (pr["tp"] >= pd.Timestamp(f"{A}-01-01")).to_numpy()
    yp = y0.copy()
    yp[m] = y0[m] + rng.normal(0, 1.0, m.sum())
    out = V.lgb_series(42, 175, mat=(pr, X, yp, cols))
    ys = [Y for Y in V.DEV_YEARS if 2017 + 2 * ((Y - 2017) // 2) <= A]
    a = ref[ref["date"].dt.year.isin(ys)]
    b = out[out["date"].dt.year.isin(ys)]
    bad[A] = int((a["f"].to_numpy() != b["f"].to_numpy()).sum())
print("PIT-отравление (изменившихся прогнозов по якорям; ожидается 0):", bad)
base3 = [V.lgb_series(s, 250, mat=matd) for s in V.SEEDS]
cand3 = [V.lgb_series(s, 175, mat=matd, mut="fit_all_closed") for s in V.SEEDS]
L = V.pair(V.loss_series(cand3, 5, "KL1"), V.loss_series(base3, 5, "KL1"))
r, st = V.decide(L, 5), V.stability(L)
print("мутант «обучение шире» (fit до 31.12.(A−1)): потеря %+.4f%% p90 %.4f%% (42) %s бумаг %d лет %d" % (r["loss"], r["p90"], r["ok42"], st["tickers_ok"], st["years_ok"]))
