"""Q2 добавка: эффект окна 62 мес. — средний ln цели обучения (mean_ln) и ln прогноза lp62g против lpeg по годам; число обучающих пар (n_par из рядов)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_ryad, st31_reg as G
from r06_fit import run

pd.set_option("display.width", 200)
P = st25_ryad.load_panel()
PR = G.prep(P)
for H in (5, 22):
    a, b = run(P, "lpeg", H, "base", PR), run(P, "lp62g", H, "base", PR)
    ra = pd.read_parquet(f"data/regen/gl3v/XGBTIK/opora_k14/opora_lpeg_h{H}.parquet")
    rb = pd.read_parquet(f"data/regen/gl3v/XGBTIK/opora_k14/opora_lp62g_h{H}.parquet")
    d = pd.DataFrame({"year": a.date.dt.year, "ln_lpeg": a.opora, "ln_lp62g": b.opora, "mean_e": a.mean_ln, "mean_62": b.mean_ln, "n_e": ra.n_par.to_numpy(), "n_62": rb.n_par.to_numpy()})
    d = d.dropna()
    g = d.groupby("year").agg(ln_lpeg=("ln_lpeg", "mean"), ln_lp62g=("ln_lp62g", "mean"), mean_ln_e=("mean_e", "mean"), mean_ln_62=("mean_62", "mean"), n_e=("n_e", "mean"), n_62=("n_62", "mean"))
    g["разн_прогноза"] = g.ln_lp62g - g.ln_lpeg
    g["разн_mean_ln"] = g.mean_ln_62 - g.mean_ln_e
    print(f"\nh{H}")
    print(g.round(3).to_string())
