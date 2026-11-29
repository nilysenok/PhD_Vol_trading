"""T2S4: абляция формы прогноза при одном входе (без порога, (87); контрольные числа — `RAZBOR_9/diag/d3_xgb_h22_k3_shape.py`).

По каждой модели «шаг × зерно» на dev (дата ≤ 31.12.2021 и t⁺ ≤ 31.12.2021): число различных значений прогноза, макс. число значений F на одно rv_m0
(1 — прогноз есть функция rv_m0), Spearman(ln F, ln rv_m0), доля убывающих соседних шагов, наклон ln F по ln rv_m0, R² линейной связи.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import calc as kcalc

END = pd.Timestamp("2021-12-31")


@functools.lru_cache(maxsize=None)
def m0_table(h: int) -> pd.DataFrame:
    from models_v2.gl3v.t2s4 import calc
    cx = calc.make_ctx(h)
    return pd.DataFrame({"date": pd.to_datetime(cx.date), "ticker": cx.ticker, "m0": cx.m0})


def dev_table(path, h: int) -> pd.DataFrame:
    """Ряд на dev со столбцами step, F, trees, m0 (rv_m0 — из панели)."""
    P = kcalc._tp_table()[["date", "ticker", f"tp{h}"]]
    d = pd.read_parquet(path, columns=["date", "ticker", "step", "F", "trees"])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] <= END].merge(P, on=["date", "ticker"], how="left").merge(m0_table(h), on=["date", "ticker"], how="left", validate="one_to_one")
    return d[d[f"tp{h}"] <= END]


def shape_of(g: pd.DataFrame) -> dict:
    """Форма прогноза одной модели (одного шага одного зерна)."""
    g = g.sort_values("m0")
    lf, lm = np.log(g["F"].to_numpy()), np.log(g["m0"].to_numpy())
    b, a = np.polyfit(lm, lf, 1)
    res = lf - (a + b * lm)
    return {"rows": len(g), "distinct": int(np.unique(np.round(lf, 12)).size), "max_F_per_m0": int(g.groupby("m0")["F"].nunique().max()),
            "spearman": float(pd.Series(lf).rank().corr(pd.Series(lm).rank())), "decreasing": float(np.mean(np.diff(lf) < -1e-12)), "slope": float(b),
            "r2": float(1 - res.var() / lf.var())}


def shapes(paths: list, h: int) -> pd.DataFrame:
    rows = []
    for p in paths:
        for st, g in dev_table(p, h).groupby("step"):
            rows.append({"step": int(st), **shape_of(g)})
    return pd.DataFrame(rows)


def summary(paths: list, h: int) -> dict:
    """Диапазоны по моделям «шаг × зерно»: min–max каждой характеристики."""
    t = shapes(paths, h)
    return {c: (float(t[c].min()), float(t[c].max())) for c in ("distinct", "max_F_per_m0", "spearman", "decreasing", "slope", "r2")}
