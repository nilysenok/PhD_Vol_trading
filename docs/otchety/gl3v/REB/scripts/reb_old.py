"""REB: пересчёт столбца «воспроизведённый» по сохранённым прогнозам старой программы
(moex_volatility/data/predictions, results/garch_10min_v2b) — только pandas/numpy."""
import os

import numpy as np
import pandas as pd

import reb_lib as L

PRED = L.ROOT + "moex_volatility/data/predictions/"
V2B = L.ROOT + "moex_volatility/results/garch_10min_v2b/garch_10min_v2b_h%d.parquet"

# модель -> файл walk-forward (годовой шаг), использованный в печатной таблице 3.7
WF_FILE = {("HAR-J", 1): "har", ("HAR-J", 5): "har", ("HAR-J", 22): "har",
           ("XGBoost", 1): "xgboost", ("XGBoost", 5): "xgboost", ("XGBoost", 22): "xgboost",
           ("LightGBM", 1): "lightgbm", ("LightGBM", 5): "lightgbm_dart", ("LightGBM", 22): "lightgbm",
           ("Гибрид", 1): "hybrid_adaptive", ("Гибрид", 5): "hybrid_adaptive", ("Гибрид", 22): "hybrid_adaptive"}
T19_FILE = {"HAR-J": "har", "XGBoost": "xgboost", "LightGBM": "lightgbm", "LSTM": "lstm",
            "GRU": "gru", "Гибрид": "hybrid"}


def _cols(o):
    y = "rv_actual" if "rv_actual" in o.columns else "rv"
    f = "rv_pred" if "rv_pred" in o.columns else "f"
    return y, f


def wf_frame(model, h):
    p = PRED + "walk_forward/%s_h%d_annual.parquet" % (WF_FILE[(model, h)], h)
    o = pd.read_parquet(p)
    y, f = _cols(o)
    o = o.rename(columns={y: "y", f: "f"})
    return o[["date", "ticker", "y", "f"]]


def d1_old(model, h):
    o = wf_frame(model, h)
    o = o[o["date"] <= L.CUT]
    o = o[(o.y > 0) & (o.f > 0)]
    l = pd.Series(L.qlike_loss(o.y, o.f), index=o.index)
    return float(l.groupby(o["date"].dt.year).mean().mean()), len(o)


def year_old_har(h, year):
    o = wf_frame("HAR-J", h)
    o = o[o["date"].dt.year == year]
    o = o[(o.y > 0) & (o.f > 0)]
    return float(np.mean(L.qlike_loss(o.y, o.f))), len(o)


def t19_old(model, h):
    if model == "GJR-GARCH":
        o = pd.read_parquet(V2B % h)
    else:
        o = pd.read_parquet(PRED + "test_2019/%s_h%d.parquet" % (T19_FILE[model], h))
    y, f = _cols(o)
    o = o[(o[y] > 0) & (o[f] > 0)]
    return float(np.mean(L.qlike_loss(o[y], o[f]))), len(o)


def simple_t_pool(h):
    """Простое t по пулу строк: d = QLIKE(HAR-J) - QLIKE(гибрид hybrid_adaptive)."""
    a = wf_frame("HAR-J", h)
    b = wf_frame("Гибрид", h)
    a = a[(a["date"] <= L.CUT) & (a.y > 0) & (a.f > 0)].set_index(["date", "ticker"])
    b = b[(b["date"] <= L.CUT) & (b.y > 0) & (b.f > 0)].set_index(["date", "ticker"])
    idx = a.index.intersection(b.index)
    d = L.qlike_loss(a.loc[idx, "y"], a.loc[idx, "f"]) - L.qlike_loss(b.loc[idx, "y"], b.loc[idx, "f"])
    n = len(d)
    return float(np.mean(d) / (np.std(d, ddof=1) / np.sqrt(n))), n
