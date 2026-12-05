"""Общие средства тестов st21 (сверка IRAO новой версии, T12_18gp12_d): панель со спайком объёма на исключаемом дне и независимый пересчёт с исключением.

Пересчёт `oracle21` — копия `T14.oracle14` (циклы numpy + МНК + xgboost напрямую, без кода пакета) с маской исключения: строки списка не входят ни в МНК опоры, ни в пол, ни в границы v0,
ни в fallback, ни в деревья, ни в s² обучающей части. Список пар и аномальные цели — из `test_gl3v_xgbtik_st13_helpers` (бумага BBB h5: 8 дней февраля 2015 в обучении всех якорей).
Спайк объёма 500 на BBB 2015-02-10 (день из списка): v0 этого дня огромен, поэтому верхняя граница v0 обучающих строк с исключением заметно ниже, чем без него.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st13_helpers as X
import test_gl3v_xgbtik_st14_helpers as T14
import xgboost as xgb

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
SPIKE = {"2015-02-10": 500.0}
SEL = ["rv_w", "jump", "rv", "w0", "m0"]  # K_SEL = 3 лучших по T14.GAIN + w0 + m0 (в миниатюре)
BASE = {"T18gp12_5d": "T18gp12_5", "T12_18gp12_d": "T12_18gp12"}


def panel(spikes=None):
    """Панель st14-типа (объём со спайками) + аномальные цели (×1000) на обучающих строках списка X.SPEC."""
    return T14.spike_panel(spikes={**T14.SPIKES, **(SPIKE if spikes is None else spikes)}, post=X.anomalous)


def oracle21(df, ticker, h, gran, cols, p, n, ex, var="gp") -> dict:
    """Модель с годом-границей `gran` (итог: Y; настройка: Y−1), строки с датой t из `ex` исключены из обучения. Словарь: pred, d, coef, floor, fb, bounds, s2, n_ex."""
    d = T14.v0_of(df, ticker)
    d = d[d[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    ex_m = d["date"].isin(ex).to_numpy()
    in_win = (d[f"tp{h}"] < T12.jan(gran)).to_numpy()
    tr = in_win & ~ex_m
    v = d["v0"].to_numpy()
    lo, hi = float(v[tr].min()), float(v[tr].max())
    x = d[["d0", "w0", "m0"]].to_numpy(float)
    floor = T12.floor_rule(d["d0"].to_numpy()[tr]) if var == "gp" else None
    if floor is not None:
        x = np.where(np.isfinite(x), np.maximum(x, floor), x)
    with np.errstate(all="ignore"):
        lx = np.log(np.where(x > 0, x, np.nan))
    sn = d["sn0"].to_numpy()
    X_c = np.column_stack([np.ones(len(d)), lx[:, 0], lx[:, 1], lx[:, 2], sn, np.clip(v, lo, hi)])
    X_f = np.column_stack([np.ones(len(d)), lx[:, 0], lx[:, 1], lx[:, 2], sn, v])
    ok = np.isfinite(X_c).all(axis=1)
    yt = y.copy()
    if floor is not None:
        yt = np.maximum(y, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)
    coef = np.linalg.lstsq(X_f[tr & ok], yt[tr & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    base = np.where(tr, np.where(ok, np.nan_to_num(X_f) @ coef, fb), np.where(ok, np.nan_to_num(X_c) @ coef, fb))
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))
    r = (d[f"y{h}"].to_numpy() > 0) & tr
    return {"pred": pd.Series(pred, index=d["date"]), "d": d, "coef": coef, "floor": floor, "fb": fb, "bounds": (lo, hi), "s2": float(np.var((y - pred)[r], ddof=1)),
            "n_ex": int((ex_m & in_win).sum())}
