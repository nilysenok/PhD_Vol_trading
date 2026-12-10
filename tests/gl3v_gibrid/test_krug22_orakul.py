"""Круг 22 (Z49, К25): оракул «в лоб» на настоящих рядах (лента т2019, h1): величины огибающей по HAR-J пересчитаны независимо от `pravila_og`/`hvost` — x = ln H − ln Э⁰ − b (H — `f_harj` строки, Э⁰ основы Г21; b — среднее по строкам с датой ≤ d),
τ — квантиль 95 % x строк с датой строго раньше d, поправка max(0, x − τ) при ≥ 252 известных датах; процентиль насыщения — `pandas` расширяющийся квантиль 99 % по прошлым строкам бумаги (сдвиг на строку), не меньше 252 строк."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug16_a as G, krug21 as K21, krug22 as K, pravila_oh as OH

PER = "T2019"


def test_x_tau_popravka_i_protsentil_nasyshcheniya_sovpadayut_s_nezavisimym_raschyotom():
    df, cols = G.dannye(1, PER)
    ob = K.osnova(1, df, cols, K21.kontekst21())
    date, tp, rv, tid = ob["args"]
    d = ob["d"]
    L = OH.sloj_oh(date, tp, rv, tid, ob["E"], ob["E0"], OH.ln_h(d, 1), d["f_lgbm"].to_numpy(float), d["f_xgb"].to_numpy(float), ())
    r = pd.DataFrame(dict(date=pd.to_datetime(date), tp=pd.to_datetime(tp), r=np.log(d["f_harj"].to_numpy(float)) - np.log(ob["E0"])))
    dates = np.sort(r["date"].unique())
    for dd in dates[[300, 350, 500, 600, len(dates) - 1]]:
        b = r.loc[r["date"] <= dd, "r"].mean()  # все бумаги, дата ≤ d, включая d
        xs =np.array([r.loc[r["date"] == e, "r"].to_numpy() - r.loc[r["date"] <= e, "r"].mean() for e in dates[dates < dd]], dtype=object)
        tau = np.quantile(np.concatenate(list(xs)), 0.95)  # x каждой прошлой строки — с b на её собственную дату
        on = (r["date"] == dd).to_numpy()
        x = r.loc[on, "r"].to_numpy() - b
        np.testing.assert_allclose(L["x"][on], x, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(L["tau"][on], tau, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(L["dln"][on], np.maximum(0.0, x - tau), rtol=1e-10, atol=1e-13)
    assert (L["dln"] > 0).any()
    for nm, col in (("p_lgbm", "f_lgbm"), ("p_xgb", "f_xgb")):
        for t in np.unique(tid)[:3]:
            m = tid == t
            ser = pd.Series(d[col].to_numpy(float)[m])
            ref = ser.expanding(min_periods=252).quantile(0.99).shift(1).to_numpy()
            np.testing.assert_allclose(L[nm][m], ref, rtol=1e-12, atol=0, equal_nan=True)
