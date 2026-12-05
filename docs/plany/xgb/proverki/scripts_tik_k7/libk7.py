"""Независимый код проверки VERIFY_TIK_K7 (круг 7): ступени T12_20v100 (h5) и T19u25 (h22). Не импортирует xgbtik.
Основа — lib18.py / lib17.py / loss17.py (мой код проверок T17, T18: панель из снимка, d0/w0/m0/sn0/v0, окна, пол, границы, МНК нормальными уравнениями, QLIKE).
Здесь: формы, окна full/2019/dev, пул 17 бумаг, переобучение T12_20v100 / деревьев T12_18gp12 и усадки, выбор n. Строки после 31.12.2025 не читаются."""
import sys
import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
sys.path.insert(0, str(R / "docs/plany/xgb/proverki/scripts_tik18"))
sys.path.insert(0, str(R / "docs/plany/xgb/proverki/scripts_tik17"))
from lib18 import *  # noqa: E402,F401,F403
from lib18 import floor_of, bounds_of, fit18, pred18, usable18  # noqa: E402,F401

OUT = R / "docs/plany/xgb/proverki/scripts_tik_k7"
KR7 = DOC / "krug_7"
CF = {"exp": 0.0, "T2a": 0.5, "T2p": 0.25, "T2c15": 0.15, "T2c20": 0.20, "T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40, "T2c45": 0.45}
FORMS11 = ["exp", "T2p", "T2c15", "T2c20", "T2c30", "T2c35", "T2c40", "T2c45", "T2a", "T2b", "T2v"]
HARJ = R / "data/regen/gl3v/XGBTIK/harj"
D_END = pd.Timestamp("2021-12-31")
F_END = pd.Timestamp("2025-12-31")


def load_stage(stage, h, anchors=range(2017, 2026)):
    """Все ячейки ступени (17 бумаг × якоря) — прогнозные строки; столбец anchor."""
    parts = []
    for Y in anchors:
        for t in TK:
            q = pd.read_parquet(CELLS / stage / f"{t}_h{h}_{Y}.parquet")
            q["anchor"] = Y
            parts.append(q)
    d = pd.concat(parts, ignore_index=True)
    d["date"], d["tdate"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tdate"])
    return d


def loss_form(d, form):
    """Потеря QLIKE строк rv > 0 в форме exp(ŷ + c·s²-обуч) (T2b — s²-вал/2); T2v здесь не считается (нужны остатки)."""
    o = d[d["rv"] > 0].copy()
    sh = o["s2_val"].astype(float) / 2 if form == "T2b" else CF[form] * o["s2_tr"].astype(float)
    fc = np.clip(np.exp(o["yhat"].astype(float) + sh), EPS, None)
    r = o["rv"] / fc
    o["L"] = r - np.log(r) - 1
    o["year"] = o["date"].dt.year
    return o


def window(L, w):
    if w == "full":
        return L[L["tdate"] <= F_END]
    if w == "2019":
        return L[(L["year"] == 2019) & (L["tdate"] <= F_END)]
    if w == "dev":
        return L[(L["year"] <= 2021) & (L["tdate"] <= D_END)]
    raise ValueError(w)


def m17(S):
    """Среднее по 17 бумагам среднего дневного QLIKE бумаги."""
    T = S.groupby("ticker")["L"].mean()
    assert len(T) == 17, len(T)
    return float(T.mean())


def pool_panel():
    """Панель всех 17 бумаг с компонентами (одна на все h)."""
    return panel(cols=OWN23)


def yfloor(y, fl):
    return np.maximum(y, np.log(fl + EPS)) if fl is not None else y


def my_base(d, y, mask_fit, rows_masks):
    """Опора бумаги: пол — 1-й процентиль d0 строк mask_fit, МНК по ним, границы v0 по ним; (base для всех строк d, мета)."""
    dm = d[mask_fit]
    fl = floor_of(dm)
    co, nf = fit18(d, y, mask_fit, fl)
    bd = bounds_of(dm)
    base = pred18(d, co, float(np.mean(y[mask_fit])), fl, bd)
    return base, dict(coef=co, n=nf, floor=fl, bounds=bd)


def pool_rows(df, h, Y, tickers=TK, cols=None, which="fin", omega_w=None):
    """Строки пула для (h, Y): по каждой бумаге — свои окна windows(), своя опора. which: 'fin' (t⁺ < 1.01.Y) | 'tune' (t⁺ < 1.01.(Y−1)).
    Возвращает dict: X, y, bm, owner, и для каждой бумаги — маски/опору."""
    res = {}
    for t in tickers:
        d, rv, y = prep(df, t, h)
        tr, va, fin, te = windows(d, h, Y)
        fit_m = fin if which == "fin" else tr
        b_fin, mf = my_base(d, y, fin, None)
        b_tr, mt = my_base(d, y, tr, None)
        res[t] = dict(d=d, rv=rv, y=y, tr=tr, va=va, fin=fin, te=te, b_fin=b_fin, b_tr=b_tr, mf=mf, mt=mt)
    return res


def make_pool(P, cols, which):
    xs, ys, bs, ow = [], [], [], []
    for k, (t, c) in enumerate(P.items()):
        m = c["fin"] if which == "fin" else c["tr"]
        b = c["b_fin"] if which == "fin" else c["b_tr"]
        xs.append(c["d"].loc[m, cols].to_numpy(np.float32))
        ys.append(c["y"][m])
        bs.append(b[m])
        ow.append(np.full(int(m.sum()), k))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(bs), np.concatenate(ow)


def train_pool(p, X, y, bm, w, n):
    dm = xgb.DMatrix(X, label=y, base_margin=bm, weight=w, missing=np.nan)
    return xgb.train({**FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}, dm, num_boost_round=n)


def read_cols(stage, h, Y, t="SBER"):
    return json.loads((CELLS / stage / f"{t}_h{h}_{Y}.json").read_text())["cols"]


def refit_pool(df, h, Y, cols, n, p, omega=1.0):
    """Мой T12_20v100: одна модель на 17 бумаг (вес 1, base_margin — опора своей бумаги); модель настройки — на tune-строках. Возвращает {бумага: dict(d, te, yhat, s2_tr, s2_val, base_te)}."""
    P = pool_rows(df, h, Y)
    Xf, yf, bf, _ = make_pool(P, cols, "fin")
    Xt, yt, bt, _ = make_pool(P, cols, "tune")
    for c in P.values():  # в пул входят только строки с t⁺ < 1.01.Y (итог) и < 1.01.(Y−1) (настройка)
        tp = c["d"][f"tp{h}"]
        assert tp[c["fin"]].max() < j1(Y) and tp[c["tr"]].max() < j1(Y - 1)
    mf = train_pool(p, Xf, yf, bf, np.full(len(yf), omega), n)
    mv = train_pool(p, Xt, yt, bt, np.full(len(yt), omega), n)
    out = {}
    for t, c in P.items():
        d = c["d"]
        X = lambda m: d.loc[m, cols].to_numpy(np.float32)
        out[t] = dict(d=d, te=c["te"], yhat=mf.predict(dmat(X(c["te"]), bm=c["b_fin"][c["te"]])).astype(float), base_te=c["b_fin"][c["te"]],
                      s2_tr=var1(c["rv"][c["fin"]], c["y"][c["fin"]], mf.predict(dmat(X(c["fin"]), bm=c["b_fin"][c["fin"]]))),
                      s2_val=var1(c["rv"][c["va"]], c["y"][c["va"]], mv.predict(dmat(X(c["va"]), bm=c["b_tr"][c["va"]]))))
    return out


def refit_shrunk(df, t, h, Y, cols, n, p, w=0.25):
    """Мой T19u25: деревья источника (своя бумага, 12+2 признаков, точка и n источника), ŷ = опора + w·(ŷ деревьев − опора)."""
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    b_fin, mf = my_base(d, y, fin, None)
    b_tr, mt = my_base(d, y, tr, None)
    X = lambda m: d.loc[m, cols].to_numpy(np.float32)
    mdl = fit_xgb(p, dmat(X(fin), y[fin], b_fin[fin]), n)
    mv = fit_xgb(p, dmat(X(tr), y[tr], b_tr[tr]), n)
    sh = lambda b, tree: b + w * (tree - b)
    yfin = sh(b_fin[fin], mdl.predict(dmat(X(fin), bm=b_fin[fin])))
    yva = sh(b_tr[va], mv.predict(dmat(X(va), bm=b_tr[va])))
    return dict(d=d, te=te, yhat=sh(b_fin[te], mdl.predict(dmat(X(te), bm=b_fin[te]))), base_te=b_fin[te], s2_tr=var1(rv[fin], y[fin], yfin), s2_val=var1(rv[va], y[va], yva))
