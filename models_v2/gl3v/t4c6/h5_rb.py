"""Р5-C6H5: ступени RB (бустинг остатка HAR-C) и RBlin (линейная поправка тех же признаков), карточка C6_CARD_h5.md разд. 3 S1.

ln F = ln F⁰ + ln A, ln A = S(g(x)). Помесячно: пул — закрытые пары (t⁺ < начала месяца, класс № 142) строк, где признаки и ln F⁰ конечны; < MIN_SESS закрытых сессий пула → строка = база.
Оператор S (№ 205): g обрезается по [min_T g, max_T g], затем ln A = g − ln mean_T exp(g): средняя поправка на обучении T равна 1.
RB: LightGBM, цель QLIKE от ln F⁰ + g (`init_score` = ln F⁰, градиент 1 − r, гессиан r, |ln y − (ln F⁰ + g)| ≤ 8), константы объявлены, не подбираются, без ранней остановки.
RBlin: те же признаки X, линейная g = γ'z (z — стандартизация по T), QLIKE + 1e-3·‖γ‖². Без регистрации и счёта (83).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import h1_core as C

MIN_SESS, ROUNDS, CLIP_R, RIDGE = 252, 200, 8.0, 1e-3
BOOST = dict(num_leaves=4, learning_rate=0.02, min_data_in_leaf=500, lambda_l2=10.0, max_bin=63, feature_fraction=1.0,
             bagging_fraction=1.0, bagging_freq=0, deterministic=True, force_row_wise=True, num_threads=2, seed=42, verbosity=-1)


def level_op(gT: np.ndarray, gR: np.ndarray) -> np.ndarray:
    """Оператор S: обрезка по [min_T g, max_T g], нормировка ln mean_T exp(g) (средняя поправка на T равна 1)."""
    return np.clip(gR, gT.min(), gT.max()) - np.log(np.mean(np.exp(gT)))


def qlike_obj(preds: np.ndarray, data):
    """Градиент и гессиан QLIKE по ln F = preds (с init_score): r = y/F, |ln y − preds| ≤ CLIP_R; grad = 1 − r, hess = r."""
    ly = data.get_label()
    r = np.exp(np.clip(ly - preds, -CLIP_R, CLIP_R))
    return 1.0 - r, r


def fit_boost(XT, yT, lfT, XR, rounds: int = ROUNDS, params: dict | None = None) -> tuple:
    """LightGBM-поправка g над ln F⁰; возврат (g на T, g на XR) — сырые, без S. Метка — ln y (константа в пределах месяца)."""
    import lightgbm as lgb
    ds = lgb.Dataset(XT, label=np.log(yT), init_score=lfT, params={"max_bin": BOOST["max_bin"], "verbosity": -1})
    bst = lgb.train(dict(params or BOOST, objective=qlike_obj), ds, num_boost_round=rounds)
    return bst.predict(XT, raw_score=True), bst.predict(XR, raw_score=True)


def fit_lin(XT, yT, lfT, XR) -> tuple:
    """Линейная поправка тех же признаков: min mean QLIKE(y, exp(lf + zγ)) + RIDGE·‖γ‖², z — стандартизация по T. Выпуклая задача, L-BFGS-B."""
    from scipy.optimize import minimize
    mu, sd = XT.mean(0), XT.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ZT, ZR = (XT - mu) / sd, (XR - mu) / sd
    r0 = yT / np.exp(lfT)

    def obj(g):
        z = ZT @ g
        e = r0 * np.exp(-z)
        return float(np.mean(e + z)) + RIDGE * float(g @ g), ZT.T @ (1.0 - e) / len(yT) + 2 * RIDGE * g

    res = minimize(obj, np.zeros(ZT.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-14, gtol=1e-10))
    return ZT @ res.x, ZR @ res.x


def walk_rb(fr: pd.DataFrame, X: np.ndarray, fitter, min_sess: int = MIN_SESS) -> tuple:
    """ln F = ln F⁰ + S(g) помесячно; fr — date, ticker, tp, y, lf; X (n, k). Возврат (ln F, {месяц: (строк пула, закрытых сессий, применено)})."""
    C.check_frame(fr)
    lf, y = fr["lf"].to_numpy(float), fr["y"].to_numpy(float)
    tp = fr["tp"].to_numpy("datetime64[ns]")
    fin = np.isfinite(X).all(axis=1) & np.isfinite(lf)
    mi = (fr["date"].dt.year * 12 + fr["date"].dt.month - 1).to_numpy()
    out, info = lf.copy(), {}
    for m in np.unique(mi):
        key = f"{m // 12:04d}-{m % 12 + 1:02d}"
        start = np.datetime64(f"{key}-01")
        pool = C.pool_mask(tp, start) & fin & (y > 0)
        rows = (mi == m) & fin
        ns = len(np.unique(tp[pool]))
        done = ns >= min_sess and rows.any()
        if done:
            gT, gR = fitter(X[pool], y[pool], lf[pool], X[rows])
            out[rows] = lf[rows] + level_op(gT, gR)
        info[key] = (int(pool.sum()), ns, bool(done))
    return out, info


def run_rb(fr, X, min_sess: int = MIN_SESS) -> tuple:
    return walk_rb(fr, X, fit_boost, min_sess)


def run_rblin(fr, X, min_sess: int = MIN_SESS) -> tuple:
    return walk_rb(fr, X, fit_lin, min_sess)
