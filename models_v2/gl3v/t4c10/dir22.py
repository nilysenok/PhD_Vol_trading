"""Р7-K10, K10-1/K10-2: DIR22 — прямое ядро h22, альтернативная параметризация log-HAR (карточка h22 разд. 1; определения — `T4/C10/diag/e2_h22agg.py`, `panel_rv`, `windows`, `regs`, `fit`, `cal`, `forecasts`, без изменения смысла).

ln RV_{i,t⁺} = a_i + b_d ln RV_{i,d} + b_w ln RV^w_{i,d} + b_m ln RV^m_{i,d} + ε; RV^w — среднее 5 сессий ≤ d, RV^m — 22 сессий ≤ d; наклоны b ОБЩИЕ для всех бумаг, a_i свои (внутригрупповая МНК).
Переоценка раз в год Y: пары панели с t⁺ < 1.1.Y (t⁺ — дата строки +22 сессии бумаги), история панели с 2014-06. Уровень: ln F = a_i + bᵀx + c_Y, c_Y = ln(Σ w·min(y/F̂, Q₀,₉₉)/Σ w) на том же пуле (w = 1/n_i);
обрезка Q₀,₉₉ — как c_T процедуры R (без неё уровень задаётся хвостом нескольких пар). RV ≤ 0 или NaN в регрессорах — последнее положительное бумаги (Д4); цель ≤ 0 — пара вне пула.
Параметров: 3 наклона + 17 свободных членов + c_Y. Ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 22
WIN = 22


def panel_rv(panel: pd.DataFrame) -> tuple:
    """(панель date, ticker, rv, rvx; число строк RV ≤ 0 или NaN); rvx — rv с подстановкой последнего положительного бумаги (Д4)."""
    p = panel[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    bad = ~(p["rv"] > 0)
    p["rvx"] = p["rv"].where(~bad).groupby(p["ticker"]).ffill()
    return p, int(bad.sum())


def windows(p: pd.DataFrame) -> np.ndarray:
    """Окно 22 последних уровней rvx (вкл. d) по строке панели; NaN, если истории < 22. Только прошлое и день d."""
    W = np.full((len(p), WIN), np.nan)
    r_all = p["rvx"].to_numpy()
    for _, idx in p.groupby("ticker", sort=False).indices.items():
        idx = np.asarray(idx)
        r = r_all[idx]
        for j in range(WIN - 1, len(idx)):
            W[idx[j]] = r[j - WIN + 1: j + 1]
    return W


def regs(W: np.ndarray) -> np.ndarray:
    return np.column_stack([np.log(W[:, -1]), np.log(W[:, -5:].mean(1)), np.log(W[:, -22:].mean(1))])


def target(p: pd.DataFrame) -> tuple:
    """(RV дня t⁺ = +22 сессии бумаги панели (≤ 0 → NaN), дата t⁺)."""
    g = p.groupby("ticker", sort=False)
    y = g["rv"].shift(-H).to_numpy()
    return np.where(y > 0, y, np.nan), g["date"].shift(-H).to_numpy()


def fit(X, yl, tk, tr) -> tuple:
    """Общие наклоны, свободные члены бумаг (внутригрупповая МНК) на строках `tr`. -> (b, {бумага: a_i})."""
    Xd, yd, t = X[tr].copy(), yl[tr].copy(), tk[tr]
    mu_x, mu_y = {}, {}
    for s in np.unique(t):
        r = t == s
        mu_x[s], mu_y[s] = Xd[r].mean(0), yd[r].mean()
        Xd[r] -= mu_x[s]
        yd[r] -= mu_y[s]
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    return b, {s: mu_y[s] - mu_x[s] @ b for s in mu_x}


def level(y, lnf, tk, tr) -> float:
    """c_Y: ln взвешенного среднего y/F̂ на пуле `tr` с обрезкой отношения по Q₀,₉₉ (веса 1/n_i)."""
    t = tk[tr]
    w = 1.0 / pd.Series(t).map(pd.Series(t).value_counts()).to_numpy()
    ok = np.isfinite(lnf[tr]) & np.isfinite(y[tr])
    r = (y[tr] / np.exp(lnf[tr]))[ok]
    r = np.minimum(r, np.quantile(r, 0.99))
    return float(np.log(np.sum(w[ok] * r) / w[ok].sum()))


def forecast(panel: pd.DataFrame, years, pool_lag=None) -> pd.DataFrame:
    """ln DIR22 по строкам панели (date, ticker, dir) для дат d из `years`; год Y оценён по парам панели с t⁺ < 1.1.Y.
    `pool_lag` — только для тестов-мутантов (сдвиг границы пула в днях); в бою None."""
    p, _ = panel_rv(panel)
    W = windows(p)
    tk, dt = p["ticker"].to_numpy(), p["date"].to_numpy()
    X = regs(W)
    yh, tph = target(p)
    out = np.full(len(p), np.nan)
    for Y in years:
        jan = np.datetime64(f"{Y}-01-01") + (np.timedelta64(0, "D") if pool_lag is None else np.timedelta64(pool_lag, "D"))
        te = (dt >= np.datetime64(f"{Y}-01-01")) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        tr = np.isfinite(X).all(1) & np.isfinite(yh) & (tph < jan)
        b, a = fit(X, np.log(yh), tk, tr)
        av = np.array([a.get(s, np.nan) for s in tk])
        lnf = av + X @ b
        out[te] = (lnf + level(yh, lnf, tk, tr))[te]
    return pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "dir": out})
