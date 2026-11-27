"""Цикл 1 гибрида: ступени лестницы как месячные прогоны (L0 `wf.walk(freq='M')`, обучение — пары с t⁺ < начала месяца).

Каждая ступень — функция (кадр fr, шаги steps, входы) -> (ln F по строкам кадра, журнал месяцев).
Минимум закрытых сессий: пул и доверие — 126 (до этого равные веса / π = ½), поправки уровня и состояний — 252 (до этого база без изменений).
Кадр fr: date, ticker, y, tp (+ столбцы состояний M10 для ступеней W, U, D, G).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t4 import c1_fit as F

MIN_POOL, MIN_CORR, N_SHRINK, MIN_OWN, MIN_STATE = 126, 252, 50, 30, 100


def steps_of(fr: pd.DataFrame) -> list:
    return list(wf.walk(fr, "dev", freq="M"))


def nses(fr: pd.DataFrame, tr: np.ndarray) -> int:
    return int(fr["date"].iloc[tr].nunique())


def walk(fr: pd.DataFrame, steps: list, fn) -> tuple:
    out, log = np.full(len(fr), np.nan), []
    for st in steps:
        lf, info = fn(st.train, st.test)
        out[st.test] = lf
        log.append({"start": str(st.start.date()), "n_train": int(len(st.train)), **info})
    if not np.isfinite(out).all():
        raise RuntimeError("ступень: прогноз не определён на части строк")
    return out, log


def pool(fr, steps, L: np.ndarray, mode: str = "fit"):
    """P1 (fit), P1e (equal), P1h (hier): геометрический пул ln F = L·ω."""
    y, k, tick = fr["y"].to_numpy(float), L.shape[1], fr["ticker"].to_numpy()

    def fn(tr, te):
        eq = np.full(k, 1.0 / k)
        if mode == "equal" or nses(fr, tr) < MIN_POOL:
            return L[te] @ eq, {"w": eq.tolist()}
        w = F.fit_simplex(y[tr], L[tr])
        if mode == "fit":
            return L[te] @ w, {"w": w.tolist()}
        lf = np.empty(len(te))
        for t in np.unique(tick[te]):
            m, trt = tick[te] == t, tr[tick[tr] == t]
            wo = F.fit_simplex(y[trt], L[trt]) if len(trt) >= MIN_OWN else w
            n = len(trt) if len(trt) >= MIN_OWN else 0
            lf[m] = L[te][m] @ ((n * wo + N_SHRINK * w) / (n + N_SHRINK))
        return lf, {"w": w.tolist()}
    return walk(fr, steps, fn)


def xmix(fr, steps, a: np.ndarray, b: np.ndarray, s: np.ndarray, state: bool = True):
    """X1 (state) / X1n: ln F = (1 − π_s)·a + π_s·b, π_s по закрытым парам состояния s (< 100 пар — общий π)."""
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if nses(fr, tr) < MIN_POOL:
            return 0.5 * (a[te] + b[te]), {"pi0": 0.5, "pi1": 0.5}
        p_all = F.fit_pi(y[tr], a[tr], b[tr])
        pis = [p_all, p_all]
        if state:
            for v in (0, 1):
                ix = tr[s[tr] == v]
                if len(ix) >= MIN_STATE:
                    pis[v] = F.fit_pi(y[ix], a[ix], b[ix])
        pi = np.where(s[te] == 1, pis[1], pis[0])
        return (1 - pi) * a[te] + pi * b[te], {"pi0": pis[0], "pi1": pis[1]}
    return walk(fr, steps, fn)


def level(fr, steps, lf0: np.ndarray, kind: str, min_s: int = MIN_CORR):
    """L1 (c* = mean(y/F)) и L2 (exp(s²/2)); kind 'l1' / 'l2'. min_s = 126 — калибровка каналов на шкале С."""
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if nses(fr, tr) < min_s:
            return lf0[te], {"c": 0.0}
        c = F.level_l1(y[tr], lf0[tr]) if kind == "l1" else F.level_l2(y[tr], lf0[tr])
        return lf0[te] + c, {"c": c}
    return walk(fr, steps, fn)


def ridge(fr, steps, lf0: np.ndarray, X: np.ndarray, use_s: bool = True, squares=(), ortho=None, lam: float = F.LAM):
    """W1/U1/D1-подобная поправка: ln F = ln F⁰ + ln A, h = γ₀ + z̃γ (+ квадраты столбцов `squares` стандартизованных z̃),
    γ — гребневая QLIKE (U = y/F⁰ по закрытым парам); S: ln A = clip(h) − ln mean_T e^h; без S: ln A = h.
    ortho = (j, H): столбец j (после стандартизации) заменён остатком МНК на [1, H] по обучению (U1o)."""
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if nses(fr, tr) < MIN_CORR:
            return lf0[te], {"mean_a": 1.0}
        mu, sd = F.std_fit(X[tr])
        Zt, Zr = F.std_apply(X[tr], mu, sd), F.std_apply(X[te], mu, sd)
        if ortho is not None:
            j, H = ortho
            Ht, Hr = np.c_[np.ones(len(tr)), H[tr]], np.c_[np.ones(len(te)), H[te]]
            beta = np.linalg.lstsq(Ht, Zt[:, j], rcond=None)[0]
            Zt[:, j], Zr[:, j] = Zt[:, j] - Ht @ beta, Zr[:, j] - Hr @ beta
        if squares:
            Zt, Zr = np.c_[Zt, Zt[:, list(squares)] ** 2], np.c_[Zr, Zr[:, list(squares)] ** 2]
        Xt, Xr = np.c_[np.ones(len(tr)), Zt], np.c_[np.ones(len(te)), Zr]
        U = y[tr] / np.exp(lf0[tr])
        g = F.fit_point(Xt, U, lam)
        if use_s:
            lnA, mean_a = F.apply_s(Xt @ g, Xr @ g)
        else:
            lnA, mean_a = Xr @ g, float(np.mean(np.exp(Xt @ g)))
        return lf0[te] + lnA, {"mean_a": mean_a, "g0": float(g[0])}
    return walk(fr, steps, fn)


def top_tercile(fr: pd.DataFrame, rvc_hist: dict) -> np.ndarray:
    """G1: RV дня d (шкала С) в верхнем терциле истории бумаги (даты < d, ≥ 60 дат): булев массив по строкам кадра."""
    out = np.zeros(len(fr), bool)
    for t, g in fr.groupby("ticker"):
        s = rvc_hist[t]
        q = s.expanding(min_periods=60).quantile(2.0 / 3.0).shift(1)
        cur = s.reindex(pd.DatetimeIndex(g["date"])).to_numpy()
        thr = q.reindex(pd.DatetimeIndex(g["date"])).to_numpy()
        out[g.index] = np.isfinite(thr) & np.isfinite(cur) & (cur > thr)
    return out
