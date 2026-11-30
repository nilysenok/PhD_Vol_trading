"""Р7-K10, K10-2: HD22 = доверие HS22 к прямому ядру DIR22 (карточка h22 разд. 3), контроли HD22L, HD22p, к1 и перестановка к2.

ln F = (1 − κ_D)·ln HS22 + κ_D·ln DIR22; κ_D для месяца D — argmin средней QLIKE (М17-свёртка по бумагам) по сетке {0; 0,05; …; 1} на парах с t⁺ < начала месяца D (закрытые, не «закрыто + 1»);
< 252 закрытых дат t⁺ ⇒ κ = 0; ничья — меньший κ (первый в сетке, строгое «<»). Эталон — `T4/C9/diag/c9_common.py::pit_weight` (min_dates 252, w0 = 0), без процедуры R.
HD22L — «тот же уровень»: ln HS22 + κ_D·m̄_i(d), m̄ — среднее ln(DIR22/HS22) по 252 прошлым строкам бумаги (строки < d, минимум 60, иначе 0, y не используется), κ_D — как у HD22.
HD22p — DIR22 сдвинут на 252 сессии бумаги без переноса (первые 252 — ln HS22), κ выбирается заново. к1 — вход DIR22 заменён безусловным средним ln RV бумаги по пулу года (+ уровень c_Y, как у DIR22), κ заново.
Строки без DIR22 (нет истории) получают ln HS22 (κ не определён). Ничего не пишет."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c9 import stupeni as ST

GRID = np.linspace(0.0, 1.0, 21)
MIN_DATES = 252
SHIFT = 252


def _q(y, lnf) -> np.ndarray:
    r = y / np.exp(lnf)
    return r - np.log(r) - 1.0


def _m17(q, tk) -> float:
    s, n = np.bincount(tk, q), np.bincount(tk)
    return float((s[n > 0] / n[n > 0]).mean())


def kappa(d, tp, tk, y, la, lb, min_dates: int = MIN_DATES, grid=GRID, w0: float = 0.0, pool_lt=None) -> np.ndarray:
    """κ по строкам: помесячно, пул — строки с t⁺ < начала месяца строки (на строках, где la и lb конечны); `pool_lt` — только для тестов-мутантов (функция границы пула)."""
    d, tp, tk, y, la, lb = (np.asarray(a) for a in (d, tp, tk, y, la, lb))
    ok = np.isfinite(la) & np.isfinite(lb)
    per = d.astype("datetime64[M]")
    w = np.full(len(y), w0)
    for P in np.unique(per):
        start = P.astype("datetime64[ns]")
        pool = ok & (tp < (start if pool_lt is None else pool_lt(start)))
        if len(np.unique(tp[pool])) < min_dates:
            continue
        best, bw = np.inf, w0
        for g in grid:
            v = _m17(_q(y[pool], (1 - g) * la[pool] + g * lb[pool]), tk[pool])
            if v < best:
                best, bw = v, g
        w[per == P] = bw
    return w


def mix(la, lb, w) -> np.ndarray:
    """(1 − κ) ln a + κ ln b; где ln b нет (NaN) — ln a."""
    la, lb = np.asarray(la, float), np.asarray(lb, float)
    return np.where(np.isfinite(lb) & np.isfinite(la), (1 - w) * la + w * lb, la)


def hd22(fr: dict, dirv) -> tuple:
    """-> (ln HD22, κ). fr — кадр `kadr10.frame(22, ·)`; dirv — ln DIR22 по строкам."""
    k = kappa(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], dirv)
    return mix(fr["b0"], dirv, k), k


def hd22l(fr: dict, dirv, k) -> np.ndarray:
    """HD22L: ln HS22 + κ·m̄ (тот же уровень, без привязки к времени)."""
    diff = np.asarray(dirv, float) - fr["b0"]
    m = ST.lev_mean(diff, fr["tk"], fr["d"])                               # NaN (нет DIR22) пропускаются скользящим средним, минимум 60 значений
    return fr["b0"] + k * m


def hd22p(fr: dict, dirv) -> tuple:
    """HD22p: DIR22 сдвинут на 252 сессии бумаги без переноса, первые 252 — ln HS22; κ выбирается заново."""
    sh = ST.shifted(np.where(np.isfinite(dirv), dirv, fr["b0"]), fr["tk"], fr["d"], SHIFT, fill=fr["b0"])
    k = kappa(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], sh)
    return mix(fr["b0"], sh, k), k


def const_input(fr: dict, years) -> np.ndarray:
    """Вход к1: безусловное среднее ln RV бумаги по пулу года (t⁺ < 1.1.Y) + уровень c_Y (взвешенный, обрезка Q₀,₉₉, как у DIR22); нет пула — NaN."""
    from models_v2.gl3v.t4c10 import dir22 as DI
    d, tp, tk, y = fr["d"], fr["tp"], fr["tk"], fr["y"]
    out = np.full(len(y), np.nan)
    for Y in years:
        pool = tp < np.datetime64(f"{Y}-01-01")
        te = (d >= np.datetime64(f"{Y}-01-01")) & (d < np.datetime64(f"{Y + 1}-01-01"))
        if not pool.any():
            continue
        mu = np.full(tk.max() + 1, np.nan)
        for t in np.unique(tk[pool]):
            mu[t] = np.log(y[pool & (tk == t)]).mean()
        base = mu[tk]
        out[te] = (base + DI.level(y, base, tk, pool))[te]
    return out
