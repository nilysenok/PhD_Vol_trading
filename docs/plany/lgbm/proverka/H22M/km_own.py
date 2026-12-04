"""Независимая реализация версий H22-11.ENS.K / H22-18.ENSK1.K на full: прежний мой код kf_own (слои h22a/h22c/h22k_own, свод, бары) + СВОЙ календарь km_cal.
Меняется только календарь целей: t⁺ и категория цели берутся из календаря, видимого на d (km_cal), а не из статического файла дней. Без импорта lgbm_h22*, t4k1, t4c5."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

PD = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/"
sys.path.insert(0, PD + "H22KF")
sys.path.insert(0, PD + "H22M")
import kf_own as Q0  # noqa: E402
import km_cal as KC  # noqa: E402

C, O, K, R = Q0.C, Q0.O, Q0.K, Q0.R
SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22m/"
AUT = Q0.AUT
H = 22
_read, read_panel, read_f, read_exp, exp_visible, cat2 = Q0._read, Q0.read_panel, Q0.read_f, Q0.read_exp, Q0.exp_visible, Q0.cat2
F3_FULL, MON_FULL, m17, gmix = Q0.F3_FULL, Q0.MON_FULL, Q0.m17, Q0.gmix
classify_svod, with_gap = Q0.classify_svod, Q0.with_gap


def bars_full():
    return Q0.bars_full(cache=SCR + "close_full.parquet")


def calendar_new(X, dates_u, cal, exp):
    """M[d, cat] — PIT-коэффициенты (как в kf_own.calendar_full); tcat[d], tgt[d] — по календарю, видимому на d (km_cal)."""
    xi = X.index.to_numpy("datetime64[ns]")
    dev = X["dev"].to_numpy()
    ok = np.isfinite(dev)
    M = np.zeros((len(dates_u), 8))
    tcat = np.full(len(dates_u), -1)
    tgt = np.full(len(dates_u), np.datetime64("NaT"), dtype="datetime64[ns]")
    cache = {}
    sweep = cal.sweep([pd.Timestamp(d) for d in dates_u])
    for r, (d, vis) in enumerate(sweep):
        ev = exp_visible(exp, d)
        key = tuple(ev.to_numpy("datetime64[ns]").astype("int64"))
        if key not in cache:
            cache[key] = cat2(X.index, ev)
        cj = cache[key]
        pos = int(np.searchsorted(xi, d.to_datetime64(), side="right"))
        m = ok[:pos]
        if m.any():
            tot = dev[:pos][m].mean()
            for c in range(8):
                s = m & (cj[:pos] == c)
                if s.sum() >= 3:
                    M[r, c] = dev[:pos][s].mean() - tot
        t = KC.target_of(d, vis, H)
        if not pd.isna(t):
            tgt[r] = t
            tcat[r] = int(cat2([pd.Timestamp(t)], ev)[0])
    return M, tcat, tgt


class Ctx(Q0.Ctx):
    def __init__(self, P, F3, cal, exp):
        self.P, self.days, self.exp = P, cal, exp
        self.D = O.prep(O.frame(P, F3))
        self.X = C.market(P)
        self.du = np.sort(self.D["date"].unique())
        self.M, self.tcat, self.tgt = calendar_new(self.X, self.du, cal, exp)
        self.coef = C.coef_rows(self.D, self.du, self.M, self.tcat)
        self.tp_cal = self.tgt[np.searchsorted(self.du, self.D["date"].to_numpy("datetime64[ns]"))]
