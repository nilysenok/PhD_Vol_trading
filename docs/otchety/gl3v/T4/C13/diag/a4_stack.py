"""C13 a4: потолок межгоризонтного согласования на dev — QLIKE-оптимальная линейная комбинация ln-прогнозов дня d
разных горизонтов (h1 HG, h5 F5c, h22 HS22) и сильных рядов (HAR-C, GRU, P5½) для цели h ∈ {5, 22}.

Три оценки: (о) оракул — подгонка и счёт на всём dev; (б-П) — веса половин дат (чётные / нечётные месяцы) крест-накрест;
(PIT) — годовая переоценка по закрытым парам t⁺ < 1.1.Y (2017 — база). Свободный член общий; веса без ограничений.
Структурная версия (СС): ln F_h = ℓ + s·ρ^(h−1), ℓ и s дня d — по трём прогнозам дня МНК с весами горизонтов; ρ и веса — PIT по годам.
Только stdout; числа — потолок.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import c13_common as K


def qfit(Z, y, w=None):
    """b = argmin Σ w (y e^{−Zb} + Zb) (QLIKE по ln F = Z b), Z с константой."""
    ly = np.log(y)
    b0, *_ = np.linalg.lstsq(Z, ly, rcond=None)
    w = np.ones(len(y)) if w is None else w

    def f(b):
        e = Z @ b
        r = y * np.exp(-e)
        return float(np.sum(w * (r + e))) / len(y), Z.T @ (w * (1 - r)) / len(y)
    res = minimize(f, b0, jac=True, method="L-BFGS-B")
    return res.x


def tick_w(k, msk):
    """Веса строк 1/n_бумаги, чтобы цель подгонки совпадала с М17 (среднее по бумагам)."""
    tk = k["ticker"].to_numpy()
    n = pd.Series(msk.astype(int)).groupby(tk).transform("sum").to_numpy()
    return np.where(msk, 1.0 / np.maximum(n, 1), 0.0) * len(np.unique(tk))


def ev(k, y, base, lf, h, msk):
    a, b = K.m17(k, K.qlike(y, lf), msk), K.m17(k, K.qlike(y, base), msk)
    kk = k[msk].reset_index(drop=True)
    r = K.dm(kk, K.qlike(y, lf)[msk], K.qlike(y, base)[msk], h)
    yr = k["tp"].dt.year.to_numpy()
    yd = [K.pct(K.m17(k, K.qlike(y, lf), msk & (yr == Y)), K.m17(k, K.qlike(y, base), msk & (yr == Y))) for Y in range(2017, 2022) if (msk & (yr == Y)).any()]
    return f"{a:.5f} Δ {K.pct(a, b):+.2f} % p {r['p']:.3f} SE {r['se_pct']:.2f} | годы {yd}"


def build(h):
    k = K.frame(h)
    k = k[k["tp"] <= K.DEV_END].reset_index(drop=True)
    o = K.frame(22 if h == 5 else 5)[["date", "ticker"] + (["HS22", "GRU"] if h == 5 else ["F5c", "GRU", "HGd"])]
    o = o.rename(columns={"GRU": "GRUo"})
    k = k.merge(o, on=["date", "ticker"], how="left", validate="one_to_one")
    return k


SETS = {
    5: {"F5c": ["F5c"], "F5c+HG(d)": ["F5c", "HGd"], "F5c+HS22(d)": ["F5c", "HS22"], "F5c+HG+HS22 (3 горизонта)": ["F5c", "HGd", "HS22"],
        "компоненты F0,L,HH½,HS22(d)": ["F0", "L", "HHd", "HS22"], "F5c+HARC": ["F5c", "HARC"], "F5c+GRU5": ["F5c", "GRU"],
        "3 горизонта + GRU5 + GRU22(d)": ["F5c", "HGd", "HS22", "GRU", "GRUo"]},
    22: {"HS22": ["HS22"], "HS22+F5c(d)": ["HS22", "F5c"], "HS22+HG(d)": ["HS22", "HGd"], "HS22+F5c+HG (3 горизонта)": ["HS22", "F5c", "HGd"],
         "M22,P5d,HG(d)": ["M22", "P5d", "HGd"], "X,L,P5d,HG(d)": ["X", "L", "P5d", "HGd"], "HS22+GRU": ["HS22", "GRU"],
         "3 горизонта + GRU22 + GRU5(d)": ["HS22", "F5c", "HGd", "GRU", "GRUo"], "HS22+HARC22+HARC5d": ["HS22", "HARC22", "HARC5d"]},
}
for h in [int(a) for a in sys.argv[1:]] or [5, 22]:
    k = build(h)
    y = k["y"].to_numpy(float)
    base = k["F5c" if h == 5 else "HS22"].to_numpy()
    ok = np.ones(len(k), bool)
    for c in set(sum(SETS[h].values(), [])):
        ok &= np.isfinite(k[c].to_numpy())
    print(f"\n===== h{h} dev: строк {len(k)}, с полными входами {ok.sum()} =====")
    mon = k["date"].dt.month.to_numpy() % 2
    yr = k["tp"].dt.year.to_numpy()
    for nm, cols in SETS[h].items():
        Z = np.column_stack([np.ones(len(k))] + [np.nan_to_num(k[c].to_numpy()) for c in cols])
        wts = tick_w(k, ok)
        b = qfit(Z[ok], y[ok], wts[ok])
        lo = np.where(ok, Z @ b, base)
        # (б-П)
        lb = base.copy()
        for half in (0, 1):
            tr = ok & (mon == half)
            bb = qfit(Z[tr], y[tr], tick_w(k, tr)[tr])
            te = ok & (mon == 1 - half)
            lb[te] = Z[te] @ bb
        # PIT по годам t⁺ < 1.1.Y
        lp = base.copy()
        dyr = k["date"].dt.year.to_numpy()
        for Y in range(2018, 2022):
            tr = ok & (k["tp"] < pd.Timestamp(Y, 1, 1)).to_numpy()
            if tr.sum() < 3000:
                continue
            bb = qfit(Z[tr], y[tr], tick_w(k, tr)[tr])
            te = ok & (dyr == Y)
            lp[te] = Z[te] @ bb
        print(f"{nm:34s} веса оракула {np.round(b, 3).tolist()}")
        print(f"   оракул  {ev(k, y, base, lo, h, np.ones(len(k), bool))}")
        print(f"   (б-П)   {ev(k, y, base, lb, h, np.ones(len(k), bool))}")
        print(f"   PIT     {ev(k, y, base, lp, h, np.ones(len(k), bool))}")
