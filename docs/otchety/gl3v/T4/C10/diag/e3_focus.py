"""C10, диагностика Е3 (потолок, dev): уточнение кандидатов после Е1/Е2.

(а) h1: рычаг + объём (G4 + G5) и их сочетания с прежними блоками над опорой HH½ и над ядром HAR-J — LIN и GBM под мини-R
    (как Е1), плацебо 252; разложение по годам и бумагам.
(б) h22: доверие по состоянию между «быстрой» (персистентной) и «медленной» (возвращающейся к среднему) компонентами:
    ln F = ln A + κ_s(d)·(ln B − ln A), κ_s — PIT помесячно по σ-терцилю (`c9_common.pit_weight_state`), сетка 0…1 шаг 0,05;
    пары (A, B): (M22, P5½), (M22, ITER22), (HS22, ITER22), (DIR22, ITER22); ITER22/DIR22 — из Е2 (импорт функций).
(в) h5: то же для (P5½, ITER5) и (F5c, HH½ → h5 через рекурсию INJ5).
Пишет только stdout.
"""
from __future__ import annotations

import sys
import warnings

import c10_common as K
import e1_resid as E1
import e2_h22agg as E2
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)


def part_a():
    m, groups, hy = E1.frame(1)
    y, lk = m["y"].to_numpy(), m["lk"].to_numpy()
    oos = m["date"].dt.year.isin(E1.YEARS).to_numpy() & np.isfinite(hy["HH½"])
    sets = {
        "G4+G5 (рычаг + объём)": ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250"],
        "G4+G5+G2": ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"],
        "G5 только vol22": ["vol22"],
        "G4 только rn1, rn5": ["rn1", "rn5"],
        "ядро: G10+G4+G5+G2+G11 (внутренняя поправка)": ["ellL", "ellX", "r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250",
                                                        "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew", "e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"],
    }
    for oname, off in (("Б HH½", hy["HH½"]), ("К ядро", lk)):
        m["lk_s"] = off
        print(f"\n### (а) h1, опора {oname}\nнабор | признаков | М17 | Δ % к опоре | SE % | MDE % | p DM | лет лучше из 4 | R²_u | точка R по годам")
        for nm, cols in sets.items():
            X = m[cols].to_numpy(float)
            Xp = np.column_stack([K.shift_sessions(m, X[:, j]) for j in range(X.shape[1])])
            for tag, XX, kind in (("LIN", X, "lin"), ("LIN плацебо", Xp, "lin"), ("GBM", X, "gbm")):
                eta, pts = E1.walk(m, y, off, XX, 1, kind)
                la = E1.line(f"{nm}, {tag}", XX.shape[1], m, y, off, eta, oos, 1, pts)
                if nm.startswith("G4+G5 (") and tag == "LIN" and oname.startswith("Б"):
                    kk = m[oos].reset_index(drop=True)
                    lb = K.qlike(y[oos], off[oos])
                    tk = kk["ticker"].to_numpy()
                    nb = sum(la[tk == t].mean() < lb[tk == t].mean() for t in np.unique(tk))
                    yrs = kk["date"].dt.year.to_numpy()
                    print(f"   бумаг лучше {nb} из 17; по годам Δ %: "
                          + ", ".join(f"{Y}: {100 * (1 - K.m17(kk, la, yrs == Y) / K.m17(kk, lb, yrs == Y)):+.2f}" for Y in E1.YEARS))
                if kind == "lin" and tag == "LIN" and oname.startswith("К") and nm.startswith("ядро"):
                    print(f"   (справочно) та же строка против HH½: М17 HH½ {K.m17(m[oos].reset_index(drop=True), K.qlike(y[oos], hy['HH½'][oos])):.5f}")


def mix_rows(h, key, y, pairs, bases):
    st, _ = K.C.pit_state_sigma(key[["date", "ticker", "tp", "y"]], y, h)
    grid = np.linspace(0, 1, 21)
    for nmA, A, nmB, B in pairs:
        ok = np.isfinite(A) & np.isfinite(B)
        kk = key[ok].reset_index(drop=True)
        w_all, _ = K.C.pit_weight(kk, y[ok], A[ok], B[ok], grid=grid)
        w_st = K.C.pit_weight_state(kk, y[ok], A[ok], B[ok], st[ok], grid=grid)
        for tag, w in (("PIT κ общий", w_all), ("PIT κ по σ-состоянию", w_st)):
            f = (1 - w) * A[ok] + w * B[ok]
            for bn, bv in bases.items():
                print(K.C.fmt(K.row(kk, y[ok], bv[ok], f, h, f"{nmA}→{nmB}, {tag}", bn)))
        yrs = kk["date"].dt.year.to_numpy()
        print("   κ по состоянию (среднее за год, низк/сред/выс):",
              {int(Y): [round(float(w_st[(yrs == Y) & (st[ok] == s)].mean()), 2) for s in (0, 1, 2)] for Y in np.unique(yrs)})


def part_bc():
    p = E2.panel_rv()
    W = E2.windows(p)
    k1 = K.core(1)
    hh = K.hybrids(1, k1)["HH½"]
    pk = p[["date", "ticker"]].merge(k1[["date", "ticker"]].assign(hh=hh), on=["date", "ticker"], how="left", validate="one_to_one")
    for h in (22, 5):
        fc = E2.forecasts(h, p, W, pk["hh"].to_numpy())
        key = K.core(h)
        m = key.merge(p[["date", "ticker"]].assign(**fc), on=["date", "ticker"], how="left", validate="one_to_one")
        hy = K.hybrids(h, m)
        y = m["y"].to_numpy()
        print(f"\n### ({'б' if h == 22 else 'в'}) h{h}: доверие по состоянию\n{K.C.HEAD}")
        if h == 22:
            p5 = K.other_h(5, m, "hyb")
            pairs = [("M22", hy["M22"], "P5½", p5), ("M22", hy["M22"], "ITER22", m["ITER"].to_numpy()),
                     ("HS22", hy["HS22"], "ITER22", m["ITER"].to_numpy()), ("DIR22", m["DIR"].to_numpy(), "ITER22", m["ITER"].to_numpy()),
                     ("HS22", hy["HS22"], "P5½", p5)]
            bases = {"M22": hy["M22"], "HS22": hy["HS22"]}
        else:
            pairs = [("P5½", hy["P5½"], "ITER5", m["ITER"].to_numpy()), ("F5c", hy["F5c"], "INJ5", m["INJ"].to_numpy())]
            bases = {"P5½": hy["P5½"], "F5c": hy["F5c"]}
        mix_rows(h, m, y, pairs, bases)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "abc"
    if "a" in what:
        part_a()
    if "b" in what or "c" in what:
        part_bc()
    print("OK e3")
