"""C10, диагностика Е4 (потолок, dev): внутренняя архитектура h1 «ядро HAR-J + g» и её перенос на h5/h22.

Ряды h1 (вне выборки 2018–2021 по годам, мини-R как Е1; 2017 — g ≡ 0, то есть ядро, прогрева 2016 у ядра нет):
- INT  = ядро + g_LIN(ℓ, рычаг, объём, состав дня, M10 SBER) — 23 признака;
- INTn = то же без ℓ (без ML-каналов): чистая «эконометрика + признаки бустингов»;
- INTl = только ℓ (ANC-подобный контроль «смешивание»);
- INT+ = INT + g_GBM над INT (двухступенчато: деревья учат остаток INT; 0 деревьев ⇒ INT побитно);
- INTp = INT с признаками, сдвинутыми на 252 сессии (плацебо);
- HHg  = HH½ + g_GBM(рычаг, объём, состав дня);
- пулы √(INT·HH½), √(INT+·HH½).
Перенос: F5i = P5½^⅔·INT^⅓ (как F5c C9, но вместо HH½ — INT); HS22 не меняется.
DM — STAT_CARD (`c9_common`). Пишет только stdout.
"""
from __future__ import annotations

import sys
import warnings

import c10_common as K
import e1_resid as E1
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
NEW = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew",
       "e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"]
ELL = ["ellL", "ellX"]


def main():
    m, groups, hy = E1.frame(1)
    y, lk, hh = m["y"].to_numpy(), m["lk"].to_numpy(), hy["HH½"]
    X = m[ELL + NEW].to_numpy(float)
    Xn = m[NEW].to_numpy(float)
    Xl = m[ELL].to_numpy(float)
    Xp = np.column_stack([K.shift_sessions(m, X[:, j]) for j in range(X.shape[1])])
    ser = {}
    ser["INT"], p1 = E1.walk(m, y, lk, X, 1, "lin")
    ser["INTn"], p2 = E1.walk(m, y, lk, Xn, 1, "lin")
    ser["INTl"], p3 = E1.walk(m, y, lk, Xl, 1, "lin")
    ser["INTp"], p4 = E1.walk(m, y, lk, Xp, 1, "lin")
    ser["INT+"], p5 = E1.walk(m, y, ser["INT"], X, 1, "gbm")
    Xg = m[NEW[:13]].to_numpy(float)
    ser["HHg"], p6 = E1.walk(m, y, hh, Xg, 1, "gbm")
    print("точки R по годам:", {"INT": p1, "INTn": p2, "INTl": p3, "INTp": p4, "INT+": p5, "HHg": p6})
    ser["√(INT·HH½)"] = 0.5 * (ser["INT"] + hh)
    ser["√(INT+·HH½)"] = 0.5 * (ser["INT+"] + hh)
    ser["√(HHg·INT)"] = 0.5 * (ser["HHg"] + ser["INT"])
    ok = np.isfinite(hh)
    for win, msk in (("2018–2021 (активные годы)", ok & m["date"].dt.year.isin(E1.YEARS).to_numpy()), ("2017–2021 (весь dev, 2017 — ядро)", ok)):
        km = m[msk].reset_index(drop=True)
        print(f"\n## h1, окно {win}: строк {msk.sum()}\n{K.C.HEAD}")
        for bn, bv in (("ядро", lk), ("HH½", hh)):
            for nm, v in ser.items():
                print(K.C.fmt(K.row(km, y[msk], bv[msk], v[msk], 1, nm, bn)))
            print()
        for a, b in (("INT", "INTl"), ("INT", "INTn"), ("INT", "INTp"), ("INT+", "INT"), ("INTn", "INTp")):
            print(K.C.fmt(K.row(km, y[msk], ser[b][msk], ser[a][msk], 1, a, b)))
    # перенос в h5: F5i = P5½^⅔·INT^⅓ по (date, ticker) дня d
    k5 = K.core(5)
    h5 = K.hybrids(5, k5)
    s = m[["date", "ticker"]].assign(v=ser["INT"])
    j = k5[["date", "ticker"]].merge(s, on=["date", "ticker"], how="left", validate="one_to_one")["v"].to_numpy()
    y5 = k5["y"].to_numpy()
    f5i = (2 * h5["P5½"] + j) / 3
    msk = np.isfinite(f5i) & np.isfinite(h5["F5c"])
    km = k5[msk].reset_index(drop=True)
    print(f"\n## h5, перенос INT: строк {msk.sum()}\n{K.C.HEAD}")
    for bn in ("P5½", "F5c"):
        print(K.C.fmt(K.row(km, y5[msk], h5[bn][msk], f5i[msk], 5, "F5i = P5½^⅔·INT^⅓", bn)))
    print("OK e4")


if __name__ == "__main__":
    sys.exit(main())
