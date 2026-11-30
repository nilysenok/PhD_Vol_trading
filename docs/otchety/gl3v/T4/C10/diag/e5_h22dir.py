"""C10, диагностика Е5 (потолок, dev, «исследовательская, после просмотра» Е2/Е3): прямое ядро DIR22 (общие наклоны
log-HAR, свободные члены бумаг, PIT-уровень c_Y с обрезкой Q₀,₉₉) как альтернативная параметризация ядра h22 и его место
в гибриде: DIR22 против ядра FIX; DIR22^⅔·P5½^⅓ (замена M22 в HS22); √(HS22·DIR22); PIT κ HS22 → DIR22.
Ряды DIR/ITER — функции Е2 (без изменений). Пишет только stdout.
"""
from __future__ import annotations

import sys
import warnings

import c10_common as K
import e2_h22agg as E2
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    p = E2.panel_rv()
    W = E2.windows(p)
    k1 = K.core(1)
    hh = K.hybrids(1, k1)["HH½"]
    pk = p[["date", "ticker"]].merge(k1[["date", "ticker"]].assign(hh=hh), on=["date", "ticker"], how="left", validate="one_to_one")
    fc = E2.forecasts(22, p, W, pk["hh"].to_numpy())
    key = K.core(22)
    m = key.merge(p[["date", "ticker"]].assign(**fc), on=["date", "ticker"], how="left", validate="one_to_one")
    hy = K.hybrids(22, m)
    y = m["y"].to_numpy()
    p5 = K.other_h(5, m, "hyb")
    d22 = m["DIR"].to_numpy()
    ser = {"DIR22": d22, "DIR22^⅔·P5½^⅓": (2 * d22 + p5) / 3, "√(HS22·DIR22)": 0.5 * (hy["HS22"] + d22),
           "√(ядро·DIR22)": 0.5 * (m["lk"].to_numpy() + d22)}
    ok = np.isfinite(hy["HS22"]) & np.isfinite(p5) & np.isfinite(d22)
    kk = m[ok].reset_index(drop=True)
    w, _ = K.C.pit_weight(kk, y[ok], hy["HS22"][ok], d22[ok], grid=np.linspace(0, 1, 21))
    ser["HS22→DIR22, PIT κ"] = np.full(len(m), np.nan)
    ser["HS22→DIR22, PIT κ"][ok] = (1 - w) * hy["HS22"][ok] + w * d22[ok]
    print(f"строк {ok.sum()}; κ по годам:", {int(Y): round(float(w[kk['date'].dt.year == Y].mean()), 2) for Y in range(2017, 2022)})
    print(K.C.HEAD)
    for bn, bv in (("ядро FIX", m["lk"].to_numpy()), ("M22", hy["M22"]), ("HS22", hy["HS22"])):
        for nm, v in ser.items():
            print(K.C.fmt(K.row(kk, y[ok], bv[ok], v[ok], 22, nm, bn)))
        print()
    tk = kk["ticker"].to_numpy()
    lb, la = K.qlike(y[ok], hy["HS22"][ok]), K.qlike(y[ok], d22[ok])
    print("DIR22 против HS22 по бумагам, Δ %:", {t: round(100 * (1 - la[tk == t].mean() / lb[tk == t].mean()), 1) for t in np.unique(tk)})
    print("OK e5")


if __name__ == "__main__":
    sys.exit(main())
