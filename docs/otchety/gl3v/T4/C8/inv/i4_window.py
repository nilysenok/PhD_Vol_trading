"""INV_P22, шаг 4 (только чтение): вклад неактивного начала (min_pool = 252 закрытых дат, гипотеза 6) — М17 записанных рядов на всём dev и на окне активности
якоря (d ≥ первый активный месяц RFit); М17 по годам; ℓ по годам.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/inv/i4_window.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import i0_load as L0  # noqa: E402

for H, name, pool, ellf in ((22, "P22", "M22", lambda c: 0.5 * (c["lx"] - c["ll"])), (1, "HH", "HH½", lambda c: c["llin"] - c["lb0"]),
                            (5, "ANC-L", "P5½", lambda c: c["ll"] - c["lf0"])):
    u = L0.unit(H)
    c = L0.ctx(u)
    s = u["series"]
    rf = u["rfit"][name]
    D0 = np.datetime64(pd.Timestamp(rf[rf.active]["D"].min()), "ns")
    m = c["d"] >= D0
    core = np.asarray(s["B0"], float) if H != 5 else u["col"]["lf0"]
    out = {}
    for n, v in (("B0", s["B0"]), ("core", core), (name, s[name]), (pool, s[pool])):
        v = np.asarray(v, float)
        out[n] = (L0.m17(c, v), L0.m17(c, v, m), L0.m17(c, v, ~m))
    print(f"h{H}: первый активный месяц {str(D0)[:10]}; строк до него {(~m).sum()} из {len(m)}")
    for n, (a, b, e) in out.items():
        print(f"  {n:6s} М17 весь dev {a:.6f} ({100 * (a / out['B0'][0] - 1):+.2f} % к B0); окно активности {b:.6f} ({100 * (b / out['B0'][1] - 1):+.2f} %);"
              f" до активности {e:.6f} ({100 * (e / out['B0'][2] - 1):+.2f} %)")
    yr = pd.to_datetime(u["key"]["date"]).dt.year.to_numpy()
    ell = ellf(u["col"])
    print("  ℓ по годам:", {int(y): round(float(ell[yr == y].mean()), 4) for y in np.unique(yr)})
