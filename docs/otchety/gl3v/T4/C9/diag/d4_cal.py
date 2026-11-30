"""C9 диагностика: календарь дня цели t⁺ над текущим F (h1 — HH½; h5 — P5½), только dev, сохранённые ряды; stdout.
Классы (известны на d: календарь торгов): Δ = календарных дней d → t⁺ (h1: 1 / 3 / прочие), день недели t⁺,
последний торговый день месяца t⁺, третий четверг марта/июня/сентября/декабря (приближение экспирации; в листе кодера —
PIT-календарь экспираций проекта, № 94). Оракул класса (в выборке, потолок) и PIT помесячно (c_класс/c_all).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C9/diag/d4_cal.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c9_common as C  # noqa: E402


def classes(k: pd.DataFrame) -> dict:
    d = pd.to_datetime(k["date"])
    tp = pd.to_datetime(k["tp"])
    gap = (tp - d).dt.days.to_numpy()
    allt = np.sort(tp.unique())
    s = pd.Series(allt)
    last_m = set(s.groupby(s.dt.to_period("M")).max())
    third_thu = tp.apply(lambda t: t.month in (3, 6, 9, 12) and t.weekday() == 3 and 15 <= t.day <= 21).to_numpy()
    return {
        "Δ": np.where(gap == 1, 0, np.where(gap == 3, 1, 2)),
        "день недели t⁺": tp.dt.weekday.clip(upper=4).to_numpy(),
        "конец месяца t⁺": tp.isin(last_m).to_numpy().astype(int),
        "экспирация t⁺ (прибл.)": third_thu.astype(int),
    }


def run(unit_name, h, base_name):
    u = C.unit(unit_name)
    k = u["key"]
    y = k["y"].to_numpy()
    base = C.as_ln(u["series"]["F"])
    q0 = C.qlike(y, base)
    m0 = C.m17(k, q0)
    print(f"\n######## h{h}: база {base_name} М17 {m0:.5f}")
    u_ = np.log(y) - base
    for name, cl in classes(k).items():
        vals, cnt = np.unique(cl, return_counts=True)
        means = {int(v): round(float(u_[cl == v].mean()), 3) for v in vals}
        # оракул: множитель класса в выборке относительно общего
        r = y / np.exp(base)
        c_all = r.mean()
        lf = base.copy()
        for v in vals:
            lf[cl == v] += np.log(r[cl == v].mean() / c_all)
        mo = C.m17(k, C.qlike(y, lf))
        lcs, lca = C.pit_state_level(k, y, base, cl, h, kind="arith", min_n=150)
        rr = C.row(k, y, base, base + lcs - lca, h, f"PIT {name}", base_name)
        print(f"{name}: строк {dict(zip(vals.tolist(), cnt.tolist()))}; mean ln(y/F) {means}; оракул класса Δ {100 * (1 - mo / m0):+.3f} %")
        print("   ", C.fmt(rr))
        lcs, lca = C.pit_state_level(k, y, base, cl, h, kind="lmean", min_n=150)
        print("    [lmean]", C.fmt(C.row(k, y, base, base + lcs - lca, h, f"PIT-lmean {name}", base_name)))


run("T4C8H1.unit_h1_O.pkl", 1, "HH½")
run("T4C8H5.unit_h5_O.pkl", 5, "P5½")
