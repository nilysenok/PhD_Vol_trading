"""Печать компактных (≤ 60 знаков) таблиц «20 строк с наибольшим вкладом» из top20_h1_<опора>.csv (r05). Колонки: бумага, дата прогноза, rv цели, f st, f опоры X, J_t, наибольший лаг скачка (лаг),
замена (в — z выше верхней границы → среднее; н — нет), вклад в разность М17."""
from __future__ import annotations

import pandas as pd

from r02_lib import R


def num(x: float) -> str:
    return f"{x:.4f}".lstrip("0") if abs(x) < 1 else f"{x:.2f}"


for name in ("lpeg", "lp62g", "l062k", "lpek"):
    d = pd.read_csv(R / f"top20_h1_{name}.csv", parse_dates=["date"])
    print(f"\n{name}: 20 строк с наибольшим вкладом (st → {name}), h1")
    print("бум  дата      rv    f_st  f_X   J_t   лаг(k)  зам вклад")
    for _, r in d.iterrows():
        lags = {5: r.j5, 6: r.j6, 8: r.j8, 10: r.j10, 12: r.j12}
        k = max(lags, key=lags.get)
        zam = {0: "н", 1: "б", 2: "н", 3: "в"}[int(r.why)] if not r.repl else {1: "б", 2: "н", 3: "в"}[int(r.why)]
        zam = ("в" if int(r.why) == 3 else "н/ниж" if int(r.why) == 2 else "б") if r.repl else "н"
        print(f"{r.ticker:4s} {r.date:%d.%m.%y} {num(r.rv):>5s} {num(r.f_a):>5s} {num(r.f_b):>5s} {num(r.j0):>5s} {num(lags[k]):>5s}({k:>2d}) {zam:>3s} {r.dc:.4f}")
