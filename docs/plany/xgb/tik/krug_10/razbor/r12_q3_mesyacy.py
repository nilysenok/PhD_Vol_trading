"""Q3 добавка: в годах 2020 и 2022 — вред деревьев (T12_27stv100 против st) по месяцам даты прогноза."""
from __future__ import annotations

import pandas as pd

from r02_lib import diff_rows, load

for H in (1, 5, 22):
    m = diff_rows(load("T27st_0", H, "T2v"), load("T12_27stv100", H, "T2v"))
    m["mon"] = m["date"].dt.to_period("M")
    for y in (2020, 2022):
        x = m[m.year == y].groupby("mon")["dc"].sum()
        top = x.sort_values(ascending=False).head(3)
        print(f"h{H} {y}: год {x.sum():+.4f}; три худших месяца: " + ", ".join(f"{k} {v:+.4f}" for k, v in top.items()) + f"; остальные 9 мес. {x.sum() - top.sum():+.4f}")
