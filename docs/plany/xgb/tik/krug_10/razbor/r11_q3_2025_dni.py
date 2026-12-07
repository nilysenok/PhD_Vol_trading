"""Q3 добавка: где вредят деревья на h1 в 2025 (5379 строк в году против ~4300 — строки выходных дней): вклад по дню недели даты прогноза и по типу строки."""
from __future__ import annotations

import numpy as np
import pandas as pd

from r02_lib import diff_rows, load

pd.set_option("display.width", 200)
for H, stage in ((1, "T12_27stv100"), (5, "T12_27stv100"), (22, "T12_27stv100")):
    a, b = load("T27st_0", H, "T2v"), load(stage, H, "T2v")
    m = diff_rows(a, b)
    m["wd"] = m["date"].dt.dayofweek
    m["вых"] = np.where(m["wd"] >= 5, "сб/вс", "будни")
    print(f"\nh{H} {stage} против st: разность по типу дня и годам (вклад в М17)")
    t = m.pivot_table(index="year", columns="вых", values="dc", aggfunc=["sum", "size"])
    print(t.round(4).to_string())
    x = m[(m.year == 2025)]
    print("  2025: средний dloss на строку: будни %.4f, выходные %.4f; ln f_tree/f_st: будни %.3f, вых %.3f; rv медиана: будни %.5f, вых %.5f" % (
        (x[x.wd < 5].loss_b - x[x.wd < 5].loss_a).mean(), (x[x.wd >= 5].loss_b - x[x.wd >= 5].loss_a).mean(),
        np.log(x[x.wd < 5].f_b / x[x.wd < 5].f_a).mean(), np.log(x[x.wd >= 5].f_b / x[x.wd >= 5].f_a).mean(), x[x.wd < 5].rv.median(), x[x.wd >= 5].rv.median()))
    y = m[m.year != 2025]
    print("  выходные в других годах: строк", int((y.wd >= 5).sum()))
