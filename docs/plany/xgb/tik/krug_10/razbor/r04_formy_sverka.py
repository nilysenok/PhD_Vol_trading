"""Сверка: какая форма даёт числа раздела (г) отчёта для опор на h1 (full / 2019 / dev) — по всем 11 формам."""
from __future__ import annotations

import pandas as pd

from r02_lib import R, load, m17

FORMS = ("exp", "T2a", "T2b", "T2p", "T2v", "T2c15", "T2c20", "T2c25", "T2c30", "T2c35", "T2c40", "T2c45")
cols = [c[2:] for c in pd.read_parquet(R / "stroki_T27st_0_h1.parquet").columns if c.startswith("f_")]
print("формы в файле:", cols)
for o in ("l062k", "lpek", "lp62k", "lpeg", "st"):
    for f in cols:
        d = load(f"T27{o}_0", 1, f)
        dv = d[d.date <= "2021-12-31"]
        print(f"{o:6s} {f:6s} full {m17(d):.4f} 2019 {m17(d, [2019]):.4f} dev {m17(dv, range(2017, 2022)):.4f}")
