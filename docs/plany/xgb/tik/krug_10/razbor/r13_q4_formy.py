"""Q4: h1, T27st_0 и T12_27stv100 — М17 full (чтение А), 2019 и dev по всем 11 формам."""
from __future__ import annotations

import numpy as np
import pandas as pd

from r02_lib import R, m17

FORMS = ("exp", "T2a", "T2b", "T2p", "T2v", "T2c15", "T2c20", "T2c30", "T2c35", "T2c40", "T2c45")
res = {}
for stage in ("T27st_0", "T12_27stv100"):
    raw = pd.read_parquet(R / f"stroki_{stage}_h1.parquet")
    raw = raw[raw.rv.notna() & raw.tdate.notna() & (raw.rv > 0)].copy()
    raw["year"] = raw.date.dt.year
    for f in FORMS:
        d = raw.assign(f=raw[f"f_{f}"])
        r = d["rv"] / d["f"]
        d["loss"] = r - np.log(r) - 1
        dv = d[(d.tdate <= "2021-12-31") & d.year.between(2017, 2021)]
        res[(stage, f)] = (m17(d), m17(d, [2019]), m17(dv, range(2017, 2022)))
t = pd.DataFrame(res, index=["full", "2019", "dev"]).T
print(t.round(4).to_string())
for stage in ("T27st_0", "T12_27stv100"):
    x = t.loc[stage]
    print(stage, "размах full: %.4f…%.4f (%.4f); 2019: %.4f…%.4f; dev: %.4f…%.4f" % (x.full.min(), x.full.max(), x.full.max() - x.full.min(), x["2019"].min(), x["2019"].max(), x.dev.min(), x.dev.max()))
t.to_csv(R / "q4_formy.csv")
