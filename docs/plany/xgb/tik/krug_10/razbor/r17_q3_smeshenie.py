"""Q3 добавка: смещение в логарифме по годам: среднее ln(rv) − yhat для опоры st (T27st_0) и для опоры с общими деревьями (T12_27stv100), h1, h5, h22.
Если у опоры на строках года y−1, y−2… смещение иное, чем на строках года y, деревья учат прошлое смещение (поправка отрицательна всегда)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from r02_lib import R

pd.set_option("display.width", 200)
for H in (1, 5, 22):
    out = {}
    for stage in ("T27st_0", "T12_27stv100"):
        d = pd.read_parquet(R / f"stroki_{stage}_h{H}.parquet")
        d = d[d.rv.notna() & (d.rv > 0)].copy()
        d["year"] = d.date.dt.year
        d["b"] = np.log(d.rv) - d.yhat
        out[stage] = d.groupby("year")["b"].mean()
    t = pd.DataFrame(out)
    t["деревья_минус_опора"] = t["T12_27stv100"] - t["T27st_0"]
    print(f"\nh{H}: среднее ln(rv) − yhat по годам даты прогноза")
    print(t.round(3).T.to_string())
