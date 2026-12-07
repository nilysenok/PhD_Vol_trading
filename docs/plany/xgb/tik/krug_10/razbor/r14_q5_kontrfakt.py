"""Q5: контрфактуалы «без взгляда в будущее» для опор без деревьев (форма T2v): М17 full / 2019 / dev при правилах, использующих ТОЛЬКО обучающие пары якоря.
f_контр = f_X · exp(опора_контр − yhat_X) — поправка формы (s²) НЕ пересчитывается (оценка, не новый счёт ступени). Ничего не пишется в пакет и данные.
Варианты (r06): clipJ — скачки обрезаны диапазоном обучающих пар; clip — все регрессоры; q1 — нижняя граница по 1-му процентилю цели обучения; bnd — выход за границу даёт границу, а не среднее."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_ryad, st31_reg as G
from r02_lib import R
from r06_fit import run

pd.set_option("display.width", 220)
P = st25_ryad.load_panel()
PR = G.prep(P)
VARS = ["base", "clipJ", "clip", "q1", "bnd", "clipJ+bnd", "clip+bnd", "q1+bnd", "clipJ+q1+bnd", "clip+q1+bnd"]


def m17_(d: pd.DataFrame, years=None) -> float:
    x = d if years is None else d[d.year.isin(list(years))]
    return float(x.groupby("ticker")["loss"].mean().mean())


rows = []
for H in (1, 5, 22):
    for name in ("lpeg", "lp62g", "l062k", "lpek"):
        raw = pd.read_parquet(R / f"stroki_T27{name}_0_h{H}.parquet")
        raw = raw[raw.rv.notna() & raw.tdate.notna() & (raw.rv > 0)].copy()
        for v in VARS:
            dg = run(P, name, H, v, PR)[["ticker", "date", "opora", "repl"]].rename(columns={"opora": "op_c", "repl": "repl_c"})
            d = raw.merge(dg, on=["ticker", "date"], how="left")
            assert d["op_c"].notna().all()
            f = d["f_T2v"] * np.exp(d["op_c"] - d["yhat"])
            r = d["rv"] / f
            d["loss"] = r - np.log(r) - 1
            d["year"] = d.date.dt.year
            dv = d[(d.tdate <= "2021-12-31") & d.year.between(2017, 2021)]
            rows.append(dict(h=H, op=name, var=v, full=m17_(d), y2019=m17_(d, [2019]), dev=m17_(dv, range(2017, 2022)), y2022=m17_(d, [2022]), n_repl=int(d.repl_c.sum())))
        print(H, name, flush=True)
t = pd.DataFrame(rows)
t.to_csv(R / "q5_kontrfakt.csv", index=False)
for H in (1, 5, 22):
    x = t[t.h == H].pivot(index="var", columns="op", values="full").loc[VARS]
    print(f"\nh{H}: М17 full (форма T2v; st на h{H}: см. отчёт)")
    print(x.round(4).to_string())
    x = t[t.h == H].pivot(index="var", columns="op", values="dev").loc[VARS]
    print(f"h{H}: dev")
    print(x.round(4).to_string())
    x = t[t.h == H].pivot(index="var", columns="op", values="y2019").loc[VARS]
    print(f"h{H}: 2019")
    print(x.round(4).to_string())
