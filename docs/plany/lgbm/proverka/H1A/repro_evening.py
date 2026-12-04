"""G3: что такое `volume` панели (все бары календарной даты или основная сессия) и как размечена вечерняя сессия.
Только dev: бары begin < 2021-12-31."""
import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

EXT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v"
CUT = pd.Timestamp("2021-12-31")
panel = data.load("dev", "diss")
rows = []
for t in ["SBER", "AFLT", "LKOH", "MOEX", "HYDR"]:
    b = pd.read_parquet(f"{EXT}/data/iss_check/bars_10m_full/{t}.parquet", filters=[("begin", "<", CUT)])
    b["d"] = b["begin"].dt.normalize()
    hm = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    main = (hm >= 600) & (hm <= 1120)
    ev = hm >= 1140
    allv = b.groupby("d")["volume"].sum()
    mainv = b[main].groupby("d")["volume"].sum()
    evv = b[ev].groupby("d")["volume"].sum()
    p = panel[panel.ticker == t].set_index("date")
    j = pd.DataFrame({"pv": p["volume"], "all": allv, "main": mainv, "ev": evv}).dropna(subset=["pv"])
    ra, rm = (j["pv"] / j["all"]), (j["pv"] / j["main"])
    r = np.log(b["close"]).diff()
    rv_all = (r ** 2).groupby(b["d"]).sum()
    rv_main_only = None
    jr = pd.DataFrame({"rv": p["rv"], "rv_all": rv_all}).dropna()
    rows.append({"t": t, "n": len(j), "share_vol_eq_all": float((ra - 1).abs().le(1e-9).mean()),
                 "share_vol_eq_main": float((rm - 1).abs().le(1e-9).mean()),
                 "median_ev_over_all": float((j["ev"] / j["all"]).median()),
                 "share_rv_eq_allbars": float(((jr["rv"] / jr["rv_all"] - 1).abs() <= 1e-9).mean())})
    # разметка вечера: бары с begin дня d после 18:40 принадлежат дате d (штамп календарной даты)
    last = b.groupby("d")["begin"].max().dt.hour.value_counts().head(3).to_dict()
    print(t, "последний бар дня, час: ", last, "| бары после полуночи (ч<6):", int((b["begin"].dt.hour < 6).sum()))
print(pd.DataFrame(rows).to_string())
