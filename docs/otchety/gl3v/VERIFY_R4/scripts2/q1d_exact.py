"""Р4-V2 п.1: М17 точной (HARJ KL1, файлы KAL) против моего S1 KL1; потеря dev, разность full, бумаги, годы."""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q1_s1 import forecast, kl1, G

for scope, cut, steps, lo, hi in [("dev", "2021-12-31", range(2017, 2022), "2017-01-01", "2021-12-31"), ("full", "2026-02-27", range(2017, 2027), "2017-01-01", "2025-12-31")]:
    e = pd.read_parquet(G + "KAL/KAL.HARJ.KL1.%s.h1.parquet" % scope); e["date"] = pd.to_datetime(e["date"])
    fc = [c for c in e.columns if c.startswith("f")]
    print(scope, "KAL столбцы", list(e.columns), len(e))
    e = e.assign(fe=e[fc[0]] if len(fc) == 1 else np.exp(np.log(e[fc]).mean(axis=1)))
    s = kl1(forecast(pd.Timestamp(cut), steps, 1), pd.Timestamp("2021-12-31") if scope == "dev" else None)
    j = s.merge(e[["date", "ticker", "fe", "rv"]], on=["date", "ticker"], suffixes=("", "_e"))
    j = j[(j.date >= lo) & (j.date <= hi) & (j.rv > 0)]
    qs = j.rv / j.fc - np.log(j.rv / j.fc) - 1; qe = j.rv / j.fe - np.log(j.rv / j.fe) - 1
    ts, te = qs.groupby(j.ticker).mean(), qe.groupby(j.ticker).mean()
    print(f"  строк {len(j)}  M17 S1 {ts.mean():.6f}  точная {te.mean():.6f}  потеря {100*(ts.mean()/te.mean()-1):.4f} %  бумаг S1 не хуже: {(ts <= te).sum()} из 17")
    if scope == "full":
        yy = j.date.dt.year
        a = qs.groupby([yy, j.ticker]).mean().groupby(level=0).mean(); b = qe.groupby([yy, j.ticker]).mean().groupby(level=0).mean()
        print(pd.DataFrame({"S1": a.round(4), "точная": b.round(4)}).T.to_string())
