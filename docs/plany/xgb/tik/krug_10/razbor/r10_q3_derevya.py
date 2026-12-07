"""Q3: деревья против опоры без деревьев: T12_27stv100 против T27st_0 (h1, h5, h22) и T27stu25 против T27st_0 (h5, h22) — разность М17 по годам и бумагам,
концентрация по строкам внутри года, знак и размер поправки деревьев (ln прогноза с деревьями − ln опоры = yhat_деревья − yhat_опоры; и итоговый ln(f/f_опоры) с формой)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from r02_lib import R, diff_rows, load, m17

pd.set_option("display.width", 220)
FORM = {("T12_27stv100", 1): "T2v", ("T12_27stv100", 5): "T2v", ("T12_27stv100", 22): "T2v",("T27stu25", 5): "T2v", ("T27stu25", 22): "T2v"}
JOBS = [("T12_27stv100", 1), ("T12_27stv100", 5), ("T12_27stv100", 22), ("T27stu25", 5), ("T27stu25", 22)]
OUT = {}
for stage, H in JOBS:
    a, b = load("T27st_0", H, "T2v"), load(stage, H, FORM[(stage, H)])
    m = diff_rows(a, b)
    m["corr"] = m["yhat_b"] - m["yhat_a"]        # поправка деревьев в логарифме (опора одна и та же: yhat T27st_0 = ряд опоры)
    m["lnr"] = np.log(m["f_b"] / m["f_a"])       # итог с формой
    tot = m["dc"].sum()
    print(f"\n######## {stage} h{H} (форма {FORM[(stage, H)]}) против T27st_0: M17 {m17(a):.4f} → {m17(b):.4f}; разность {tot:+.4f}; 2019: {m17(a, [2019]):.4f} → {m17(b, [2019]):.4f}")
    g = m.groupby("year").agg(dM=("dc", "sum"), строк=("dc", "size"), corr_mean=("corr", "mean"), corr_med=("corr", "median"), corr_sd=("corr", "std"),
                              lnr_mean=("lnr", "mean"), доля_хуже=("dc", lambda s: float((s > 0).mean())))
    # внутри года: доля положительного вклада, даваемая 20 самыми вредными строками года
    def top20(x):
        pos = x[x > 0].sort_values(ascending=False)
        return float(pos.iloc[:20].sum() / pos.sum()) if len(pos) else np.nan
    g["топ20_доля_вреда"] = m.groupby("year")["dc"].apply(top20)
    g["вред_сумма"] = m.groupby("year")["dc"].apply(lambda s: s[s > 0].sum())
    g["польза_сумма"] = m.groupby("year")["dc"].apply(lambda s: s[s < 0].sum())
    # М17 года опоры и деревьев (внутригодовое среднее по 17 бумагам)
    g["M17_опора"] = [m17(a, [y]) for y in g.index]
    g["M17_дер"] = [m17(b, [y]) for y in g.index]
    print(g.round(4).to_string())
    print("  по бумагам:", "  ".join(f"{t}:{v:+.3f}" for t, v in m.groupby("ticker")["dc"].sum().round(3).items()))
    OUT[(stage, H)] = g
    g.to_csv(R / f"q3_{stage}_h{H}.csv")
    m.groupby("ticker")["dc"].sum().to_csv(R / f"q3_bumagi_{stage}_h{H}.csv")
    # какие строки
    s = m.sort_values("dc", ascending=False)["dc"].cumsum()
    pos = m[m.dc > 0]["dc"].sum()
    print(f"  суммарный вред {pos:.4f} (строк {int((m.dc > 0).sum())}), польза {m[m.dc < 0]['dc'].sum():.4f}; топ-20 строк дают {s.iloc[19]:.4f}, топ-200 {s.iloc[199]:.4f}, топ-2000 {s.iloc[1999]:.4f}")
    print(f"  общий средний знак поправки: {m['corr'].mean():+.4f} (по годам 2017–2021: {m[m.year <= 2021]['corr'].mean():+.4f}; 2022–2025: {m[m.year >= 2022]['corr'].mean():+.4f}); итог ln(f/f_опоры) {m['lnr'].mean():+.4f}")
    t = m.sort_values("dc", ascending=False).head(6)
    print(t[["ticker", "date", "rv", "f_a", "f_b", "corr", "dc"]].round(4).to_string(index=False))
