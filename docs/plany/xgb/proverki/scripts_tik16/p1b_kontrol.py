"""Контроль к п. 1(в): связь sn0_t со СЛЕДУЮЩЕЙ доходностью у MCFTR (-0,18) — это автокорреляция ряда или заглядывание?
Сравнение: равновесная доходность 17 бумаг (из `close` снимка), её выравнивание с MCFTR по сдвигам, sn0 против неё. Запуск: python3 -W ignore p1b_kontrol.py"""
import numpy as np, pandas as pd
from lib16 import *

df = panel()
df = df[df["date"] >= pd.Timestamp("2021-12-01")].copy()
df["r"] = df.groupby("ticker", sort=False)["close"].transform(lambda s: np.log(s).diff())
day = df.groupby("date").agg(r_eq=("r", "mean"), sn=("sn0", "mean"))
mc = pd.read_csv(R / "data/mcftr_iss.csv", parse_dates=["date"]).sort_values("date")
mc = mc[mc["date"] < LAST].set_index("date")
mc["r_mc"] = np.log(mc["close"]).diff()
m = day.join(mc[["r_mc"]], how="inner").loc["2022-01-03":]
print("n дней:", len(m))
print("corr(r_eq_t, r_MCFTR_{t+k}), Спирмен:", {k: round(m["r_eq"].corr(m["r_mc"].shift(-k), method="spearman"), 4) for k in (-2, -1, 0, 1)})
print("corr(sn_mean_t, r_eq_{t+k}), Спирмен:", {k: round(m["sn"].corr(m["r_eq"].shift(-k), method="spearman"), 4) for k in (-2, -1, 0, 1)})
print("corr(sn_mean_t, r_MCFTR_{t+k}), Спирмен:", {k: round(m["sn"].corr(m["r_mc"].shift(-k), method="spearman"), 4) for k in (-2, -1, 0, 1)})
print("автокорр r_eq (лаг 1):", round(m["r_eq"].corr(m["r_eq"].shift(-1), method="spearman"), 4), "; автокорр r_MCFTR (лаг 1):", round(m["r_mc"].corr(m["r_mc"].shift(-1), method="spearman"), 4))
# то же по годам 2022…2025: -0,18 держится во всех годах или это 2022?
for y in (2022, 2023, 2024, 2025):
    s = m[m.index.year == y]
    print(y, "sn_mean_t vs r_MCFTR_{t+1}:", round(s["sn"].corr(s["r_mc"].shift(-1), method="spearman"), 4), "; vs r_eq_{t+1}:", round(s["sn"].corr(s["r_eq"].shift(-1), method="spearman"), 4),
          "; автокорр r_MCFTR:", round(s["r_mc"].corr(s["r_mc"].shift(-1), method="spearman"), 4))
