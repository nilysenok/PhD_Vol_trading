"""RAZBOR_9 diag d2: HAR-J h5 — чем объясняются 17 свободных членов Cjfe (основание карточки LIST_HJ5).

Факт: общий свободный член (S4 P1) уже проверен и не прошёл (42): потеря 1,46 %, граница 3,26 %
(`T1/S4/S4_DEV.md`). Повторять его нельзя (п. 17 Ж-315). Новая гипотеза для карточки: разность
свободных членов бумаг — это в основном долгий уровень бумаги, поэтому α_i ≈ α + κ·m_i, где m_i —
PIT-среднее ln RV бумаги (2 параметра вместо 17).

Что считается (dev, сохранённые ряды KL0, без подгонки модели):
1. δ_i,Y = среднее ln(F_Cjfe / F_P1) по строкам бумаги i в году Y — разность уровней, которую дают свои
   свободные члены (наклоны у двух версий почти одинаковы; остаток разности — их расхождение);
2. m_i,Y = среднее ln RV бумаги по всем датам ≤ 31.12.(Y−1) с начала данных (PIT), минус среднее по бумагам;
3. корреляция и R² линейной связи δ ~ m по 85 точкам (17 × 5) и по годам;
4. где теряет P1: разность QLIKE P1 − Cjfe (KL1) по бумагам и её связь с |m_i|.
Это описание, не прогноз и не выбор. Запуск: python3 docs/otchety/gl3v/RAZBOR_9/diag/d2_harj_h5_intercepts.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common_diag import REGEN, daily_rv_dev, qlike, save


def load(name: str) -> pd.DataFrame:
    d = pd.read_parquet(REGEN / f"T1/{name}")
    d["date"] = pd.to_datetime(d["date"])
    return d[pd.to_datetime(d["tp"]) <= pd.Timestamp("2021-12-31")]


def main() -> int:
    c0, p0 = load("T1s4.Cjfe.KL0.dev.h5.parquet"), load("T1s4.P1.KL0.dev.h5.parquet")
    c1, p1 = load("T1s4.Cjfe.KL1.dev.h5.parquet"), load("T1s4.P1.KL1.dev.h5.parquet")
    k = ["date", "ticker"]
    x = c0[k + ["rv", "f"]].merge(p0[k + ["f"]], on=k, suffixes=("_c", "_p"), validate="one_to_one")
    x["year"] = x["date"].dt.year
    x["d"] = np.log(x["f_c"] / x["f_p"])
    rv = daily_rv_dev()
    rv["lrv"] = np.log(rv["rv"])
    rows = []
    for (t, y), g in x.groupby(["ticker", "year"]):
        hist = rv[(rv["ticker"] == t) & (rv["date"] <= pd.Timestamp(f"{y - 1}-12-31"))]["lrv"]
        rows.append({"ticker": t, "year": y, "delta": g["d"].mean(), "sd_delta_in_year": g["d"].std(),
                     "m_raw": hist.mean(), "lnL_raw": float(np.log(np.exp(hist).mean()))})
    tab = pd.DataFrame(rows)
    tab["m"] = tab["m_raw"] - tab.groupby("year")["m_raw"].transform("mean")
    tab["lnL"] = tab["lnL_raw"] - tab.groupby("year")["lnL_raw"].transform("mean")
    tab["delta_c"] = tab["delta"] - tab.groupby("year")["delta"].transform("mean")
    r = np.corrcoef(tab["m"], tab["delta_c"])[0, 1]
    kappa = np.polyfit(tab["m"], tab["delta_c"], 1)[0]
    print(f"точек {len(tab)}; corr(δ, m) = {r:.3f}; R² = {r * r:.3f}; наклон κ = {kappa:.3f}")
    rl = np.corrcoef(tab["lnL"], tab["delta_c"])[0, 1]
    print(f"для сравнения ln L (L = среднее RV в уровнях, как P1 листа S2): corr {rl:.3f}; R² {rl * rl:.3f}; "
          f"corr(m, ln L) {np.corrcoef(tab['m'], tab['lnL'])[0, 1]:.3f}")
    print(f"разброс δ между бумагами (sd, ср. по годам) {tab.groupby('year')['delta_c'].std().mean():.3f}; "
          f"внутри бумаги-года (sd по строкам, медиана) {tab['sd_delta_in_year'].median():.3f}")
    for y, g in tab.groupby("year"):
        ry = np.corrcoef(g["m"], g["delta_c"])[0, 1]
        print(f"  {y}: corr {ry:.3f}; sd δ {g['delta_c'].std():.3f}; sd m {g['m'].std():.3f}")
    save(tab, "d2_harj_h5_delta_m.csv")
    # где теряет P1 (KL1, как в решении (42))
    q = c1[k + ["rv", "f"]].merge(p1[k + ["f"]], on=k, suffixes=("_c", "_p"), validate="one_to_one")
    q["dq"] = qlike(q["rv"], q["f_p"]) - qlike(q["rv"], q["f_c"])
    per = q.groupby("ticker")["dq"].mean().rename("dq_P1_minus_Cjfe").reset_index()
    per = per.merge(tab.groupby("ticker")["m"].mean().rename("m_mean").reset_index(), on="ticker")
    tot = per["dq_P1_minus_Cjfe"].sum()
    per["доля_потери"] = per["dq_P1_minus_Cjfe"] / tot
    per = per.sort_values("dq_P1_minus_Cjfe", ascending=False)
    print(per.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"corr(потеря P1 бумаги, |m|) = {np.corrcoef(per['dq_P1_minus_Cjfe'], per['m_mean'].abs())[0, 1]:.3f}")
    save(per, "d2_harj_h5_p1_loss_by_ticker.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
