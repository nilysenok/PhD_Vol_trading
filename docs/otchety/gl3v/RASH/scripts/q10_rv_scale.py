"""Вопрос 10: какие результаты зависят от определения RV.

Часть А — шкала О (RV панели, как у печатной программы и всех моделей) против шкалы С (RV основной сессии по барам M10): одни и те же прогнозы гибрида h1
(`T4C2H1.full_h1_C.parquet` против `T4C3H1.full_h1_O.parquet`), М17 на общих строках; цель 0,300.
Часть Б — RMSE и MAE на уровнях RV (как в таблице 3.8/3.9 диссертации) против RMSE/MAE по ln RV: порядок моделей и знак «HAR-J против гибрида».
Часть В — чувствительность М17 к строкам выходного дня (M17_ALL.csv: M17 и M17_no_weekend) у рядов с целью.
Выход: RASH/Q10_RV_SCALE_CO.csv, Q10_RMSE_MAE_LEVEL_LOG.csv, Q10_WEEKEND.csv; rc 0 — известные ответы совпали (RMSE/MAE HAR-J h1 57,02/3,99; М17 шкалы С 0,2998).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

G = C.ROOT / "docs/otchety/gl3v"
T4 = C.R / "T4"
fails = []
# ---- А. шкала С против шкалы О
c = C.read(T4 / "T4C2H1.full_h1_C.parquet")
o = C.read(T4 / "T4C3H1.full_h1_O.parquet")
m = c.merge(o, on=["date", "ticker"], suffixes=("_C", "_O"))
rows = []
for lab, d, rv in (("шкала С, свои строки (38 116)", c, "rv"), ("шкала О, свои строки (39 471)", o, "rv"), ("шкала С, общие строки", m, "rv_C"), ("шкала О, общие строки", m, "rv_O")):
    for col in ("f_F", "f_L", "f_H"):
        cc = col if col in d.columns else col + "_C"
        x = d.assign(rv=d[rv], f=d[cc])
        rows.append({"выборка": lab, "ряд": col, "строк": len(x), "М17": round(C.m17(x), 4), "D1": round(C.d1(x), 4)})
A = pd.DataFrame(rows)
print(A.to_string(index=False))
ratio = (m["rv_C"] / m["rv_O"])
print(f"RV_C / RV_O на общих строках: медиана {ratio.median():.3f}, средняя {ratio.mean():.3f}, 5% {ratio.quantile(.05):.3f}, 95% {ratio.quantile(.95):.3f}; строк без шкалы С: {len(o) - len(m)}")
fc = A[(A["выборка"] == "шкала С, свои строки (38 116)") & (A["ряд"] == "f_F")]["М17"].iloc[0]
fo = A[(A["выборка"] == "шкала О, свои строки (39 471)") & (A["ряд"] == "f_F")]["М17"].iloc[0]
if abs(fc - 0.2998) > 6e-4:
    fails.append(f"М17 шкалы С {fc} ≠ 0,2998")
A.to_csv(C.OUT / "Q10_RV_SCALE_CO.csv", index=False)
# ---- Б. RMSE/MAE: уровни против ln
WF = C.ROOT / "moex_volatility/results/final/data/predictions_walkforward"
keys = C.keys_fix()[["date", "ticker"]]
PR = {"HAR-J": "har", "XGBoost": "xgboost", "LightGBM": "lightgbm", "Гибрид V1": "hybrid_adaptive"}
rows = []
for h in (1, 5, 22):
    for nm, f in PR.items():
        d = C.read(WF / f"{f}_h{h}_annual.parquet").rename(columns={"rv_actual": "rv", "rv_pred": "f"})
        d = d[d["rv"] > 0].merge(keys, on=["date", "ticker"])
        e = d["rv"] - d["f"]
        el = np.log(d["rv"]) - np.log(d["f"])
        rows.append({"h": h, "модель": nm, "строк": len(d), "RMSE×1e4 уровни": round(1e4 * np.sqrt((e ** 2).mean()), 2), "MAE×1e4 уровни": round(1e4 * e.abs().mean(), 3),
                     "RMSE ln": round(float(np.sqrt((el ** 2).mean())), 4), "MAE ln": round(float(el.abs().mean()), 4), "QLIKE М17": round(C.m17(d), 4)})
B = pd.DataFrame(rows)
for col in ("RMSE×1e4 уровни", "MAE×1e4 уровни", "RMSE ln", "MAE ln", "QLIKE М17"):
    B["ранг " + col] = B.groupby("h")[col].rank(method="min").astype(int)
print(B.to_string(index=False))
h1 = B[(B["h"] == 1) & (B["модель"] == "HAR-J")].iloc[0]
if abs(h1["RMSE×1e4 уровни"] - 57.02) > 0.01 or abs(h1["MAE×1e4 уровни"] - 3.991) > 0.005:
    fails.append(f"RMSE/MAE HAR-J h1 {h1['RMSE×1e4 уровни']}/{h1['MAE×1e4 уровни']} ≠ 57,02/3,99")
B.to_csv(C.OUT / "Q10_RMSE_MAE_LEVEL_LOG.csv", index=False)
flips = []
for h in (1, 5, 22):
    s = B[B["h"] == h].set_index("модель")
    for col in ("RMSE×1e4 уровни", "MAE×1e4 уровни", "RMSE ln", "MAE ln"):
        better = "гибрид лучше HAR-J" if s.loc["Гибрид V1", col] < s.loc["HAR-J", col] else "HAR-J лучше гибрида"
        flips.append({"h": h, "метрика": col, "вывод": better, "QLIKE М17": "гибрид лучше HAR-J" if s.loc["Гибрид V1", "QLIKE М17"] < s.loc["HAR-J", "QLIKE М17"] else "HAR-J лучше гибрида"})
F = pd.DataFrame(flips)
F["совпадает с QLIKE"] = F["вывод"] == F["QLIKE М17"]
print(F.to_string(index=False))
F.to_csv(C.OUT / "Q10_VERDICT_FLIPS.csv", index=False)
# ---- В. выходные дни
M = pd.read_csv(G / "M17/M17_ALL.csv")
M = M[(M["window"] == "full") & M["n_weekend"].notna()]
W = M[["model", "h", "n_rows", "M17", "M17_no_weekend", "n_weekend"]].copy()
W["разница, %"] = (100 * (W["M17_no_weekend"] / W["M17"] - 1)).round(2)
goals = {("t1_final", 1): 0.480, ("t1_final", 5): 0.740, ("t1_final", 22): 0.900, ("t2", 1): 0.390, ("T2U.Kv.r2", 5): 0.930, ("T2U.Kv", 22): 1.100, ("T3c3.F3", 22): 0.850}
W["цель"] = [goals.get((a, int(b))) for a, b in zip(W["model"], W["h"])]
W["цель достигнута с выходными"] = [None if g is None else bool(x <= g) for g, x in zip(W["цель"], W["M17"])]
W["цель достигнута без выходных"] = [None if g is None else bool(x <= g) for g, x in zip(W["цель"], W["M17_no_weekend"])]
print(W[W["цель"].notna()].to_string(index=False))
W.to_csv(C.OUT / "Q10_WEEKEND.csv", index=False)
print("FAIL " + "; ".join(fails) if fails else "OK: известные ответы совпали")
sys.exit(1 if fails else 0)
