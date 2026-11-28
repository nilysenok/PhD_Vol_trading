"""Вопрос 8: почему не воспроизводится LightGBM h5 = 0,821 (табл. 3.7) и гибрид h5 = 0,762.

Проверяет: (1) печатное число = среднее столбца `qlike_corrected` из `walkforward_qlike_summary_corrected.csv`, а столбец = исходный QLIKE × константа
(LightGBM 0,504; гибрид 0,955; HAR-J, XGBoost 1,000); (2) сохранённые прогнозы дают D1 1,629 (dart, `results/final/.../lightgbm_h5_annual.parquet`)
и 0,898 (gbdt, `data/predictions/walk_forward/lightgbm_h5_annual.parquet`); (3) вклад лет 2017–2018 в сумму потерь.
Выход: RASH/Q08_LGB_H5.csv; rc 0 — все утверждения подтверждены.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

WFR = C.ROOT / "moex_volatility/results/final/data/predictions_walkforward"
WFD = C.ROOT / "moex_volatility/data/predictions/walk_forward"
fails = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


s = pd.read_csv(WFR / "walkforward_qlike_summary_corrected.csv")
s5 = s[s["horizon"] == 5]
rows = []
for m in ("HAR-J", "XGBoost", "LightGBM", "Hybrid"):
    d = s5[s5["model"] == m]
    ratio = d["qlike_corrected"] / d["qlike_original"]
    rows.append({"модель": m, "среднее qlike_original (9 лет)": round(d["qlike_original"].mean(), 4), "среднее qlike_corrected": round(d["qlike_corrected"].mean(), 4),
                 "отношение min": round(ratio.min(), 4), "отношение max": round(ratio.max(), 4)})
t = pd.DataFrame(rows).set_index("модель")
print(t.to_string())
check(abs(t.loc["LightGBM", "среднее qlike_corrected"] - 0.821) < 5e-4, f"среднее qlike_corrected LightGBM h5 = {t.loc['LightGBM', 'среднее qlike_corrected']} (печать 0,821)")
check(abs(t.loc["Hybrid", "среднее qlike_corrected"] - 0.762) < 5e-4, f"среднее qlike_corrected гибрид h5 = {t.loc['Hybrid', 'среднее qlike_corrected']} (печать 0,762)")
check(t.loc["LightGBM", "отношение min"] > 0.5038 and t.loc["LightGBM", "отношение max"] < 0.5042,
      f"qlike_corrected / qlike_original у LightGBM во всех 9 годах {t.loc['LightGBM', 'отношение min']}…{t.loc['LightGBM', 'отношение max']} (константа 0,504)")
check(t.loc["Hybrid", "отношение min"] > 0.9545 and t.loc["Hybrid", "отношение max"] < 0.9556,
      f"у гибрида {t.loc['Hybrid', 'отношение min']}…{t.loc['Hybrid', 'отношение max']} (константа 0,955)")
check((t.loc[["HAR-J", "XGBoost"], "отношение min"] == 1).all() and (t.loc[["HAR-J", "XGBoost"], "отношение max"] == 1).all(), "у HAR-J и XGBoost множитель 1,000")
# D1 сохранённых прогнозов
res = {}
for lab, p in (("results/final (dart)", WFR / "lightgbm_h5_annual.parquet"), ("data/predictions/walk_forward (gbdt)", WFD / "lightgbm_h5_annual.parquet"),
               ("lightgbm_dart_h5", WFD / "lightgbm_dart_h5_annual.parquet"), ("lightgbm_gbdt_h5", WFD / "lightgbm_gbdt_h5_annual.parquet")):
    if not p.exists():
        res[lab] = None
        continue
    d = C.read(p).rename(columns={"rv_actual": "rv", "rv_pred": "f"})
    d = d[d["rv"] > 0]
    q = pd.Series(C.qlike(d["rv"], d["f"]), index=d.index).groupby(d["date"].dt.year).mean()
    res[lab] = (float(q.mean()), float(q.loc[[2017, 2018]].sum() / q.sum()), len(d))
    print(f"{lab}: D1 {q.mean():.4f}, доля 2017+2018 в сумме годовых потерь {q.loc[[2017, 2018]].sum() / q.sum():.1%}, строк {len(d)}")
check(res["results/final (dart)"] is not None and abs(res["results/final (dart)"][0] - 1.6290) < 5e-4, "сохранённые прогнозы печатной программы (dart) дают D1 1,629")
check(res["data/predictions/walk_forward (gbdt)"] is not None and abs(res["data/predictions/walk_forward (gbdt)"][0] - 0.898) < 1e-3, "файл data/predictions/walk_forward (gbdt) даёт D1 0,898")
check(abs(t.loc["LightGBM", "среднее qlike_original (9 лет)"] - 1.6290) < 5e-4, "qlike_original из csv (среднее 9 лет) = 1,629: то же, что прогнозы dart")
C.write_csv(t.reset_index(), "Q08_LGB_H5.csv")
print("FAIL " + "; ".join(fails) if fails else "OK: 0,821 = 0,504 × 1,629, прогнозов под этим числом нет")
sys.exit(1 if fails else 0)
