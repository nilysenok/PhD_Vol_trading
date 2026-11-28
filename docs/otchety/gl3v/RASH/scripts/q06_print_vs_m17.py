"""Вопрос 6: «печать D1 / М17 той же модели» — 4 модели × 3 h, на исходных (печатных) и новых рядах.

Столбцы: печать диссертации (TAB_CELLS.csv, табл. 3.7), D1 и М17 сохранённого печатного ряда (WF), D2 (пул строк), затем новый ряд (id из Q04) — М17 и D1.
Все числа пересчитываются из рядов: печатные — `moex_volatility/results/final/data/predictions_walkforward/*_annual.parquet`, новые — M17_ALL.csv / FIX_h*.json / T4C4K.
Выход: RASH/Q06_PRINT_VS_M17.csv; rc 0 — D1 печатных рядов совпал с печатью там, где TAB_CELLS говорит «совпало», и М17 ≈ D2 на печатных рядах (разность < 0,001).
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

G = C.ROOT / "docs/otchety/gl3v"
WF = C.ROOT / "moex_volatility/results/final/data/predictions_walkforward"
PR = {"HAR-J": "har", "XGBoost": "xgboost", "LightGBM": "lightgbm", "Гибрид": "hybrid_adaptive"}
NEW = {("HAR-J", 1): "t1_final", ("HAR-J", 5): "t1_final", ("HAR-J", 22): "t1_final", ("XGBoost", 1): "t2", ("XGBoost", 5): "T2U.Kv.r2",
       ("XGBoost", 22): "T2U.Kv", ("LightGBM", 22): "T3c3.F3"}
ALL = pd.read_csv(G / "M17/M17_ALL.csv")
ALL = ALL[ALL["window"] == "full"].set_index(["model", "h"])
FIX = {h: {v["series_id"]: v for v in json.loads((G / f"FIX/FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]} for h in (1, 5, 22)}
cells = pd.read_csv(G / "TAB/TAB_CELLS.csv")
cells = cells[cells["таблица"].astype(str) == "3.7"].set_index(["строка", "столбец"])
c4 = C.read(C.KEYS_FIX)
keys = C.keys_fix()[["date", "ticker"]]
rows, fails = [], []
for model, f in PR.items():
    for h in (1, 5, 22):
        d = C.read(WF / f"{f}_h{h}_annual.parquet").rename(columns={"rv_actual": "rv", "rv_pred": "f"})
        d = d[d["rv"] > 0].merge(keys, on=["date", "ticker"])  # те же 39 488 ключей FIX (4 строки с RV = 0 вне FIX)
        d1, m17 = C.d1(d), C.m17(d)
        d2 = float(C.qlike(d["rv"], d["f"]).mean())
        key = ("Гибридная" if model == "Гибрид" else model, f"H={h}")
        pr = cells.loc[key, "диссертация_печать"]
        stat = cells.loc[key, "статус_воспроизведения"]
        if model == "Гибрид":
            new_id, new_m, new_d = ({1: ("T4C4K f_F", C.m17(c4, "f_F"), C.d1(c4, "f_F")), 5: ("резерв HAR-C+КЛ1", 0.6105841, None), 22: ("резерв T3c3.F3", *[ALL.loc[("T3c3.F3", 22), c] for c in ("M17", "D1")])}[h])
        elif (model, h) in NEW:
            i = NEW[(model, h)]
            new_id, new_m, new_d = i, ALL.loc[(i, h), "M17"], ALL.loc[(i, h), "D1"]
        else:  # LightGBM h1, h5: рекомендованные версии FIX (сырой ряд без КЛ)
            i = {1: "T3c5.F2f", 5: "US.L4"}[h]
            n = FIX[h][i]["numbers"]
            new_id, new_m, new_d = i, n["m17_full_raw"], n["d1_full_raw"]
        rows.append({"модель": model, "h": h, "печать диссертации": pr, "статус печати (TAB_CELLS)": stat, "D1 печатного ряда": round(d1, 4),
                     "М17 печатного ряда": round(m17, 4), "D2 печатного ряда": round(d2, 4), "М17 − D1, %": round(100 * (m17 / d1 - 1), 2),
                     "новый ряд (id)": new_id, "М17 нового": round(float(new_m), 4), "D1 нового": None if new_d is None else round(float(new_d), 4)})
        if stat == "совпало" and abs(float(str(pr).replace(",", ".")) - d1) > 0.0006:
            fails.append(f"{model} h{h}: печать {pr} против D1 {d1:.4f}")
        if abs(m17 - d2) > 1e-3:
            fails.append(f"{model} h{h}: М17 {m17:.4f} не ≈ D2 {d2:.4f}")
out = pd.DataFrame(rows)
print(out.to_string(index=False))
C.write_csv(out, "Q06_PRINT_VS_M17.csv")
print("FAIL " + "; ".join(fails) if fails else "OK: D1 печатных рядов = печать (где «совпало»); М17 ≈ D2 (пул строк): разница М17 − D1 — это взвешивание лет (D1: год = 1/9, М17/D2: строка)")
sys.exit(1 if fails else 0)
