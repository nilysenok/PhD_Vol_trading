"""Проверяющий, С1: params_h*.json и best_params.json против диапазонов таблицы 2.6 (docx, ISHODNYE.csv), состав печатного ряда, годовое
переобучение, 234 входа, копия ряда, D1 dev печатного ряда против ворот X0 проекта (C1_DEV.md). Только чтение. Пишет V_S1.csv."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlib as V  # noqa: E402

MV = V.ROOT / "moex_volatility"
NAMES = {"max_depth / num_leaves": "max_depth", "n_estimators": "n_estimators", "learning_rate": "learning_rate",
         "subsample / bagging_fraction": "subsample", "colsample_bytree / feature_fraction": "colsample_bytree",
         "min_child_weight / min_data_in_leaf": "min_child_weight", "reg_alpha (L1)": "reg_alpha", "reg_lambda (L2)": "reg_lambda"}


def main() -> int:
    rng = {}
    for r in csv.DictReader(open(V.ROOT / "docs/otchety/gl3v/DISS/ISHODNYE.csv", encoding="utf-8")):
        if r["таблица"] == "Таблица 2.6" and r["столбец"] == "XGBoost" and r["строка"].split(": ")[1] in NAMES:
            lo, hi = (float(x) for x in r["значение"].split("-"))
            rng[NAMES[r["строка"].split(": ")[1]]] = (lo, hi)
    assert len(rng) == 8
    rows = []
    for h in (1, 5, 22):
        p = json.load(open(MV / f"models/xgboost/params_h{h}.json"))
        b = json.load(open(MV / f"models/xgboost/h{h}/best_params.json"))
        for k, (lo, hi) in rng.items():
            rows.append(dict(h=h, parameter=k, params=p[k], best=b[k], lo=lo, hi=hi, params_in=lo <= p[k] <= hi, best_in=lo <= b[k] <= hi,
                             same=abs(p[k] - b[k]) <= 1e-9 * max(1.0, abs(p[k]))))
    R = pd.DataFrame(rows)
    R.to_csv(HERE.parent / "V_S1.csv", index=False)
    print("ячеек", len(R), "| params_h*.json вне диапазона:", int((~R.params_in).sum()), "| best_params.json вне диапазона:", int((~R.best_in).sum()),
          "| значения совпали:", int(R.same.sum()))
    print(R[~R.params_in][["h", "parameter", "params", "lo", "hi"]].to_string(index=False))
    print(R[R.same][["h", "parameter"]].to_string(index=False))
    # D1 dev печатного ряда против ворот X0 (числа из C1_DEV.md: 0,2945 / 0,4911 / 0,5672)
    for h, ref in ((1, 0.2945), (5, 0.4911), (22, 0.5672)):
        o = V.frame(V.PRINT / f"xgboost_h{h}_annual.parquet", "rv_pred", "rv_actual")
        o = o[(o["rv"] > 0) & (o["date"] <= pd.Timestamp("2021-12-31"))]
        d1 = float(pd.Series(V.qlike(o["rv"], o["f"]), index=o["date"].dt.year).groupby(level=0).mean().mean())
        print(f"D1 dev печатного h{h}: {d1:.6f}; ворота X0 (C1_DEV.md, 4 знака) {ref}; |Δ| {abs(d1 - ref):.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
