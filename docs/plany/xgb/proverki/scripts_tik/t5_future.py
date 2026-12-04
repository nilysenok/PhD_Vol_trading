"""Пункт 5б: «будущее не влияет» на реальных данных. В копии данных в памяти все признаки и rv (цели) с датой >= 2-го торгового дня
прогнозного года заменены шумом; настройка (40 точек), выбор, итоговая модель, s² и прогноз первого дня года обязаны совпасть побитно.
Контроль (положительный): шум в обучающей области (с 1 ноября года Y-1) обязан менять модель; прогноз поздних дней года при шуме в признаках — менять.
Запуск: OMP_NUM_THREADS=1 python3 t5_future.py T3a SBER 5 2019   |   T1 NVTK 5 2021"""
import sys, json
import numpy as np, pandas as pd
from vt_lib import *

stage, tk, h, Y = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cols = OWN23 if stage == "T3a" else cols234()
grid = setka(R / "docs/plany/xgb/tik/SETKA.csv")


def poison(since_rule):
    def tr(a):
        rng = np.random.default_rng(123)
        dates = np.sort(a["date"].unique())
        thr = since_rule(dates)
        m = (a["date"] >= thr).to_numpy()
        a = a.copy()
        for c in set(cols + ["rv"]):
            if c == "rv":
                a.loc[m, c] = np.exp(rng.normal(-5, 2, m.sum()))
            else:
                v = a[c].to_numpy(float)
                s = np.nanstd(v) or 1.0
                a.loc[m, c] = rng.normal(0, 50 * s, m.sum())
        return a
    return tr


def second_day(dates):
    ds = dates[dates >= np.datetime64(j1(Y))]
    return ds[1]


clean = refit(panel(cols), cols, h, Y, grid, tk)
pois = refit(panel(cols, poison(second_day)), cols, h, Y, grid, tk)
early = refit(panel(cols, poison(lambda ds: np.datetime64(j1(Y - 1) + pd.Timedelta(days=304)))), cols, h, Y, grid, tk)  # с ~1 ноября Y-1
js = json.loads((CELLS / stage / f"{tk}_h{h}_{Y}.json").read_text())
same = lambda a, b: a == b
print("ячейка", stage, tk, h, Y, "признаков", len(cols))
print("запись автора: point", js["point"], "n", js["n_estimators"], " мой clean:", clean["point"], clean["n"])
pq = pd.read_parquet(CELLS / stage / f"{tk}_h{h}_{Y}.parquet")
print("clean против записи ŷ: max|Δ| =", float(np.max(np.abs(pq["yhat"].to_numpy(float) - clean["yhat"]))), " s2_tr/s2_val Δ:",
      abs(clean["s2_tr"] - js["s2_tr"]), abs(clean["s2_val"] - js["s2_val"]))
print("clean vs будущее заменено шумом: point", clean["point"], pois["point"], " n", clean["n"], pois["n"],
      " кривая 40 точек идентична:", clean["curve"] == pois["curve"], " s2_tr идентична:", clean["s2_tr"] == pois["s2_tr"],
      " s2_val идентична:", clean["s2_val"] == pois["s2_val"], " n_tr/va/fin:", pois["n_tr"], pois["n_va"], pois["n_fin"])
print("ŷ первого торгового дня года Y: clean", float(clean["yhat"][0]), "шум", float(pois["yhat"][0]), "идентичны:", clean["yhat"][0] == pois["yhat"][0],
      "дата", str(clean["dates"][0])[:10], "=", str(pois["dates"][0])[:10])
print("контроль: ŷ дней со 2-го: доля отличающихся", float((clean["yhat"][1:] != pois["yhat"][1:]).mean()))
print("контроль: шум в обучающей области (с ~1.11.Y-1): n_fin", early["n_fin"], " изменилась модель/кривая:", early["curve"] != clean["curve"] or early["s2_tr"] != clean["s2_tr"],
      " ŷ[0] отличается:", early["yhat"][0] != clean["yhat"][0])
