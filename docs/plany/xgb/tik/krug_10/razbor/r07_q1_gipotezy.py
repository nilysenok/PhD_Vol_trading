"""Q1 шаг 3: проверка гипотез механизма (h1, lpeg / lp62g / l062k / lpek против st).
Г1 выбросы vs систематический сдвиг; Г2 экстраполяция J_t за обучающий максимум; Г3 нижняя граница не сработала из-за нулевой цели обучения; Г4 короткое окно; Г5 коэффициент при скачке."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_ryad, st31_reg as G
from r02_lib import BEST, R, diff_rows, load
from r06_fit import run

pd.set_option("display.width", 220)
P = st25_ryad.load_panel()
PR = G.prep(P)
H = 1
a = load("T27st_0", H, "T2v")
for name in ("lpeg", "lp62g", "l062k", "lpek"):
    print(f"\n===== {name} (h1) =====")
    dg = run(P, name, H, "base", PR)
    ry = pd.read_parquet(f"data/regen/gl3v/XGBTIK/opora_k14/opora_{name}_h{H}.parquet")
    chk = dg.merge(ry[["ticker", "date", "opora"]], on=["ticker", "date"], suffixes=("", "_r"))
    assert np.array_equal(chk["opora"].to_numpy(), chk["opora_r"].to_numpy(), equal_nan=True)
    m = diff_rows(a, load(f"T27{name}_0", H, BEST[name]))
    m = m.merge(dg, on=["ticker", "date"])
    m["ln_ratio"] = np.log(m["f_b"] / m["f_a"])
    tot = m["dc"].sum()
    print(f"итого разность М17 {tot:.4f}; строк {len(m)}")
    # Г1: выбросы — сортировка вкладов
    s = m.sort_values("dc", ascending=False)["dc"].cumsum()
    print("Г1 доля разности в k строках: топ-10 %.0f%%, топ-20 %.0f%%, топ-100 %.0f%%; остальные строки в сумме %.4f" % (100 * s.iloc[9] / tot, 100 * s.iloc[19] / tot, 100 * s.iloc[99] / tot, tot - s.iloc[99]))
    print("   систематический сдвиг: средний ln(f_X/f_st) по строкам вне топ-100: %.4f; медиана %.4f; по строкам 2017-2021: %.4f" % (
        m.sort_values("dc", ascending=False).iloc[100:]["ln_ratio"].mean(), m["ln_ratio"].median(), m[m.year <= 2021]["ln_ratio"].mean()))
    print("   вклад по строкам 2022 без топ-100: %.4f ; 2022 в целом %.4f" % (
        m[m.year == 2022].sort_values("dc", ascending=False).iloc[100:]["dc"].sum() if True else 0, m[m.year == 2022]["dc"].sum()))
    # Г2: экстраполяция
    top = m.sort_values("dc", ascending=False).head(20)
    print(f"Г2 экстраполяция: у топ-20 J_t^λ выше обучающего максимума: {int(top['out_j0'].sum())} из 20; любой скачок выше: {int(top['out_any'].sum())} из 20")
    print("   по всем строкам 2022: доля строк с J_t^λ > обуч.макс. %.4f; их вклад в разность %.4f из %.4f" % (
        m[m.year == 2022]["out_j0"].mean(), m[(m.year == 2022) & m.out_j0]["dc"].sum(), m[m.year == 2022]["dc"].sum()))
    print("   вне 2022: строк с out_j0 %d, вклад %.4f" % ((m[m.year != 2022]["out_j0"]).sum(), m[(m.year != 2022) & m.out_j0]["dc"].sum()))
    print("   вклад строк out_any по всем годам %.4f ; строки без out_any: %.4f" % (m[m.out_any]["dc"].sum(), m[~m.out_any]["dc"].sum()))
    # Г3: нулевая цель
    z = m.groupby(["ticker", m["year"]])["min_rv"].first()
    print(f"Г3 нижняя граница: якорей (бумага×год) {len(z)}, из них min RV цели обучения = 0: {(z == 0).sum()}; у топ-20 min_rv: {top['min_rv'].min():.2e}…{top['min_rv'].max():.2e}; "
          f"z выше ln(min): да у всех замен нет (repl топ-20 = {int(top['repl'].sum())})")
    print("   медианный прогноз ln f_st в топ-20 vs ln f_X:", float(np.log(top["f_a"]).median()), float(np.log(top["f_b"]).median()))
    # Г5: коэффициент при скачке по годам якорей
    bb = m.groupby("year")["b_J0"].agg(["median", "min", "max"])
    print("Г5 коэффициент при J_t^λ (по бумагам, по якорям):\n", bb.round(1).T.to_string())
    print("   J_t^λ строки (2022, топ-20): медиана %.3f; обуч. макс медиана %.3f" % (top["j0p"].median(), top["jmax_tr"].median()))
    m[["ticker", "date", "year", "rv", "f_a", "f_b", "dc", "repl", "out_j0", "out_any", "j0p", "jmax_tr", "zJ", "b_J0", "min_rv", "p1_rv", "mean_ln"]].to_parquet(R / f"q1_{name}.parquet")
