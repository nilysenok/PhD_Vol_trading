"""Q1 шаг 4: вклад в разность М17 (X - st, h1) по причинам: что сделала граница прогноза в строке.
Категории: A — замена средним из-за z выше верхней границы; B — замена из-за непригодного регрессора/неконечного z; C — замена из-за z ниже нижней границы;
D — замены нет, но скачок строки (любой из шести) выше обучающего максимума (экстраполяция); E — прочие строки без замены. Плюс размеры: сколько строк и сколько 2022."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_ryad, st31_reg as G
from r02_lib import BEST, diff_rows, load
from r06_fit import run

pd.set_option("display.width", 220)
P = st25_ryad.load_panel()
PR = G.prep(P)
H = int(__import__("os").environ.get("H", "1"))
A = "st"
a = load(f"T27{A}_0", H, "T2v")
for name in ("lpeg", "lp62g", "l062k", "lpek"):
    dg = run(P, name, H, "base", PR)
    m = diff_rows(a, load(f"T27{name}_0", H, BEST[name])).merge(dg, on=["ticker", "date"])
    cat = np.select([m.why == 3, m.why == 1, m.why == 2, m.out_any], ["A z>hi→среднее", "B непригодна", "C z<lo→среднее", "D экстрапол., без замены"], "E прочие")
    m["cat"] = cat
    g = m.groupby("cat").agg(строк=("dc", "size"), вклад=("dc", "sum"), строк_2022=("year", lambda s: int((s == 2022).sum())), в_2022=("dc", lambda s: 0.0))
    g["в_2022"] = m[m.year == 2022].groupby("cat")["dc"].sum()
    print(f"\n== {name} h{H}: итого {m['dc'].sum():.4f}")
    print(g.round(4).to_string())
    # поведение в замене: ln f_X в строках A против ln f_st и ln rv
    x = m[m.why == 3]
    if len(x):
        print(f"   A: ln(rv) медиана {np.log(x.rv).median():.2f}, ln f_st {np.log(x.f_a).median():.2f}, ln f_X {np.log(x.f_b).median():.2f} (среднее ln цели обучения {x.mean_ln.median():.2f}); z {x.z.median():.2f} при hi {x.hi.median():.2f}")
    x = m[(m.cat.str.startswith("D"))]
    if len(x):
        top = x.sort_values("dc", ascending=False).head(50)
        print(f"   D: топ-50 строк: ln rv {np.log(top.rv).median():.2f}, ln f_st {np.log(top.f_a).median():.2f}, ln f_X {np.log(top.f_b).median():.2f}; z {top.z.median():.2f}; lo {top.lo.median():.2f}")
    m.to_parquet(__import__("pathlib").Path(__import__("os").environ["RAZBOR_OUT"]) / f"kat_h{H}_{name}.parquet")
