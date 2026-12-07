"""Q2: h5 и h22 — st против lp62g (и lpeg для справки): разность М17 по годам, категориям причин и 10 крупнейшим строкам."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_ryad, st31_reg as G
from r02_lib import diff_rows, load, m17
from r06_fit import run

pd.set_option("display.width", 220)
P = st25_ryad.load_panel()
PR = G.prep(P)
yrs = {}
for H in (5, 22):
    a = load("T27st_0", H, "T2v")
    print(f"\n######## h{H}: st T2v full {m17(a):.4f} 2019 {m17(a, [2019]):.4f}")
    for name in ("lp62g", "lpeg"):
        b = load(f"T27{name}_0", H, "T2v")
        dg = run(P, name, H, "base", PR)
        m = diff_rows(a, b).merge(dg, on=["ticker", "date"])
        tot = m["dc"].sum()
        print(f"\n== {name} h{H}: full {m17(b):.4f}, разность {tot:.4f}")
        by = m.groupby("year")["dc"].sum()
        # доля лет: при равных строках по годам вклад года = сумма вкладов
        print("   по годам:", "  ".join(f"{y}:{v:+.4f}" for y, v in by.items()))
        s = m.sort_values("dc", ascending=False)["dc"].cumsum()
        print("   концентрация: топ-10 %.4f (%.0f%%), топ-50 %.4f, топ-200 %.4f, топ-1000 %.4f; строк dc>0: %d из %d" % (s.iloc[9], 100 * s.iloc[9] / tot, s.iloc[49], s.iloc[199], s.iloc[999], (m.dc > 0).sum(), len(m)))
        m["ln_ratio"] = np.log(m["f_b"] / m["f_a"])
        for y in (2017, 2019, 2021, 2022, 2023, 2025):
            x = m[m.year == y]
            print(f"   год {y}: средний ln(f_X/f_st) {x.ln_ratio.mean():+.4f}; медиана {x.ln_ratio.median():+.4f}; доля замен {x.repl.mean():.4f}; строк out_any {x.out_any.mean():.4f}")
        cat = np.select([m.why == 3, m.why == 1, m.why == 2, m.out_any], ["A z>hi", "B непригодна", "C z<lo", "D экстрапол."], "E прочие")
        m["cat"] = cat
        g = m.groupby("cat").agg(строк=("dc", "size"), вклад=("dc", "sum"))
        print(g.round(4).to_string())
        top = m.sort_values("dc", ascending=False).head(8)
        print(top[["ticker", "date", "rv", "f_a", "f_b", "repl", "why", "cat", "dc"]].round(4).to_string(index=False))
        # окно 62: вклад по годам и бумагам без топ-50
        rest = m.sort_values("dc", ascending=False).iloc[50:]
        print("   без топ-50 строк: по годам", "  ".join(f"{y}:{v:+.4f}" for y, v in rest.groupby("year")["dc"].sum().items()), f"; сумма {rest.dc.sum():+.4f}")
        yrs[(H, name)] = by
pd.DataFrame({f"h{k[0]}_{k[1]}": v for k, v in yrs.items()}).to_csv(__import__("os").environ["RAZBOR_OUT"] + "/q2_po_godam.csv")
