"""G6 (продолжение): весь ли выигрыш над HS22 на dev — уровень? Калибровки уровня HS22, годовой PIT (пул t⁺ < 1.1.Y).

c_Y: (а) ln mean(y/F) — QLIKE-оптимальная константа пула; (б) то же с обрезкой Q₀,₉₉; (в) Йенсен ū + ½s² (как КЛ1);
(г) только ū (сдвиг медианы); (д) пул только 252 последних закрытых дат. 2017 — без поправки (пула нет).
"""
import sys

import numpy as np
import v0_common as V

f = V.frame()
y = f["y"].to_numpy()
HS = f["HS22"].to_numpy()
dt, tp = f["date"].to_numpy(), f["tp"].to_numpy()


def cal(kind, last=None):
    out = HS.copy()
    for Y in (2018, 2019, 2020, 2021):
        jan = np.datetime64(f"{Y}-01-01")
        pool = tp < jan
        if last:
            ud = np.unique(tp[pool])
            pool &= tp >= ud[-min(last, len(ud))]
        rows = (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        r = y[pool] / np.exp(HS[pool])
        u = np.log(r)
        c = {"arith": np.log(r.mean()), "clip": np.log(np.minimum(r, np.quantile(r, 0.99)).mean()),
             "jensen": u.mean() + 0.5 * u.var(ddof=1), "median": u.mean()}[kind]
        out[rows] = HS[rows] + c
        print(f"   {kind}{'/' + str(last) if last else ''} {Y}: c = {c:+.4f}")
    return out


print(V.HEAD)
for k in ("arith", "clip", "jensen", "median"):
    print(V.fmt(V.row(f, y, HS, cal(k), 22, f"HS22·c[{k}]", "HS22")))
print(V.fmt(V.row(f, y, HS, cal("arith", 252), 22, "HS22·c[arith, 252 дат]", "HS22")))
print("средний ln(HAR-J КЛ1 / HS22) на dev:", round(float(np.mean(f["lk1"].to_numpy() - HS)), 4))
for s in (0.02, 0.04, 0.06, 0.1, 0.185):
    print(V.fmt(V.row(f, y, HS, HS + s, 22, f"HS22 + {s} (постоянный сдвиг, оракул)", "HS22")))
print("OK v3d")
sys.exit(0)
