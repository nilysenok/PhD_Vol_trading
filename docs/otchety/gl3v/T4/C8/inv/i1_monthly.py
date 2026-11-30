"""INV_P22, шаг 1 (только чтение): сохранённые P22, M22, B0 = L по месяцам и бумагам; снимки RFit P22 (w, θ = 0); уровень A = F_P22 / L.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/inv/i1_monthly.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import i0_load as L0  # noqa: E402
from models_v2.gl3v.t4c2 import final as FN  # noqa: E402

u = L0.unit(22)
c = L0.ctx(u)
s, col, key = u["series"], u["col"], u["key"]
print("series:", list(s.keys()), "col:", list(col.keys()), "rfit:", list(u["rfit"].keys()))
for n in ("B0", "P22", "M22", "P22p", "M22p"):
    print(f"  {n}: FN.scores m17 {FN.scores(key, np.asarray(s[n], float))['m17']:.6f}; простое М17 {L0.m17(c, np.asarray(s[n], float)):.6f}")
ll, lx = col["ll"], col["lx"]
print("  B0 ≡ ll:", np.array_equal(np.asarray(s["B0"], float), ll), "; M22 ≡ ½(lx+ll):", np.allclose(s["M22"], 0.5 * (lx + ll), 0, 1e-14))
ell = 0.5 * (lx - ll)
lnA = np.asarray(s["P22"], float) - ll
print(f"  ℓ = ln(M/L): среднее {ell.mean():+.4f}, sd {ell.std():.4f}; доля ℓ<0: {(ell < 0).mean():.3f}")

y = c["y"]
q = lambda lf: L0.QLIKE(y, lf)  # noqa: E731
qb, qp, qm = q(ll), q(np.asarray(s["P22"], float)), q(np.asarray(s["M22"], float))
d = pd.to_datetime(key["date"])
df = pd.DataFrame(dict(ym=d.dt.to_period("M").astype(str), tk=key["ticker"], qb=qb, qp=qp, qm=qm, lnA=lnA, ell=ell,
                       lyL=np.log(y) - ll, lyM=np.log(y) - 0.5 * (lx + ll)))

rf = u["rfit"]["P22"].copy()
rf["ym"] = pd.to_datetime(rf["D"]).dt.to_period("M").astype(str)
rf["w"] = [json.loads(p).get("w") if isinstance(p, str) else None for p in rf["params"]]
rf["theta0"] = [json.loads(p) is None for p in rf["point"]]
g = df.groupby("ym").agg(qb=("qb", "mean"), qp=("qp", "mean"), qm=("qm", "mean"), lnA=("lnA", "mean"), ell=("ell", "mean"), lyL=("lyL", "mean"))
g = g.join(rf.set_index("ym")[["active", "theta0", "w", "won"]])
g["P_vs_B_pct"] = 100 * (g.qp / g.qb - 1)
g["M_vs_B_pct"] = 100 * (g.qm / g.qb - 1)
pd.set_option("display.width", 250)
print("\nпо месяцам (QLIKE среднее по строкам; lnA = ln F_P22 − ln L; lyL = ln y − ln L):")
print(g.round(4).to_string())

# месяцы активные с w > 0: общий вклад в разность М17
dm = (df.qp - df.qb)
print("\nвклад в Σ(QLIKE_P22 − QLIKE_B0) по годам:", dm.groupby(d.dt.year).sum().round(2).to_dict())
top = g.assign(ex=(g.qp - g.qb) * df.groupby("ym").size()).sort_values("ex", ascending=False).head(8)
print("худшие месяцы P22 против B0 (сумма разностей):\n", top[["ex", "w", "theta0", "lnA", "ell", "lyL", "P_vs_B_pct", "M_vs_B_pct"]].round(4).to_string())

print("\nпо бумагам (QLIKE dev):")
t = df.groupby("tk").agg(qb=("qb", "mean"), qp=("qp", "mean"), qm=("qm", "mean"), lnA=("lnA", "mean"), ell=("ell", "mean"), lyL=("lyL", "mean"), lyM=("lyM", "mean"))
t["P_vs_B_pct"] = 100 * (t.qp / t.qb - 1)
t["M_vs_B_pct"] = 100 * (t.qm / t.qb - 1)
print(t.round(4).to_string())
