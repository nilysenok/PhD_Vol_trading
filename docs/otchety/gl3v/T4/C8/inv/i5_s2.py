"""INV_P22, шаг 5 (только чтение): тот же механизм у ступеней S2 с оператором S — HK22 (h22, ядро M22) и HHi (h1, ref = half, w = ½ + δ_i над ядром B0).
Пересборка формулой из RFit (w, δ_i), уровень S −ln mean_T e^h и М17 «без уровня» (только обрезка) при тех же записанных точках.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/inv/i5_s2.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import i0_load as L0  # noqa: E402
from models_v2.gl3v.t4c7 import walk as W  # noqa: E402


def lme(x):
    m = x.max()
    return m + np.log(np.mean(np.exp(x - m)))


def run(H, name, core, ell, parent, parent_name):
    u = L0.unit(H)
    c = L0.ctx(u)
    saved = np.asarray(u["series"][name], float)
    rf = u["rfit"][name]
    tk, d, tp = c["tk"], c["d"], c["tp"]
    refit = W.refit_dates(d)
    ends = list(refit[1:]) + [d.max() + np.timedelta64(1, "D")]
    reb, noL, lvl = parent.copy(), parent.copy(), np.full(len(d), np.nan)
    for (D, E), (_, r) in zip(zip(refit, ends), rf.iterrows()):
        days = np.flatnonzero((d >= D) & (d < E))
        if not r["active"] or json.loads(r["point"]) is None:
            continue
        p = json.loads(r["params"])
        P = W.closed(tp, D)
        tks = np.unique(tk[P])
        dl = np.asarray(p.get("delta") or np.zeros(len(tks)), float)
        for t in np.unique(tk[days]):
            T, dd = P[tk[P] == t], days[tk[days] == t]
            wt = p["w"] + dl[np.searchsorted(tks, t)]
            hT, h = wt * ell[T], wt * ell[dd]
            cl = np.clip(h, hT.min(), hT.max())
            reb[dd] = core[dd] + cl - lme(hT)
            noL[dd] = core[dd] + cl
            lvl[dd] = -lme(hT)
    a = np.isfinite(lvl)
    print(f"h{H} {name}: пересборка против записанного max |Δ| {np.abs(reb - saved).max():.3e}; активных строк {a.sum()}; уровень S среднее {np.nanmean(lvl):+.4f};"
          f" М17: {parent_name} {L0.m17(c, parent):.6f}, {name} {L0.m17(c, saved):.6f} ({100 * (L0.m17(c, saved) / L0.m17(c, parent) - 1):+.2f} %),"
          f" без уровня S {L0.m17(c, noL):.6f} ({100 * (L0.m17(c, noL) / L0.m17(c, parent) - 1):+.2f} %)")
    yr = pd.to_datetime(u["key"]["date"]).dt.year.to_numpy()
    print("   ℓ по годам:", {int(y): round(float(ell[yr == y].mean()), 4) for y in np.unique(yr)})


u22 = L0.unit(22)
m22 = np.asarray(u22["series"]["M22"], float)
run(22, "HK22", m22, u22["col"]["lf0"] - m22, m22, "M22")
u1 = L0.unit(1)
b0, lin = u1["col"]["lb0"], u1["col"]["llin"]
run(1, "HHi", b0, lin - b0, np.asarray(u1["series"]["HH½"], float), "HH½")
