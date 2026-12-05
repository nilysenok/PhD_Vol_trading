"""G12: мутант-утечка h1: lx, lx5 дня d берутся у следующей сессии (бар d+1) — обучение зерна 42, шаги 2019, 2022, 2025 (b4_train.py obanext next 42 2019,2022,2025). Сравнение с честным
зерном 42 на тех же шагах: max |Δ ln F| ансамбля, М17 по строкам этих лет. Мутант обязан менять ряд (> 1e-6) и М17 (утечка улучшает)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import pickle

import numpy as np
import pandas as pd

import pc14 as pc

S, YS = 42, (2019, 2022, 2025)
res = {}
for tag in ("oba", "obanext"):
    parts = {Y: pickle.load(open(pc.step_paths(tag, S, Y), "rb")) for Y in YS}
    # K1p шага Y берёт ES шага Y−1 (соседние шаги в этом прогоне не обучались) — сравниваем сырой ансамбль ½ chain + ½ TR, одинаково у обоих
    rows = []
    for Y in YS:
        c, t = parts[Y]["chain"]["test"], parts[Y]["tr"]["test"]
        a, b = c.sort_values(["ticker", "date"]).reset_index(drop=True), t.sort_values(["ticker", "date"]).reset_index(drop=True)
        assert a["date"].equals(b["date"])
        rows.append(a[["date", "ticker", "rv"]].assign(f=np.exp(0.5 * np.log(a["f"]) + 0.5 * np.log(b["f"]))))
    res[tag] = pd.concat(rows, ignore_index=True)
a, b = (res[k].sort_values(["ticker", "date"]).reset_index(drop=True) for k in ("oba", "obanext"))
assert a["date"].equals(b["date"]) and a["ticker"].equals(b["ticker"])
d = float(np.abs(np.log(a["f"]) - np.log(b["f"])).max())
qa, qb = pc.losses(a, YS), pc.losses(b, YS)
ma, mb = qa.groupby("ticker")["q"].mean().mean(), qb.groupby("ticker")["q"].mean().mean()
print(f"сырой ансамбль ½ chain + ½ TR (без K1p; одинаков у обоих) по строкам 2019, 2022, 2025, зерно 42: честный М17 {ma:.6f}; мутант «бар d+1» {mb:.6f} ({100 * (1 - mb / ma):+.2f} % к честному); max|Δ ln F| {d:.4f}")
for Y in YS:
    ya, yb = qa[qa["year"] == Y], qb[qb["year"] == Y]
    print(f"  {Y}: честный {ya.groupby('ticker')['q'].mean().mean():.6f}, мутант {yb.groupby('ticker')['q'].mean().mean():.6f}")
ok = d > 1e-6 and abs(ma - mb) > 1e-6
print("G12", "OK (мутант ловится)" if ok else "FAIL (мутант не ловится)")
sys.exit(0 if ok else 1)
