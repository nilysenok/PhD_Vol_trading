"""Шум зёрен: М17 full каждого зерна узла 1–6 (без КЛ и с КЛ1) и разброс против размера шагов лестницы."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vr_lib as V  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
tp = V.tp_panel()
raw = {n: V.seed_frames(n) for n in range(0, 7)}
cal = {n: [V.kl1(f, tp) for f in fl] for n, fl in raw.items()}
fr = {}
for n in range(1, 7):
    for i, s in enumerate(V.SEEDS):
        fr[f"r{n}s{s}"] = [raw[n][i]]
        fr[f"c{n}s{s}"] = [cal[n][i]]
fr["r0"] = raw[0]
fr["c0"] = cal[0]
L = V.loss_table(fr)
W = V.window(L, tp, "full")
rows = []
for n in range(1, 7):
    for kind in "rc":
        v = [V.m17(W, f"{kind}{n}s{s}") for s in V.SEEDS]
        rows.append(dict(узел=n, вариант="без КЛ" if kind == "r" else "КЛ1", s42=v[0], s43=v[1], s44=v[2], среднее=np.mean(v), размах=max(v) - min(v), sd=np.std(v, ddof=1)))
D = pd.DataFrame(rows)
D.to_csv(OUT / "V_R_ZERNA.csv", index=False)
print(D.round(4).to_string())
print("узел 0 единственное зерно: без КЛ", V.m17(W, "r0"), "КЛ1", V.m17(W, "c0"))
r1 = D[(D["узел"] == 1) & (D["вариант"] == "без КЛ")]["среднее"].iloc[0]
print("шаг 0->1: по зерну 42:", V.m17(W, "r1s42") - V.m17(W, "r0"), "; по среднему 3 зёрен:", r1 - V.m17(W, "r0"))
