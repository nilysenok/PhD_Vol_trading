"""VERIFY_B6: XGBoost h1 S1 — откуда выигрыш и насколько число деревьев 120 подогнано под dev.

Одна модель на год и вариант обучения, 250 деревьев (зерно 42); прогноз по префиксу n деревьев (префикс = модель с n деревьями при том же зерне; проверяется
побитно на n = 120 против ряда автора). Варианты обучения: A — все закрытые пары t+ <= 31.12.(Y-1) (как S1); B — t+ <= 31.12.(Y-2) (состав обучения базы,
без года Y-1, который у базы идёт в блок ES). Оценка — М17 dev (строгое окно) и М17 full против базы T2-FULL + КЛ2; КЛ1 и КЛ0 заданы, не выбираются.
Запуск: PYTHONPATH=<корень> python3 b6_sens.py <n_jobs> <scratch>
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vlib as V  # noqa: E402
import b6_xgb as X  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
nj = int(sys.argv[1])
GRID = [60, 80, 100, 110, 116, 120, 130, 150, 180, 207, 250]
cx = X.C.Ctx(1, "mix", False, False, scope="full")
par = X.hp(1, 8)
t = np.log(cx.y + 1e-10)
ok = np.isfinite(t)
res = {(v, n): [] for v in "AB" for n in GRID}
for Y in range(2017, 2026):
    te = np.flatnonzero(cx.year == Y)
    for v, lag in (("A", 1), ("B", 2)):
        tr = np.flatnonzero((cx.tp <= X.E(Y - lag)) & ok)
        assert cx.tp[tr].max() <= X.E(Y - lag)
        m = X.model(par, 42, max(GRID), nj, False)
        m.fit(cx.X[tr], t[tr], verbose=False)
        for n in GRID:
            f = np.clip(np.exp(m.predict(cx.X[te], iteration_range=(0, n))), 1e-10, None)
            res[(v, n)].append(pd.DataFrame({"date": cx.date[te], "ticker": cx.ticker[te], "rv": cx.y[te], "f": f}))
    print("год", Y, flush=True)
seeds = (42, 43, 44)
base = [V.frame(pd.read_parquet(V.RG + f"T2/T2-FULL_h1_s{s}.parquet"), 1, "y", "F") for s in seeds]
bfin = [V.calibrated(d, "KL2") for d in base]
au = V.frame(pd.concat([pd.read_parquet(V.RG + f"U/T2S3/S1_h1_{s}_s42.parquet") for s in ("dev", "add")], ignore_index=True), 1, "y", "F")
a120 = pd.concat(res[("A", 120)], ignore_index=True)
j = au.merge(a120, on=["date", "ticker"], suffixes=("_a", "_b"))
print("n=120, вариант A, префикс 250 деревьев против ряда автора: побитно F32 =", bool((j["f_a"].astype("float32").to_numpy() == j["f_b"].astype("float32").to_numpy()).all()), "строк", len(j))
rows = []
for (v, n), parts in res.items():
    raw = V.frame(pd.concat(parts, ignore_index=True), 1, "rv", "f")
    for kl in ("KL0", "KL1"):
        c = V.calibrated(raw, kl)
        Ld, Lf = V.pair([c], bfin, 1, "dev"), V.pair([c], bfin, 1, "full")
        yrs = {y: V.m17(Lf, "a", years=[y]) / V.m17(Lf, "b", years=[y]) - 1 for y in range(2017, 2026)}
        rows.append({"вариант": v, "деревьев": n, "КЛ": kl, "М17_dev": V.m17(Ld, "a"), "М17_dev_база": V.m17(Ld, "b"), "потеря_dev_%": 100 * (V.m17(Ld, "a") / V.m17(Ld, "b") - 1),
                     "М17_full": V.m17(Lf, "a"), "потеря_full_%": 100 * (V.m17(Lf, "a") / V.m17(Lf, "b") - 1), **{f"г{y}_%": 100 * x for y, x in yrs.items()}})
d = pd.DataFrame(rows)
d.to_csv(OUT / "sens_h1_trees.csv", index=False)
print(d.round(3).to_string())
