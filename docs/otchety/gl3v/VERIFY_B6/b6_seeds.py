"""VERIFY_B6: разброс по зёрнам — потеря М17 dev каждого зерна (42, 43, 44) отдельно против базы (КЛ базы и кандидата — как у авторов, заданы).
Показывает, насколько «одно зерно 42» лучше или хуже среднего по зёрнам (шум зерна, не выбор по потерям)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
RD = lambda p: pd.read_parquet(V.RG + p)  # noqa: E731
seeds = (42, 43, 44)
rows = []


def go(name, h, base, bkl, cand, ckl):
    bfin = [V.calibrated(d, bkl) for d in base]
    for s, d in zip(seeds, cand):
        L = V.pair([V.calibrated(d, ckl)], bfin, h, "dev")
        up = B.p90(B.lam_own(L, h, 20000, 7))[0]  # верхняя граница 90 %, свой бутстрап B = 20000
        rows.append({"объект": name, "зерно": s, "М17_dev": V.m17(L, "a"), "потеря_%": 100 * (V.m17(L, "a") / V.m17(L, "b") - 1), "верх_%": up, "прошло_42": bool(100 * (V.m17(L, "a") / V.m17(L, "b") - 1) <= 0.5 and up <= 1.0)})
    L = V.pair([V.calibrated(d, ckl) for d in cand], bfin, h, "dev")
    rows.append({"объект": name, "зерно": "среднее потерь (61)", "М17_dev": V.m17(L, "a"), "потеря_%": 100 * (V.m17(L, "a") / V.m17(L, "b") - 1)})


fr = lambda p, h, rv, f: V.frame(RD(p), h, rv=rv, f=f)  # noqa: E731
go("XGB h1 G120 (KL1) vs T2-FULL KL2", 1, [fr(f"T2/T2-FULL_h1_s{s}.parquet", 1, "y", "F") for s in seeds], "KL2", [fr(f"U/T2S3/G120_h1_dev_s{s}.parquet", 1, "y", "F") for s in seeds], "KL1")
go("XGB h22 D3 (KL0) vs K3 KL0", 22, [fr(f"U/T2S2/K3_h22_s{s}.parquet", 22, "y", "F") for s in seeds], "KL0", [fr(f"U/T2S4/D3_h22_s{s}.parquet", 22, "y", "F") for s in seeds], "KL0")
go("LGBM h5 R2 (KL1) vs R2 KL1", 5, [fr(f"T3/T3S2.R2.h5.s{s}.parquet", 5, "rv", "f") for s in seeds], "KL1", [fr(f"T3/T3S2.R2.h5.s{s}.parquet", 5, "rv", "f") for s in seeds], "KL1")
d = pd.DataFrame(rows)
d.to_csv(OUT / "seeds_b6.csv", index=False)
print(d.round(4).to_string())
