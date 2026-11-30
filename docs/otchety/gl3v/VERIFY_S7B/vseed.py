"""VERIFY_S7B (G7, дополнение): чувствительность решения (42) однозёрновых версий к выбору зерна (42, 43, 44) — «попробуй сломать»; база — среднее трёх зёрен (61), КЛ по (24) на собственном ряде.
Запуск: PYTHONPATH=<корень> python3 -W ignore vseed.py -> seed_sens_s7b.csv"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/VERIFY_R5S"))
import vboot as B  # noqa: E402
import vlib as V  # noqa: E402
import vsel as S  # noqa: E402

V.ROOT = str(ROOT) + "/"
V.RG = V.ROOT + "data/regen/gl3v/"
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
MX = lambda tag: pd.read_parquet(HERE / f"mine_{tag}.parquet")  # noqa: E731
fr = lambda df, h, rv, f: V.frame(df, h, rv=rv, f=f)  # noqa: E731
SEEDS = (42, 43, 44)
rows = []
for name, h, base, cand in (("XGB h1 S1 (D4, одно зерно)", 1, [fr(MX(f"x1_G120_s{s}"), 1, "y", "F") for s in SEEDS], lambda s: fr(MX(f"x1_D4_s{s}"), 1, "y", "F")),
                            ("XGB h5 K2 (одно зерно = T2S5.S1 h5)", 5, [fr(MX(f"x2_D1_s{s}"), 5, "y", "F") for s in SEEDS], lambda s: fr(MX(f"x2_K2_s{s}"), 5, "y", "F")),
                            ("LightGBM h5 S1 (одно зерно)", 5, [fr(MX(f"l1_R2_s{s}"), 5, "rv", "f") for s in SEEDS], lambda s: fr(MX(f"l1_S1_s{s}"), 5, "rv", "f"))):
    sb = S.select(base, h)
    bfin = S.final_frames(base, sb["pick"])
    for s in SEEDS:
        c = [cand(s)]
        sc = S.select(c, h)
        L = V.pair(S.final_frames(c, sc["pick"]), bfin, h, "dev")
        d = B.decision(L, h)
        rows.append({"объект": name, "зерно": s, "КЛ": sc["pick"], "М17_dev": V.m17(L, "a"), "потеря_%": d["loss"], "верх_%": d["up_replica"], "верх_own_B20000_%": d["up_own_big"], "(а)": d["loss"] <= 0.5, "(б)": d["up_replica"] <= 1.0})
T = pd.DataFrame(rows)
T.to_csv(HERE / "seed_sens_s7b.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(4).to_string())
