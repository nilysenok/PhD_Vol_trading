"""VERIFY_S7B (G5, G6, дополнение): ступени лестниц, принятые по (42) — переобучение XGBoost h5 (F7, T300, T200; 3 зерна) и LightGBM h5 (F20, F19, F17; зерно 42) и побитная сверка с рядами авторов.
Запуск: python3 -W ignore vladder.py -> cmp_ladder.csv (ряды пишутся в mine_*, как у основных скриптов)"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RG = HERE.parents[3] / "data/regen/gl3v"
rows = []
env = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
import os  # noqa: E402

env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
for case in ("F7", "T300", "T200"):
    for s in (42, 43, 44):
        subprocess.run([sys.executable, "-W", "ignore", str(HERE / "vx2.py"), case, str(s), "2"], env=env, check=True, stdout=subprocess.DEVNULL)
for case in ("F20", "F19", "F17"):
    subprocess.run([sys.executable, "-W", "ignore", str(HERE / "vl1.py"), case, "42", "2"], env=env, check=True, stdout=subprocess.DEVNULL)


def rd(p, extra=None):
    d = pd.read_parquet(RG / p)
    d["date"] = pd.to_datetime(d["date"])
    return d


def cmpf(a, b, col_a, col_b, label):
    m = a[["date", "ticker", col_a]].merge(b[["date", "ticker", col_b]], on=["date", "ticker"], how="outer", suffixes=("_m", "_a"), indicator=True)
    both = m[m["_merge"] == "both"]
    x, z = both[f"{col_a}_m" if col_a == col_b else col_a].to_numpy(np.float64), both[f"{col_b}_a" if col_a == col_b else col_b].to_numpy(np.float64)
    rows.append({"сравнение": label, "общих": len(both), "только_мои": int((m["_merge"] == "left_only").sum()), "только_автора": int((m["_merge"] == "right_only").sum()), "побитно": bool((x == z).all()), "макс_abs_dlnF": float(np.max(np.abs(np.log(x) - np.log(z))))})
    print(rows[-1], flush=True)


for case in ("F7", "T300", "T200"):
    for s in (42, 43, 44):
        mine = pd.read_parquet(HERE / f"mine_x2_{case}_s{s}.parquet")
        mine["date"] = pd.to_datetime(mine["date"])
        au = pd.concat([rd(f"T2/T2S5.{case}_h5_dev_s{s}.parquet"), rd(f"T2/T2S5.{case}_h5_add_s{s}.parquet")], ignore_index=True) if case != "x" else None
        cmpf(mine, au, "F", "F", f"XGB h5 {case} зерно {s}: моё vs автор")
for case in ("F20", "F19", "F17"):
    mine = pd.read_parquet(HERE / f"mine_l1_{case}_s42.parquet")
    mine["date"] = pd.to_datetime(mine["date"])
    au = pd.concat([rd(f"T3/T3S4.h5.{case}.h5.s42.parquet"), rd(f"T3/T3S4.h5.{case}.full.h5.s42.parquet")], ignore_index=True)
    cmpf(mine, au, "f", "f", f"LightGBM h5 {case} зерно 42: моё vs автор")
pd.DataFrame(rows).to_csv(HERE / "cmp_ladder.csv", index=False)
