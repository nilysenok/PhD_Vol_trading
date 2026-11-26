"""Ворота X0 (D-2): 5 годовых QLIKE 2017–2021 против карточки 1.2 до 4 знаков.

CLI: --h {1,5,22} [--register]. С --register: строка (T2-X0, h) в REESTR.csv ДО расчёта; после — QLIKE dev (D1_dev,
среднее пяти годовых) и ряд F в data/regen/gl3v/T2/T2-X0_h<h>_s42.parquet (date, ticker, step, y, F, trees, seed).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t2 import core

OUT = core.ROOT / "data/regen/gl3v/T2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    h = a.h
    if a.register:
        reestr.register("T2-X0", "T2", "1", "dev", core.code_sha(), core.params_sha(core.json_params(h)),
                        note="воспроизведение X0, режим diss; ворота читают цели 2021 из scope full (как оригинал)", h=h)
    pr = core.load_x0(h)
    cols = data.feature_names("diss")
    got, frames = [], []
    for y in core.YEARS:
        m, te, sec = core.run_x0_year(pr, cols, h, y)
        got.append(core.year_qlike(te["y"].to_numpy(), te["F"].to_numpy()))
        te["step"], te["trees"], te["seed"] = y, int(m.best_iteration) + 1, 42
        frames.append(te)
        print(f"h={h} Y={y} QLIKE={got[-1]:.6f} trees={te['trees'].iloc[0]} sec={sec:.1f} n_test={len(te)}", flush=True)
    diff = np.abs(np.array(got) - np.array(core.PUBLISHED[h]))
    ok = diff.max() <= 5e-5
    print("published", core.PUBLISHED[h], "max_abs_diff", float(diff.max()), "OK" if ok else "FAIL")
    if a.register and ok:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_parquet(OUT / f"T2-X0_h{h}_s42.parquet")
        reestr.record("T2-X0", float(np.mean(got)), h=h)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
