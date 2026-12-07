"""Q1 добавка: почему dev не видит выброса. По годам: максимум отношения J_t^λ строки к максимуму J^λ обучающих пар (lpeg, lp62g, h1), число строк с отношением > 1 и > 2,
и максимум |z − ln f_st| по строкам (насколько опора с J уходит от st в одной строке)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from r02_lib import R

pd.set_option("display.width", 200)
for name in ("lpeg", "lp62g", "l062k"):
    m = pd.read_parquet(R / f"q1_{name}.parquet")
    m["ratio"] = m["j0p"] / m["jmax_tr"]
    m["gap"] = np.abs(np.log(m["f_b"] / m["f_a"]))
    g = m.groupby("year").agg(max_ratio=("ratio", "max"), n_gt1=("ratio", lambda s: int((s > 1).sum())), n_gt2=("ratio", lambda s: int((s > 2).sum())), max_gap=("gap", "max"), n_gap_gt2=("gap", lambda s: int((s > 2).sum())), dM=("dc", "sum"))
    print(f"\n{name} h1")
    print(g.round(3).to_string())
