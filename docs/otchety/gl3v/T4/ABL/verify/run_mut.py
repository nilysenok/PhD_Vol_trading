"""Подложенные ошибки в СВОЁМ коде проверки (не в коде автора): должны менять ряд (иначе проверка слепа), и PIT-тест: будущие цели не меняют прошлые прогнозы."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import own as O

H = O.H1()
base = H.ser12["HGT"]
off = H.anchor["hh"]
X = np.column_stack([H.x13, H.p5 - off])
yrs = H.years()


def m(s):
    return O.m17(H.tk, O.qlike(H.y, s))


out = {}
mut = {"честный": dict(), "закрыто+1": dict(closed_plus_one=True), "эмбарго 0": dict(embargo=0), "эмбарго 5": dict(embargo=5), "эмбарго 22": dict(embargo=22)}
for nm, kw in mut.items():
    s = O.walk_trees(H.d, H.tp, H.tk, H.y, off, X, 1, yrs, **kw)
    out[nm] = dict(bit_equal_honest=bool(np.array_equal(O.bits(s), O.bits(base))), maxdiff=float(np.abs(s - base).max()), m17=m(s), n_rows_changed=int((s != base).sum()))
# PIT: цели пар с t+ >= 2020-01-01 заменены (x3) — прогнозы строк с d < 2020-01-01 не должны измениться
y2 = H.y.copy()
fut = H.tp >= np.datetime64("2020-01-01")
y2[fut] = y2[fut] * 3.0
s2 = O.walk_trees(H.d, H.tp, H.tk, y2, off, X, 1, yrs)
past = H.d < np.datetime64("2020-01-01")
out["PIT: будущие цели ×3"] = dict(past_rows_unchanged=bool(np.array_equal(O.bits(s2[past]), O.bits(base[past]))), future_rows_changed=int((s2[~past] != base[~past]).sum()))
# чувствительность (42) к seed бутстрапа у кандидатов
dev = pd.read_csv(HERE / "V_H1_DEV.csv")
ser = pd.read_parquet(HERE / "V_H1_SERIES.parquet")
rows = []
for vid in ("F_r5", "F_r22", "F_rn5", "F_rn22", "F_morn_sh", "F_rskew", "A_L", "G2", "F_vol22", "F_r1"):
    ups = [O.rule42(H.d, H.y, 1, ser["BASE"].to_numpy(), ser[vid].to_numpy(), H.tk, seed=s)[1] for s in range(6)]
    rows.append(dict(id=vid, up90_min=min(ups), up90_max=max(ups)))
pd.set_option("display.width", 200)
print(pd.DataFrame(out).T.to_string())
print(pd.DataFrame(rows).round(3).to_string())
pd.DataFrame(out).T.to_csv(HERE / "V_MUT.csv")
pd.DataFrame(rows).to_csv(HERE / "V_SEED.csv", index=False)
