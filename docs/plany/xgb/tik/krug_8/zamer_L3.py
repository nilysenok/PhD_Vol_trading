"""Разовый замер времени ячеек К8-Л3 (ничего не записывает в ячейки): python3 docs/plany/xgb/tik/krug_8/zamer_L3.py [ступень] [h] [год] [бумага]."""
import sys
import time

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import grid, st27_stages as S
from models_v2.gl3v.xgbtik.consts import MATRIX
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5
from models_v2.gl3v.xgbtik import st27_cell as C

st, h, y, t = (sys.argv + [None] * 5)[1:5]
st, h, y, t = st or "T25k12_5", int(h or 5), int(y or 2019), t or "SBER"
S.register()
panel = pd.read_parquet(MATRIX)
t0 = time.time()
comps = C.base_comps(panel)
full = C.prepare(panel, comps, S.variant_of(st), h)
print(f"prepare {time.time() - t0:.1f} с", flush=True)
g = grid.read_setka(SETKA_T5)
cols = data.feature_cols()
t0 = time.time()
if S.ST27[st]["kind"] in ("gtune", "gmulti"):
    cs = C.setup_all(full, st, h, y, cols, data.TICKERS)
    res = C.run_group(cs, st, h, y, g, [t])
    rows, meta, _ = res[t]
else:
    rows, meta, _ = C.own_cell(full, st, t, h, y, cols, g, 1)
print(f"{st} h{h} {y} {t}: {time.time() - t0:.1f} с; строк {len(rows)}; n_train_tune {meta['n_train_tune']} n_val {meta['n_val']} n_train_final {meta['n_train_final']} "
      f"n_test {meta['n_test']} без цели {meta['n_test_no_target']}; point {meta.get('point')} n {meta.get('n_estimators')}")
