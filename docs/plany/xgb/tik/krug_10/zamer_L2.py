"""Замер К10-Л2: время одной ячейки на боевых данных (в ячейки и каталоги ничего не пишет). Печатаются только времена и размеры, метрик нет.
  OMP_NUM_THREADS=1 PYTHONPATH=. python3 docs/plany/xgb/tik/krug_10/zamer_L2.py [опора]"""
from __future__ import annotations

import sys
import time

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import grid, st29_cell as C, st29_group as G, st32_opora as OP, st32_stages as S
from models_v2.gl3v.xgbtik.consts import MATRIX
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5
from models_v2.gl3v.xgbtik.st27_cell import base_comps


def main() -> None:
    o = sys.argv[1] if len(sys.argv) > 1 else "lp62k"
    S.register()
    panel = pd.read_parquet(MATRIX)
    comps, t5, cols = base_comps(panel), grid.read_setka(SETKA_T5), data.feature_cols()
    for h, y, t in ((5, 2019, "SBER"), (22, 2018, "SBER"), (1, 2017, "SBER")):
        t0 = time.time()
        full = OP.prepare(panel, comps, o, h)
        t1 = time.time()
        st = f"T27{o}12_5"
        rows, meta, _ = C.own_cell(full, st, t, h, y, cols, t5)
        print(f"{st} {t} h{h} Y{y}: prepare {t1 - t0:.1f} с, ячейка {time.time() - t1:.1f} с, строк прогноза {len(rows)}, точка {meta['point']}, n {meta['n_estimators']}, no_train {meta['no_train']}", flush=True)
    full = OP.prepare(panel, comps, o, 5)
    st = f"T27{o}v100_5"
    t0 = time.time()
    cs = G.setup_all(full, st, 5, 2019, cols, data.TICKERS)
    res = G.run_group(cs, st, 5, 2019, t5, ["SBER"])
    print(f"{st} h5 Y2019 (пул 17, одна бумага из выхода): {time.time() - t0:.1f} с, n {res['SBER'][1]['n_estimators']}", flush=True)
    t0 = time.time()
    z = f"T27{o}_0"
    rows, meta, _ = C.zero_cell(full, z, "SBER", 5, 2019)
    print(f"{z} h5 Y2019 SBER: {time.time() - t0:.2f} с, строк {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
