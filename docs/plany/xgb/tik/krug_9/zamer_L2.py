"""Замер К9-Л2: время одной ячейки на боевых данных (в ячейки и каталоги ничего не пишет). Только якоря ≤ 2021 печатаются по времени, метрик нет.
  OMP_NUM_THREADS=1 python3 docs/plany/xgb/tik/krug_9/zamer_L2.py [опора]"""
from __future__ import annotations

import sys
import time

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import grid, st29_cell as C, st29_group as G, st29_opora as OP, st29_stages as S
from models_v2.gl3v.xgbtik.consts import MATRIX
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5
from models_v2.gl3v.xgbtik.st27_cell import base_comps


def main() -> None:
    s = sys.argv[1] if len(sys.argv) > 1 else "k"
    S.register()
    panel = pd.read_parquet(MATRIX)
    comps, t5, cols = base_comps(panel), grid.read_setka(SETKA_T5), data.feature_cols()
    for z, h, y, t in (("q", 5, 2019, "SBER"), ("c", 5, 2019, "SBER"), ("q", 22, 2018, "SBER"), ("c", 1, 2017, "SBER")):
        t0 = time.time()
        full = OP.prepare(panel, comps, s, z, h)
        t1 = time.time()
        st = f"T26{s}{z}12_5"
        rows, meta, _ = C.own_cell(full, st, t, h, y, cols, t5)
        print(f"{st} {t} h{h} Y{y}: prepare {t1 - t0:.1f} с, ячейка {time.time() - t1:.1f} с, строк прогноза {len(rows)}, точка {meta['point']}, n {meta['n_estimators']}, no_train {meta['no_train']}", flush=True)
    full = OP.prepare(panel, comps, s, "q", 5)
    st = f"T26{s}qv100_5"
    t0 = time.time()
    cs = G.setup_all(full, st, 5, 2019, cols, data.TICKERS)
    res = G.run_group(cs, st, 5, 2019, t5, ["SBER"])
    print(f"{st} h5 Y2019 (пул 17, одна бумага из выхода): {time.time() - t0:.1f} с, n {res['SBER'][1]['n_estimators']}", flush=True)


if __name__ == "__main__":
    main()
