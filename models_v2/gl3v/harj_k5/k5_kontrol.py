"""HARJ-K5: контроль воспроизведения (карточка круга 5, задание): движок в клетках окна 4 года — (5 и 1 скачок) × (пересекающиеся, непересекающиеся) — построенных конструктором круга 5 (`build_cell`),
воспроизводит готовые ряды `K4.k5-W4`, `K4.k1-W4`, `K4.k5-N-W4`, `K4.k1-N-W4` до 1e-9 по всем h, окно dev или full. Чисел круга 5 не даёт и в реестр не входит."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_kontrol as KC3
from models_v2.gl3v.harj_k4 import k4_spec as S4

from . import k5_spec as S

CELLS = ((5, False, "K4.k5-W4"), (1, False, "K4.k1-W4"), (5, True, "K4.k5-N-W4"), (1, True, "K4.k1-N-W4"))
TOL = KC3.TOL


def run(window: str) -> dict:
    """{'h<h>.<окно>': {'K4.<id>': {ok, n, max_rel_f, rv_tp_equal}}}; панель — как в круге 3 (без заполнения медианой)."""
    p, out = D.load_panel(window), {}
    for nj, nov, ref_id in CELLS:
        st = S.build_cell(nj, 4, nov)
        for h in S.HORIZONS:
            fr, _ = D.forecast(p, st, h, window)
            ref = pd.read_parquet(S4.series_path(S4.BY_ID[ref_id], h, window))
            out.setdefault(f"h{h}.{window}", {})[ref_id] = KC3.compare(fr, ref)
    return out
