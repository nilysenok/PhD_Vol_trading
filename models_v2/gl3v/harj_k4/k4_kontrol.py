"""HARJ-K4: контроль воспроизведения (карточка круга 4, разд. 5): движок круга 4 в клетках (5, расширяющееся, пересекающиеся) и (1, расширяющееся, пересекающиеся), построенных конструктором
решётки (`build_cell`, а не готовыми объектами круга 3), воспроизводит готовые ряды `K3.S3k` и `K3.S3k1` до 1e-9 по всем h, окно dev или full. Чисел круга 4 не даёт и в реестр не входит."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_kontrol as KC3, k3_spec as S3

from . import k4_spec as S

CELLS = ((5, "S3k"), (1, "S3k1"))
TOL = KC3.TOL


def run(window: str) -> dict:
    """{'h<h>.<окно>': {'K3.<id>': {ok, n, max_rel_f, rv_tp_equal}}} — для каждого h; панель — как в круге 3 (без заполнения медианой)."""
    p, out = D.load_panel(window), {}
    for nj, n3 in CELLS:
        st = S.build_cell(nj, None, False)
        for h in S.HORIZONS:
            fr, _ = D.forecast(p, st, h, window)
            ref = pd.read_parquet(S3.series_path(S3.BY_N[n3], h, window))
            out.setdefault(f"h{h}.{window}", {})[f"K3.{n3}"] = KC3.compare(fr, ref)
    return out
