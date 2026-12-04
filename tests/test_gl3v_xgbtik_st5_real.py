"""xgbtik st5: реальная ячейка — зерно 42 Т10_a побитно воспроизводит ŷ готовой ячейки T6_5a; сквозные имена ступеней.

Якорь 2017 (даты прогноза 2017; dev). Пропускается, если матрицы или ячеек T6_5a нет (чужая рабочая копия).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, grid, store
from models_v2.gl3v.xgbtik import st2_stages as S2
from models_v2.gl3v.xgbtik import st5_cell as C5
from models_v2.gl3v.xgbtik import st5_stages as S5

CELL = ("SBER", 5, 2017)


def have() -> bool:
    return consts.MATRIX.exists() and all(store.paths("T6_5a", t, *CELL[1:])[1].exists() for t in data.TICKERS)


@pytest.mark.skipif(not have(), reason="нет матрицы или ячеек T6_5a")
def test_seed42_reproduces_t6_5a_bitwise():
    g = grid.read_setka(S2.SETKA_T5)
    panel, cols = pd.read_parquet(consts.MATRIX), data.feature_cols()
    pt, n = C5.common_point("T6_5a", CELL[1], CELL[2], g)
    out, meta = C5.run_stage_cell(panel, "T10_a", CELL[0], CELL[1], CELL[2], cols, g, 1)  # внутри — сверка с источником
    src = pd.read_parquet(store.paths("T6_5a", *CELL)[0])
    assert (meta["point"], meta["n_estimators"]) == (pt, n) and meta["seed42_equals_source"]
    assert np.array_equal(src["yhat"].to_numpy(), out["yhat_42"].to_numpy())
    assert np.array_equal(src["date"].to_numpy(), out["date"].to_numpy())
    assert out["date"].max() <= pd.Timestamp("2017-12-31") and len(set(out[f"yhat_{s}"].round(7).sum() for s in S5.SEEDS)) == 5
    print(f"T10_a {CELL}: точка {pt}, n {n}; зерно 42 == T6_5a побитно; s2_tr {meta['s2_tr']:.5f} (T6_5a {np.unique(src['s2_tr'])[0]:.5f})")


def test_names_registered_and_stage_plans():
    S5.register()
    for s in ("T5b", "T5v", "T6_5b", "T6_5v", "T10_a", "T10_b", "T10_v"):
        assert s in consts.STAGES and consts.STAGES[s][1] is False
    assert S5.stages_for("a") == ["T10_a"] and S5.stages_for("v") == ["T5v", "T6_5v", "T10_v"]
    assert {S5.source_of(s) for s in ("T10_a", "T10_b", "T10_v", "T6_5b", "T5b")} == {"T6_5a", "T6_5b", "T6_5v", "T5b", None}
    cols = data.feature_cols() if consts.MATRIX.exists() else None
    if cols:
        assert [len(S5.cols_of(s, cols)) for s in ("T10_a", "T10_b", "T10_v")] == [23, 122, 234]
