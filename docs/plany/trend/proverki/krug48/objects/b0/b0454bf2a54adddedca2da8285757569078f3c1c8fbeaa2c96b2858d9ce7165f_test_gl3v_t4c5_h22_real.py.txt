"""Р5-C5H22: смоук формы на реальном кадре h22 dev (дата и t⁺ ≤ 2021-12-31): выходы конечны, форма совпадает, β ∈ GRID. Метрик нет."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4 import c1_stage as S
from models_v2.gl3v.t4c4 import frame as FR4
from models_v2.gl3v.t4c5 import h22_core as C, h22_mkt as K


@pytest.fixture(scope="module")
def real():
    try:
        fr = FR4.base_frame(22, "dev")
    except Exception as e:  # данные недоступны в этой копии
        pytest.skip(f"кадр h22 dev недоступен: {type(e).__name__}")
    return fr, fr["ll"].to_numpy(float), S.steps_of(fr)


def test_shapes_finite_and_dev_bounds(real):
    fr, lf, st = real
    assert fr["date"].max() <= np.datetime64("2021-12-31") and fr["tp"].max() <= np.datetime64("2021-12-31")
    z1, l1 = C.z1_walk(fr, st, lf)
    zt, _ = C.z1t_walk(fr, st, lf)
    zc, _ = C.z1c_walk(fr, st, lf)
    mh, lm = K.mhat_walk(fr, st)
    z2, _ = K.z2_walk(fr, st, lf, mh, z1)
    z2t, _ = K.z2t_walk(fr, st, lf, mh, z1)
    for o in (z1, zt, zc, z2, z2t):
        assert o.shape == lf.shape and np.isfinite(o).all()
    assert set(r["beta"] for r in l1) <= set(C.GRID.tolist())
    assert np.isfinite(mh).any() and np.isnan(mh).any() and lm
    # до накопления 250 прогнозов бумаги (первые строки) выход равен входу побитно
    first = (fr.groupby("ticker").cumcount() < C.MIN_ANCH - 1).to_numpy()
    assert np.array_equal(z1[first], lf[first])
