"""Р5-C6H22: смоук формы на реальном кадре h22 dev (дата и t⁺ ≤ 2021-12-31): выходы конечны, форма совпадает, вложение. Метрик нет."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4 import c1_stage as S
from models_v2.gl3v.t4c4 import frame as FR4
from models_v2.gl3v.t4c6 import h22_g as G, h22_lvl as L, h22_sb as SB


@pytest.fixture(scope="module")
def real():
    try:
        fr = FR4.base_frame(22, "dev")
        hist = G.load_hist(sorted(fr["ticker"].unique()))
    except Exception as e:  # данные недоступны в этой копии
        pytest.skip(f"кадр h22 dev или бары недоступны: {type(e).__name__}")
    return fr, fr["ll"].to_numpy(float), S.steps_of(fr), L.rv_obs(fr, hist)


def test_shapes_finite_levels_and_dev_bounds(real):
    fr, lf, st, obs = real
    assert fr["date"].max() <= np.datetime64("2021-12-31") and fr["tp"].max() <= np.datetime64("2021-12-31")
    assert obs["t"].max() <= np.datetime64("2021-12-31") and obs["t"].min() < np.datetime64("2017-01-01")
    own = L.level_own(fr, obs)
    assert np.isfinite(own).all() and (own > 0).all()                       # к первой дате dev у каждой бумаги ≥ 500 закрытых пар (G_h22.md)
    zy, log = L.zy_walk(fr, st, lf, own)
    zp, _ = L.zy_walk(fr, st, lf, L.level_pool(fr, obs, own))
    cl = L.cl_walk(fr, lf)
    for o in (zy, zp, cl):
        assert o.shape == lf.shape and np.isfinite(o).all()
    assert all(0.0 <= r["w"] <= 1.0 for r in log) and np.array_equal(zy[st[0].test], lf[st[0].test])


def test_sb_shapes_condition_and_controls(real):
    fr, lf, st, obs = real
    al = SB.alarms(SB.mkt_level(obs))
    b = SB.signal(fr["date"].to_numpy("datetime64[ns]"), al)
    assert SB.condition(b)[1] and set(np.unique(b)) <= {0, 1}
    out, log = SB.sb_walk(fr, st, lf, b)
    sbp, _ = SB.sb_walk(fr, st, lf, SB.shift_b(fr, b), require=False)
    pm, _ = SB.sb_walk(fr, st, lf, SB.perm_b(fr, b), require=False)
    for o in (out, sbp, pm):
        assert o.shape == lf.shape and np.isfinite(o).all()
    assert all(abs(r["psi"]) <= SB.PSI_MAX for r in log) and np.array_equal(out[b == 0], lf[b == 0])
    early = (fr["date"] <= np.unique(fr["date"].to_numpy())[SB.SHIFT - 1]).to_numpy()
    assert (SB.shift_b(fr, b)[early] == 0).all()                            # первые 252 даты кадра — b = 0, без переноса
