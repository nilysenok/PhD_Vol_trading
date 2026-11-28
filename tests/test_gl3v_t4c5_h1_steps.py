"""Р5-C5H1, G4: вложение (γ = 0 или x ≡ NaN ≡ база побитно) и интерфейс шести ступеней."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h1_core as C, h1_steps as S
from models_v2.gl3v.t4c5.h1syn import make_panel, to_h5


@pytest.fixture(scope="module")
def panels():
    fr1 = make_panel(n_days=400, n_tick=13, seed=3)
    return fr1, to_h5(fr1)


def call(name, panels, **kw):
    fr1, fr5 = panels
    return S.run_step(name, fr5 if name.startswith("M1w") else fr1, fr1 if name.startswith("M1w") else None, **kw)


@pytest.mark.parametrize("name", sorted(S.SPEC))
def test_nesting_gamma_zero_is_base_bitwise(panels, name):
    fr = panels[1] if name.startswith("M1w") else panels[0]
    out, gam = call(name, panels, min_sess=10**9)
    assert set(gam.values()) == {0.0} and np.array_equal(out, fr["lf"].to_numpy())


@pytest.mark.parametrize("name", sorted(S.SPEC))
def test_nesting_x_nan_is_base_bitwise(panels, name):
    fr = panels[1] if name.startswith("M1w") else panels[0]
    out, _ = C.walk_gamma(fr, np.full(len(fr), np.nan), min_sess=1)
    assert np.array_equal(out, fr["lf"].to_numpy())


@pytest.mark.parametrize("name", sorted(S.SPEC))
def test_step_changes_forecast_after_warmup_and_keeps_shape(panels, name):
    fr = panels[1] if name.startswith("M1w") else panels[0]
    out, gam = call(name, panels)
    assert out.shape == (len(fr),) and np.isfinite(out).all()
    if name in ("M1", "M1o", "M1w", "M1wo"):
        assert max(gam.values()) > 0.0 and not np.array_equal(out, fr["lf"].to_numpy())


def test_wrappers_equal_run_step(panels):
    fr1, fr5 = panels
    assert np.array_equal(S.m1(fr1)[0], S.run_step("M1", fr1)[0])
    assert np.array_equal(S.m1o(fr1)[0], S.run_step("M1o", fr1)[0])
    assert np.array_equal(S.m1p(fr1)[0], S.run_step("M1p", fr1)[0])
    assert np.array_equal(S.m1w(fr5, fr1)[0], S.run_step("M1w", fr5, fr1)[0])
    assert np.array_equal(S.m1wo(fr5, fr1)[0], S.run_step("M1wo", fr5, fr1)[0])
    assert np.array_equal(S.m1wp(fr5, fr1)[0], S.run_step("M1wp", fr5, fr1)[0])


def test_unknown_step_refused_and_perm_not_for_own(panels):
    with pytest.raises(KeyError):
        S.run_step("K1", panels[0])
    with pytest.raises(ValueError):
        S.x_for("M1o", panels[0], seed=1)


def test_h5_x_taken_by_date_of_h5_row_from_h1_errors(panels):
    fr1, fr5 = panels
    x5 = S.x_for("M1w", fr5, fr1)
    xs = C.x_common(C.errors(fr1), 5)
    d = fr5["date"].iloc[300]
    assert x5[300] == pytest.approx(xs.get(d, np.nan), nan_ok=True)
    assert np.isfinite(x5).sum() > 0.8 * len(x5)
