"""Р5-C5H1, G2–G3: ẽ, z, x — известный ответ на малом примере; γ — известный ответ; γ = 0 до 126 сессий."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h1_core as C
from models_v2.gl3v.t4c5.h1syn import make_panel

D = pd.bdate_range("2020-01-01", periods=5)


def small_frame(drop_b_last: bool = False) -> pd.DataFrame:
    e = {"A": [.1, .2, .4, .8], "B": [.3, .2, .0, .4], "C": [.2, .2, .2, .6]}
    rows = [(D[k], t, D[k + 1], float(np.exp(v[k])), 0.0) for t, v in e.items() for k in range(4)]
    fr = pd.DataFrame(rows, columns=list(C.COLS))
    return fr[~((fr["ticker"] == "B") & (fr["tp"] == D[4]))] if drop_b_last else fr


def test_errors_indexed_by_closing_date_tp():
    E = C.errors(small_frame())
    assert list(E.index) == list(D[1:5])          # пара закрыта в t⁺, не в date
    assert E.loc[D[2], "A"] == pytest.approx(.2)


def test_x_common_known_answer():
    x = C.x_common(C.errors(small_frame()), 1, min_n=3)
    z = [(.1 + .3 + .2) / 3, .2, (.4 + 0 + .2) / 3, (.8 + .4 + .6) / 3]
    prior = [np.nan, z[0], (z[0] + z[1]) / 2, (z[0] + z[1] + z[2]) / 3]
    exp = np.array(z) - np.array(prior)
    assert np.isnan(x.iloc[0]) and np.allclose(x.to_numpy()[1:], exp[1:], atol=1e-12)


def test_min_tickers_threshold():
    E = C.errors(small_frame(drop_b_last=True))
    assert np.isnan(C.z_series(E, 3).iloc[-1]) and np.isfinite(C.z_series(E, 2).iloc[-1])
    assert C.z_series(C.errors(small_frame()), 4).isna().all()


def test_x_own_uses_own_ticker_only():
    xw = C.x_own(C.errors(small_frame()), 1)
    assert xw.loc[D[3], "A"] == pytest.approx(.4 - (.1 + .2) / 2)
    assert xw.loc[D[3], "B"] == pytest.approx(0.0 - (.3 + .2) / 2)


def test_check_frame_rejects_tp_not_after_date():
    fr = small_frame().assign(tp=lambda f: f["date"])
    with pytest.raises(ValueError):
        C.check_frame(fr)
    with pytest.raises(ValueError):
        C.errors(fr)


@pytest.mark.parametrize("beta,expected", [(0.6, 0.6), (1.7, 1.0), (-0.5, 0.0), (0.0, 0.0)])
def test_fit_gamma_known_answer_and_bounds(beta, expected):
    x = np.random.default_rng(1).standard_normal(400) * 0.3
    lf = np.full(400, -6.0)
    y = np.exp(lf + beta * x)
    assert C.fit_gamma(y, lf, x) == pytest.approx(expected, abs=1e-9)
    assert C.fit_gamma(y[:0], lf[:0], x[:0]) == 0.0


def test_gamma_zero_before_min_sessions_bitwise_base():
    fr = make_panel(n_days=100)
    x = C.lookup_common(fr, C.x_common(C.errors(fr)))
    out, gam = C.walk_gamma(fr, x)
    assert set(gam.values()) == {0.0}
    assert np.array_equal(out, fr["lf"].to_numpy())


def test_gamma_positive_with_signal_and_in_bounds():
    fr = make_panel()
    x = C.lookup_common(fr, C.x_common(C.errors(fr)))
    out, gam = C.walk_gamma(fr, x)
    late = [g for k, g in gam.items() if k >= "2019-06"]
    assert late and all(0.0 <= g <= 1.0 for g in gam.values()) and np.mean(late) > 0.2
    assert not np.array_equal(out, fr["lf"].to_numpy())


def test_gamma_uses_pool_before_month_only():
    fr = make_panel()
    tp = fr["tp"].to_numpy("datetime64[ns]")
    m = C.pool_mask(tp, np.datetime64("2019-03-01"))
    assert m.sum() > 0 and tp[m].max() < np.datetime64("2019-03-01") and tp[~m].min() >= np.datetime64("2019-03-01")
