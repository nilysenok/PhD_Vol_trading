"""Р5-C6H1, G1: расчёты Г на реальных входах dev совпадают с G_h1.md; бары ≤ 2021-12-31, без QLIKE кандидатов."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c6 import h1_g as G


@pytest.fixture(scope="module")
def dev():
    return G.load_dev()


def test_g_numbers_match_report(dev):
    fr, feat, tbl = dev
    a, q2, c = G.avail(fr, feat), G.q2_counts(fr, feat), G.corr_gd(feat, tbl)
    assert fr["tp"].max() <= pd.Timestamp("2021-12-31") and feat["date"].max() <= pd.Timestamp("2021-12-31")
    assert a["share"] == pytest.approx(0.9939, abs=5e-5) and a["n"] == 21454
    assert (q2["n_q2"], q2["n_q2_gap_d"], q2["n_q2_gap_tp"], q2["n_gap_d"]) == (372, 83, 1, 125)
    assert c["xD"] == pytest.approx(0.2169, abs=5e-5) and c["n"] == 31798 and c["lg"] == pytest.approx(-0.2844, abs=5e-5)
    cond = G.conditions(a, q2, c)
    assert cond["N1"][0] and cond["G2"][0]


def test_real_features_pit_by_truncation(dev):
    """Реальные бары одной бумаги: признаки дат ≤ D не меняются, если бары после D отрезаны."""
    from models_v2.gl3v.t4c6 import h1_feat as FE
    D = pd.Timestamp("2019-06-28")
    t = "SBER" if (G.M.BARS / "SBER.parquet").exists() else "AFLT"
    full = FE.ticker_features(FE.read_bars(t, pd.Timestamp("2019-12-31")), t).set_index("date")
    cut = FE.ticker_features(FE.read_bars(t, D), t).set_index("date")
    for col in ("q", "xG", "rv", "nbar"):
        assert np.array_equal(full.loc[:D, col].to_numpy(float), cut.loc[:D, col].to_numpy(float), equal_nan=True), col
    assert full["q"].std() > 0.05
