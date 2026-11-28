"""Р5-C7D, K7-6: блоки C7 h5/h22 на реальных входах dev — независимая сверка строк SBER с прямым счётом, граница dev, доли NaN."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import feat_h1 as FE, feat_h5 as F5, feat_h22 as F22, g5, inputs as I


@pytest.fixture(scope="module")
def real():
    fr = I.frame(5, "dev")
    K = I.keys(I.DEV_END, (5,))
    store, cp, px = FE.load_store(I.DEV_END), F5.load_parts("dev"), F5.closes(I.DEV_END)
    B5 = F5.blocks5(fr, store, K[["date", "ticker", "rv"]], cp, px)
    return dict(fr=fr, K=K, store=store, cp=cp, px=px, B5=B5, B22=F22.blocks22(fr, store, cp))


def test_real_sber_rows_equal_bruteforce(real):
    s = real["store"].query("ticker == 'SBER'").sort_values("date").reset_index(drop=True)
    px = real["px"].query("ticker == 'SBER'").sort_values("date").reset_index(drop=True)
    B = real["B5"].query("ticker == 'SBER'").set_index("date")
    B22 = real["B22"].query("ticker == 'SBER'").set_index("date")
    for d in pd.to_datetime(["2017-03-15", "2018-07-10", "2019-11-20", "2021-06-02", "2021-12-22"]):
        i, j = int(np.flatnonzero(s["date"] == d)[0]), int(np.flatnonzero(px["date"] == d)[0])
        assert B.loc[d, "er"] == pytest.approx(s["xD"].iloc[i - 4:i + 1].mean())
        assert B22.loc[d, "er"] == pytest.approx(s["xD"].iloc[i - 21:i + 1].mean())
        assert B.loc[d, "lev"] == pytest.approx(min(np.log(px["px"].iloc[j] / px["px"].iloc[j - 5]), 0.0))
        w = s["xWs"].iloc[i - 4:i + 1].dropna()
        assert (np.isnan(B.loc[d, "ws"]) if len(w) < 3 else B.loc[d, "ws"] == pytest.approx(w.mean()))


def test_real_boundary_and_coverage(real):
    fr, B5, B22 = real["fr"], real["B5"], real["B22"]
    assert fr["tp"].max() <= I.DEV_END and real["px"]["date"].max() <= I.DEV_END and real["cp"]["date"].max() <= I.DEV_END
    assert len(B5) == len(fr) == len(B22) and (B5["date"].to_numpy() == fr["date"].to_numpy()).all()
    nan = B5[list(F5.COLS5)].isna().mean()
    assert nan.max() < 0.05 and nan["rt"] == 0.0  # Д4: доли NaN → 0 малы и раскрыты в G_h5.md
    assert B22[list(F22.COLS22)].isna().mean().max() < 0.06


def test_real_xs_is_same_series_in_h5_and_h22(real):
    a = real["B5"]["xs"].to_numpy()
    b = real["B22"]["xs"].to_numpy()
    assert np.array_equal(a, b, equal_nan=True)  # x_s — один и тот же признак доли рыночной части (определение карточки h5, разд. 3)
