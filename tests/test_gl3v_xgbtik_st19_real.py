"""xgbtik st19 (круг 7, лист Л5): проверка на реальной матрице (только строки с датой цели ≤ 31.12.2021; без неё тест пропускается).

y_h строки t = RV дня t+h = y1 строки t+h−1 (по строкам бумаги); дата цели tp1 строки t+h−1 = tp_h строки t; средняя цель конечна и положительна там, где определены все h дней.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import consts, st19_target as T

pytestmark = pytest.mark.skipif(not consts.MATRIX.exists(), reason="нет матрицы (data/regen вне git)")


@pytest.fixture(scope="module")
def dev():
    p = pd.read_parquet(consts.MATRIX, columns=["ticker", "date", "y1", "y5", "y22", "tp1", "tp5", "tp22"])
    return p[p["date"] <= "2021-11-30"].sort_values(["ticker", "date"]).reset_index(drop=True)  # строки позже конца 2021 года не читаются; хвост ряда — с обрезанной целью


@pytest.mark.parametrize("h", [5, 22])
def test_y_h_is_rv_of_day_t_plus_h_and_dates_agree(dev, h):
    for t, g in dev.groupby("ticker"):
        g = g.reset_index(drop=True)
        ok = g[f"y{h}"].notna() & g["tp1"].shift(-(h - 1)).notna()
        assert ok.sum() > len(g) - 40, t
        assert np.allclose(g[f"y{h}"][ok], g["y1"].shift(-(h - 1))[ok]), t
        assert (g[f"tp{h}"][ok] == g["tp1"].shift(-(h - 1))[ok]).all(), t


@pytest.mark.parametrize("h", [5, 22])
def test_mean_target_is_finite_positive_and_equals_cumsum_formula(dev, h):
    for t in sorted(dev["ticker"].unique())[:6]:
        g = dev[dev["ticker"] == t].reset_index(drop=True)
        s = T.mean_target(dev, t, h)
        m = s.to_numpy()
        assert (m[np.isfinite(m)] > 0).all() and np.isfinite(m[: len(g) - 40]).all()  # внутри ряда все средние определены (до последних строк с обрезанной целью)
        i = len(g) // 2
        assert m[i] == pytest.approx(g["y1"].iloc[i:i + h].mean())  # окно строки i — y1 строк i…i+h−1 (RV дней i+1…i+h)
