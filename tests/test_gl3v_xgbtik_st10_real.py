"""xgbtik st10 (круг 3, Т15) на реальном снимке матрицы (нет файла — пропуск): сверка компонент с запаздывающими признаками, доля скачка, будущее не влияет.

Сверка: rv_d дня t+1 = d0 дня t, rv_w дня t+1 = w0 дня t, rv_m дня t+1 = m0 дня t (побитно, включая первые дни истории, где окно неполное).
Будущее: подмена rv, jump и собственных признаков со 2-го торгового дня прогнозного года не меняет ни модель (коэффициенты опоры, s²-обуч, кривую валидации),
ни прогноз первого дня. Прогнозы и потери дат после 2021 года тест не считает: ячейка — прогнозный год 2018.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, grid
from models_v2.gl3v.xgbtik import st10_cell as C, st10_har as R
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5

pytestmark = pytest.mark.skipif(not consts.MATRIX.exists(), reason="нет снимка матрицы")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_parquet(consts.MATRIX)


def test_components_equal_lagged_features_of_snapshot_bitwise(panel):
    c = R.components(panel).join(panel[["ticker", "date", "rv_d", "rv_w", "rv_m"]])
    c = c.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = c.groupby("ticker", sort=False)
    n = 0
    for comp, lag in (("d0", "rv_d"), ("w0", "rv_w"), ("m0", "rv_m")):
        prev = g[comp].shift(1)  # компонента дня t−1 против запаздывающего признака дня t
        ok = prev.notna() & c[lag].notna()
        assert ok.sum() > 50000 and (~ok).sum() <= 2 * len(data.TICKERS)  # пропуски — только первая строка бумаги
        assert np.abs(prev[ok] - c.loc[ok, lag]).max() <= 1e-12, comp
        n += int(ok.sum())
    assert n > 150000


def test_j0_share_in_unit_interval_and_same_day_as_rv(panel):
    j0 = R.components(panel)["j0"]
    assert j0.between(0.0, 1.0 + 1e-12).all() and np.isfinite(j0).all()  # jump дня t не больше rv дня t
    assert (panel["jump"] <= panel["rv"] * (1 + 1e-9)).all()
    z = panel.loc[panel["rv"] <= 0]
    assert (j0[z.index] == 0).all()


def test_future_after_second_day_of_forecast_year_changes_neither_model_nor_first_forecast(panel):
    cols, g = data.feature_cols(), grid.read_setka(SETKA_T5)[:2]
    ticker, year = "SBER", 2018
    pert = panel.copy()
    d = pert.loc[pert["ticker"] == ticker, "date"]
    first = d[d >= pd.Timestamp(year, 1, 1)].min()
    after = (pert["ticker"] == ticker) & (pert["date"] > first)  # со 2-го торгового дня прогнозного года
    cs = [c for c in consts.OWN_NAMES if c in pert.columns]
    pert.loc[after, cs] = pert.loc[after, cs].to_numpy(dtype=float) * 3.0
    outs, metas = [], []
    for p in (panel, pert):
        out, meta, _ = C.tune_cell(p, "T15j_5", ticker, 5, year, cols, g, 1, (20, 40))
        outs.append(out)
        metas.append(meta)
    a, b = outs
    assert a["date"].iloc[0] == first and (a["date"] == b["date"]).all()
    assert a["yhat"].iloc[0] == b["yhat"].iloc[0]
    assert not np.allclose(a["yhat"].iloc[1:], b["yhat"].iloc[1:])  # подмена видна в следующих днях: тест не пустой
    for k in ("har_final", "har_tune", "s2_tr", "s2_val", "point", "n_estimators", "qlike_val"):
        assert metas[0][k] == metas[1][k], k
