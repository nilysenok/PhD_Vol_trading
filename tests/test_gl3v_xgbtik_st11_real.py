"""xgbtik st11 (круг 4, Т16) на реальном снимке матрицы (нет файла — пропуск): сверка q0 с запаздывающим признаком, доля sn0, сдвиг rv_IMOEX, будущее не влияет.

Данные ≥ 2022 тест не читает для проверок признаков (срез ≤ 31.12.2021); прогнозы и потери дат после 2021 года не считаются: ячейка — прогнозный год 2018.
Сверка: rv_q дня t+1 = q0 дня t побитно (окно 66 дней, включая первые дни истории). Сдвиг: корреляция ln rv_IMOEX дня d с ln RV бумаг (среднее по бумагам) дней d+k, k = −2…+2 —
максимум на k = 0 (значение дня t, без запаздывания); для столбца `idx_IMOEX_rv_annualized_lag1` максимум на k = −1 (контроль: проверка различает запаздывающий столбец).
Будущее: подмена rv, rsv_neg, собственных признаков и rv_IMOEX со 2-го торгового дня прогнозного года не меняет ни модель (коэффициенты опоры, mu, s²-обуч, кривую валидации),
ни прогноз первого дня.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, grid
from models_v2.gl3v.xgbtik import st11_cell as C, st11_har as R
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5

pytestmark = pytest.mark.skipif(not consts.MATRIX.exists(), reason="нет снимка матрицы")
LAST_DEV = pd.Timestamp("2021-12-31")


@pytest.fixture(scope="module")
def dev() -> pd.DataFrame:
    p = pd.read_parquet(consts.MATRIX)
    return p[p["date"] <= LAST_DEV].copy()


def test_q0_equals_lagged_rv_q_of_snapshot_bitwise(dev):
    c = R.components(dev).join(dev[["ticker", "date", "rv_q"]]).sort_values(["ticker", "date"]).reset_index(drop=True)
    prev = c.groupby("ticker", sort=False)["q0"].shift(1)  # q0 дня t−1 против запаздывающего признака дня t
    ok = prev.notna() & c["rv_q"].notna()
    assert ok.sum() > 30000 and (~ok).sum() <= 2 * len(data.TICKERS)  # пропуски — только первая строка бумаги
    assert np.abs(prev[ok] - c.loc[ok, "rv_q"]).max() == 0.0


def test_sn0_share_in_unit_interval_same_day_and_no_fallback_rows(dev):
    c = R.components(dev)
    assert c["sn0"].between(0.0, 1.0).all() and np.isfinite(c["sn0"]).all()
    assert ((dev["rsv_pos"] + dev["rsv_neg"]) / dev["rv"] - 1).abs().max() < 1e-12  # полудисперсии и rv — одного дня
    assert (dev["rv"] > 0).all() and dev["rsv_neg"].notna().all()  # до 2021 включительно запасных значений 0,5 нет
    assert abs(c["sn0"].median() - 0.4934) < 0.01  # медиана по ≤ 2021 (журнал)


def mean_ln_rv_by_date(d: pd.DataFrame) -> pd.Series:
    return np.log(d["rv"].where(d["rv"] > 0)).groupby(d["date"]).mean()


@pytest.mark.parametrize("col,best", [("rv_IMOEX", 0), ("idx_IMOEX_rv_annualized_lag1", -1)])
def test_imoex_column_shift_maximum_on_day_t(dev, col, best):
    cs = mean_ln_rv_by_date(dev)
    x = dev.groupby("date")[col].first()
    lx = np.log(x.where(x > 0))
    corr = {k: lx.corr(cs.shift(-k)) for k in (-2, -1, 0, 1, 2)}  # ряд индекса на дне d против среднего ln RV бумаг на дне d+k (торговые дни)
    assert max(corr, key=corr.get) == best, corr
    dl, dc = lx.diff(), cs.diff()  # то же по приращениям: максимум приращений — на k = best
    inc = {k: dl.corr(dc.shift(-k)) for k in (-2, -1, 0, 1, 2)}
    assert max(inc, key=inc.get) == best, inc
    assert x.isna().mean() < 0.05 and (x.dropna() > 0).all()


def test_future_after_second_day_of_forecast_year_changes_neither_model_nor_first_forecast():
    panel = pd.read_parquet(consts.MATRIX)
    cols, g = data.feature_cols(), grid.read_setka(SETKA_T5)[:2]
    ticker, year = "SBER", 2018
    pert = panel.copy()
    d = pert.loc[pert["ticker"] == ticker, "date"]
    first = d[d >= pd.Timestamp(year, 1, 1)].min()
    after = pert["date"] > first  # со 2-го торгового дня прогнозного года; рынок (rv_IMOEX) подменён у всех строк этих дат
    cs = [c for c in consts.OWN_NAMES if c in pert.columns] + [R.MKT_COL]
    pert.loc[after, cs] = pert.loc[after, cs].to_numpy(dtype=float) * 3.0
    for stage in ("T16r_5", "T16q_5", "T16s_5"):
        outs, metas = [], []
        for p in (panel, pert):
            out, meta, _ = C.tune_cell(p, stage, ticker, 5, year, cols, g, 1, (20, 40))
            outs.append(out)
            metas.append(meta)
        a, b = outs
        assert a["date"].iloc[0] == first and (a["date"] == b["date"]).all()
        assert a["yhat"].iloc[0] == b["yhat"].iloc[0], stage
        assert not np.allclose(a["yhat"].iloc[1:], b["yhat"].iloc[1:])  # подмена видна в следующих днях: тест не пустой
        for k in ("har_final", "har_tune", "mu_final", "mu_tune", "s2_tr", "s2_val", "point", "n_estimators", "qlike_val"):
            assert metas[0][k] == metas[1][k], (stage, k)
