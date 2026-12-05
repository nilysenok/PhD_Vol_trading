"""xgbtik st12 (круг 5, Т17) на реальном снимке матрицы (нет файла — пропуск): сдвиг объёма, d1 / d2, квантили v0, пол, будущее не влияет.

Данные ≥ 2022 тест не читает для проверок признаков (срез ≤ 31.12.2021); прогнозы и потери дат после 2021 года не считаются: ячейка — прогнозный год 2018.
Сдвиг: корреляция ln volume дня d с ln rv дня d+k, k = −2…+2 (средняя по бумагам; по уровням и по приращениям) — максимум на k = 0 (объём дня t относится к тому же дню, что rv);
контроль: у запаздывающего `rv_d` (RV дня t−1) максимум на k = +1. Сверка: d1(t) = `rv_d`(t) побитно. Будущее: подмена rv, rsv_neg, volume и собственных признаков со 2-го
торгового дня прогнозного года не меняет ни модель (коэффициенты опоры, пол, s²-обуч, кривую валидации), ни прогноз первого дня — для l, p, o.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, grid
from models_v2.gl3v.xgbtik import st12_cell as C, st12_har as R
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5

pytestmark = pytest.mark.skipif(not consts.MATRIX.exists(), reason="нет снимка матрицы")
LAST_DEV = pd.Timestamp("2021-12-31")


@pytest.fixture(scope="module")
def dev() -> pd.DataFrame:
    p = pd.read_parquet(consts.MATRIX)
    return p[p["date"] <= LAST_DEV].sort_values(["ticker", "date"]).reset_index(drop=True)


def mean_corr(dev, x, y, k, diff=False):
    out = []
    for _, d in dev.assign(x=x, y=y).groupby("ticker", sort=False):
        a, b = (d["x"].diff(), d["y"].diff()) if diff else (d["x"], d["y"])
        out.append(a.corr(b.shift(-k)))
    return float(np.mean(out))


@pytest.mark.parametrize("diff", [False, True])
def test_volume_shift_maximum_on_day_t_and_lagged_control_on_plus_one(dev, diff):
    lv, lr = np.log(dev["volume"].where(dev["volume"] > 0)), np.log(dev["rv"].where(dev["rv"] > 0))
    c = {k: mean_corr(dev, lv, lr, k, diff) for k in (-2, -1, 0, 1, 2)}
    assert max(c, key=c.get) == 0, c  # объём дня t — того же дня, что rv
    lag = np.log(dev["rv_d"].where(dev["rv_d"] > 0))  # контроль: запаздывающий столбец (RV дня t−1) даёт максимум на k = +1
    cl = {k: mean_corr(dev, lv, lag, k, diff) for k in (-2, -1, 0, 1, 2)}
    assert max(cl, key=cl.get) == 1, cl


def test_d1_equals_lagged_rv_d_of_snapshot_bitwise_and_v0_quantiles(dev):
    c = R.components(dev)
    ok = c["d1"].notna() & dev["rv_d"].notna()
    assert ok.sum() > 32000 and np.abs(c.loc[ok, "d1"] - dev.loc[ok, "rv_d"]).max() == 0.0  # d1(t) = RV дня t−1 = rv_d(t)
    assert c["d1"].isna().sum() == len(data.TICKERS) and c["d2"].isna().sum() == 2 * len(data.TICKERS)  # пропуски — только начало истории бумаги
    assert np.isfinite(c["v0"]).all() and abs(c["v0"].median() + 0.12) < 0.03 and c["v0"].quantile(0.99) < 1.5 and c["v0"].quantile(0.01) > -2.0  # журнал: медиана −0,124, q99 1,26, q01 −1,71
    assert (c["v0"] == 0).mean() < 0.001  # нули — только первый день бумаги (окно из одного дня)


def test_floor_is_positive_percentile_of_training_rows_two_tickers(dev):
    for t in ("SBER", "LSRG"):
        df, _, _, m = C._prep(dev, t, 1, 2019)
        for mask in ("tune_train", "final_train"):
            d = df[m[mask]]
            f = R.floor_of(d, "p")
            assert 0 < f < d["d0"].median() / 2 and abs((d["d0"] < f).mean() - 0.01) < 0.002
        assert R.floor_of(df[m["tune_train"]], "p") != R.floor_of(df[m["final_train"]], "p")  # у настройки и итога строки обучения разные


@pytest.mark.parametrize("var", R.VARS)
def test_future_after_second_day_of_forecast_year_changes_neither_model_nor_first_forecast(var):
    panel = pd.read_parquet(consts.MATRIX)
    cols, g = data.feature_cols(), grid.read_setka(SETKA_T5)[:2]
    ticker, year = "SBER", 2018
    pert = panel.copy()
    d = pert.loc[pert["ticker"] == ticker, "date"]
    first = d[d >= pd.Timestamp(year, 1, 1)].min()
    after = pert["date"] > first  # со 2-го торгового дня прогнозного года
    cs = [c for c in consts.OWN_NAMES if c in pert.columns]  # rv, rsv_neg, volume и прочие собственные
    pert.loc[after, cs] = pert.loc[after, cs].to_numpy(dtype=float) * 3.0
    stage = f"T17{var}_5"
    outs, metas = [], []
    for p in (panel, pert):
        out, meta, _ = C.tune_cell(p, stage, ticker, 5, year, cols, g, 1, (20, 40))
        outs.append(out)
        metas.append(meta)
    a, b = outs
    assert a["date"].iloc[0] == first and (a["date"] == b["date"]).all()
    assert a["yhat"].iloc[0] == b["yhat"].iloc[0], stage
    assert not np.allclose(a["yhat"].iloc[1:], b["yhat"].iloc[1:])  # подмена видна в следующих днях: тест не пустой
    for k in ("har_final", "har_tune", "floor_final", "floor_tune", "s2_tr", "s2_val", "point", "n_estimators", "qlike_val"):
        assert metas[0][k] == metas[1][k], (stage, k)
