"""xgbtik st19 (круг 7, лист Л5): цель Т20ц — среднее RV дней t+1…t+h своей бумаги, средний остаток поправки. Известный ответ — явные циклы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import consts, st19_target as T


def tiny(n=12, nan_at=None, tickers=("AAA", "BBB")):
    """Панель: RV дня i+1 бумаги = y1 строки i; y1 бумаги AAA — 1, 2, 3, …; BBB — 10·(1, 2, 3, …). Строки вперемешку по бумагам."""
    parts = []
    for k, t in enumerate(tickers):
        dates = pd.bdate_range("2018-01-01", periods=n)
        y1 = (np.arange(n) + 1.0) * (10.0 ** k)
        y1[-1] = np.nan
        if nan_at is not None and t == "AAA":
            y1[nan_at] = np.nan
        d = pd.DataFrame({"date": dates, "ticker": t, "y1": y1, "tp1": pd.Series(dates).shift(-1)})
        for h in (5, 22):
            d[f"tp{h}"] = pd.Series(dates).shift(-h)
        parts.append(d)
    return pd.concat(parts).sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def test_forward_mean_known_answer():
    out = T.forward_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
    np.testing.assert_allclose(out[:3], [2.0, 3.0, 4.0])
    assert np.isnan(out[3:]).all()  # окно не уложилось
    assert np.isnan(T.forward_mean(np.array([1.0, 2.0]), 5)).all()  # ряд короче окна — всё NaN, без ошибки
    assert np.isnan(T.forward_mean(np.array([1.0, np.nan, 3.0, 4.0]), 2)[:2]).all()  # пропуск в окне — NaN


def test_mean_target_is_mean_of_days_t_plus_1_to_t_plus_h_by_ticker():
    p = tiny()
    s = T.mean_target(p, "AAA", 5)
    # строка t=0: дни 1…5 = y1 строк 0…4 = 1…5 → 3
    assert s.iloc[0] == 3.0 and s.iloc[1] == 4.0 and s.iloc[6] == 9.0  # t=6: y1 строк 6…10 = 7…11
    assert s.iloc[7:].isna().all()  # t+h за концом (строка 11 — последняя, y1 = NaN)
    assert T.mean_target(p, "BBB", 5).iloc[0] == 30.0  # своя бумага: бумаги не смешиваются
    assert len(s) == 12 and list(s.index[:2]) == list(pd.bdate_range("2018-01-01", periods=2))


def test_mean_target_missing_day_makes_row_without_target_not_a_fill():
    s = T.mean_target(tiny(nan_at=4), "AAA", 5)
    assert s.iloc[0] != s.iloc[0] and s.iloc[4] != s.iloc[4]  # строки 0…4 содержат день с пропуском в окне → NaN (не подстановка)
    assert s.iloc[5] == pytest.approx(np.mean([6, 7, 8, 9, 10]))  # дальше окно чистое


def test_mean_target_future_after_t_plus_h_not_used():
    """Будущее не влияет: замена y1 строк позже t+h−1 не меняет цель строки t."""
    p = tiny()
    base = T.mean_target(p, "AAA", 5)
    q = p.copy()
    late = (q["ticker"] == "AAA") & (q["date"] >= pd.Timestamp("2018-01-08"))  # строки 5+ (строка 5 — 08.01)
    q.loc[late, "y1"] = q.loc[late, "y1"] * 100.0 + 7.0
    got = T.mean_target(q, "AAA", 5)
    assert got.iloc[0] == base.iloc[0]  # окно строки 0 — строки 0…4
    assert got.iloc[1] != base.iloc[1]  # окно строки 1 включает строку 5 — тест не пуст


def test_mean_target_gap_in_dates_is_error():
    p = tiny()
    p.loc[(p["ticker"] == "AAA") & (p["date"] == pd.Timestamp("2018-01-05")), "tp1"] += pd.Timedelta(days=30)  # tp1 не согласован с tp5
    with pytest.raises(ValueError):
        T.mean_target(p, "AAA", 5)


def test_log_target_is_log_of_mean_plus_eps_and_nan_without_mean():
    p = tiny()
    df = p[p["ticker"] == "AAA"].reset_index(drop=True)
    lt = T.log_target(df, p, "AAA", 5)
    assert lt[0] == pytest.approx(np.log(3.0 + consts.EPS)) and np.isnan(lt[8:]).all()


def test_mean_residual_uses_day_target_and_skips_nonpositive_rv():
    rv = np.array([1.0, 2.0, 0.0, 4.0])
    y = np.log(rv + consts.EPS)
    yhat = np.array([0.0, 0.0, 100.0, 0.0])  # строка с rv = 0 не входит (как в cell._var)
    assert T.mean_residual(rv, y, yhat) == pytest.approx(np.mean([np.log(1.0), np.log(2.0), np.log(4.0)]))
    assert T.mean_residual(np.zeros(3), np.zeros(3), np.zeros(3)) == 0.0  # пусто — 0 (без деления на ноль)
    assert T.mean_residual(rv, y, y) == pytest.approx(0.0)  # прогноз = цель — остаток нулевой; знак: y − ŷ
    assert T.mean_residual(rv, y, y - 0.5) == pytest.approx(0.5)
