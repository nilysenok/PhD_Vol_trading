"""Р5-C6H1, G2/G3: признаки N1 и G2 — известный ответ на ручных барах и на повторе с независимой формулой."""
import numpy as np
import pandas as pd
import pytest

from models_v2 import daily as DL
from models_v2.gl3v.t4c6 import h1_feat as FE
from models_v2.gl3v.t4c6.h1_syn import make_bars

A, B, C = 0.02, 0.003, 0.004  # разрыв, первый бар, второй бар (лог-доходности)


def const_bars(n, a_by_day=None):
    """n дней по 2 бара: open = prev·e^a, c1 = open·e^b, c2 = c1·e^c; индекс дней — будни с 2018-01-01."""
    days, rows, prev = pd.bdate_range("2018-01-01", periods=n), [], 100.0
    for k, d in enumerate(days):
        a = (a_by_day or {}).get(k, A)
        o = prev * np.exp(a)
        c1 = o * np.exp(B)
        c2 = c1 * np.exp(C)
        rows += [(d + pd.Timedelta(hours=10), o, o, o, c1), (d + pd.Timedelta(hours=10, minutes=10), c1, c1, c1, c2)]
        prev = c2
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close"]), days


def test_night_part_known_answer():
    allb, days = const_bars(3)
    t = FE.night_part(allb)
    r_first, rv = A + B, (A + B) ** 2 + C ** 2
    assert t["rv"].iloc[1] == pytest.approx(rv, rel=1e-12)
    assert t["n"].iloc[1] == pytest.approx(r_first ** 2 - B ** 2, rel=1e-9)
    assert t["i"].iloc[1] == pytest.approx(B ** 2 + C ** 2, rel=1e-9)
    assert t["ok"].tolist() == [False, True, True]  # у первого дня нет прошлого закрытия


def test_q_known_answer_day_with_bigger_gap_and_nbar_strictly_past():
    k = 100
    a2 = 0.05
    allb, days = const_bars(130, {k: a2})
    t = FE.n1_table(allb, pd.DatetimeIndex(days))
    nbar = (A + B) ** 2 - B ** 2
    assert t["nbar"].iloc[k] == pytest.approx(nbar, rel=1e-9)  # день k сам в среднее не входит
    assert t["q"].iloc[k - 1] == pytest.approx(0.0, abs=1e-9)
    rv = (a2 + B) ** 2 + C ** 2
    assert t["q"].iloc[k] == pytest.approx(np.log(rv) - np.log(B ** 2 + C ** 2 + nbar), rel=1e-9)
    nb_next = np.mean([nbar] * 99 + [(a2 + B) ** 2 - B ** 2])  # ночи сессий 1…k: у сессии 0 нет прошлого закрытия
    assert t["nbar"].iloc[k + 1] == pytest.approx(nb_next, rel=1e-9)  # а на следующий день — входит


def test_q_needs_60_prior_nights_else_nan():
    allb, days = const_bars(80)
    t = FE.n1_table(allb, pd.DatetimeIndex(days))
    assert t["q"].iloc[:61].isna().all() and t["q"].iloc[61:].notna().all()


def test_rr_and_xg_known_answer():
    d = pd.Timestamp("2018-03-01")
    main = pd.DataFrame({"begin": [d + pd.Timedelta(hours=10), d + pd.Timedelta(hours=10, minutes=10)],
                         "open": [100.0, 101.0], "high": [102.0, 103.0], "low": [99.0, 100.0], "close": [101.0, 102.0]})
    rr = (np.log(102 / 99) ** 2 + np.log(103 / 100) ** 2) / (4 * np.log(2))
    rvc = np.log(101 / 100) ** 2 + np.log(102 / 101) ** 2
    t = FE.g2_table(main, pd.DatetimeIndex([d]))
    assert t["rr"].iloc[0] == pytest.approx(rr, rel=1e-12) and t["rvc"].iloc[0] == pytest.approx(rvc, rel=1e-12)
    assert t["xG"].iloc[0] == pytest.approx(np.log(rr / rvc), rel=1e-12)


def test_rr_bad_bar_makes_day_nan():
    d = pd.Timestamp("2018-03-01")
    main = pd.DataFrame({"begin": [d + pd.Timedelta(hours=10), d + pd.Timedelta(hours=10, minutes=10)],
                         "open": [100.0, 101.0], "high": [102.0, 99.0], "low": [99.0, 100.0], "close": [101.0, 99.5]})  # H < L
    assert np.isnan(FE.rr_series(main).iloc[0])


def test_ticker_features_evening_bars_enter_rv_not_rr():
    allb = make_bars(120, seed=3, evening=True)
    f = FE.ticker_features(allb, "X")
    main = DL.main_session(allb).reset_index(drop=True)
    rr = FE.rr_series(main)
    day = f["date"].iloc[100]
    assert f["rr"].iloc[100] == pytest.approx(rr.loc[day], rel=1e-12)
    # RV_b считает вечерние бары, rvc — нет: RV_b > rvc в среднем
    assert (f["rv"] > f["rvc"]).mean() > 0.9
    assert f["xG"].notna().all() and f["ticker"].eq("X").all()


def test_session_days_drop_weekend_and_short_days():
    allb = make_bars(30, seed=1)
    main = DL.main_session(allb)
    short = main[~((main["begin"].dt.normalize() == main["begin"].dt.normalize().iloc[200]) & (main["begin"].dt.hour >= 14))]
    days = FE.session_days(short)
    assert len(days) == 29 and (days.dayofweek < 5).all()
