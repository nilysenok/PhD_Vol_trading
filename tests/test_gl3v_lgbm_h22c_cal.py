"""Лист В5-H22C: календарь даты цели (H22-9) — известный ответ, PIT коэффициентов, версии календаря (known_from / known_to), мутанты:
«календарь без known_from» и «тип даты цели из фактической панели будущего вместо календаря, известного на d». Файлов не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22c import cal

SATS = ["2017-02-18", "2017-04-29", "2017-06-10", "2017-11-04", "2018-01-20"]  # рабочие субботы; последняя — в январе следующего года


def days_frame(sats=SATS) -> pd.DataFrame:
    d = pd.DatetimeIndex(sorted(set(pd.bdate_range("2017-01-02", "2018-12-31")) | {pd.Timestamp(x) for x in sats}))
    return pd.DataFrame({"date": d, "known_from": pd.to_datetime(d.year.astype(str) + "-01-01")})


def exp_frame(rows=()) -> pd.DataFrame:
    """rows: (date, known_from, known_to) — версии квартальных экспираций."""
    return pd.DataFrame(rows, columns=["date", "known_from", "known_to"]).astype({"date": "datetime64[ns]", "known_from": "datetime64[ns]", "known_to": "datetime64[ns]"})


def market_x(days: pd.DataFrame, sat_dev=-0.5) -> pd.DataFrame:
    """Рыночные даты (все дни торгов) и отклонение: суббота −0,5, остальные дни 0."""
    idx = pd.DatetimeIndex(days["date"])
    return pd.DataFrame({"dev": np.where(idx.dayofweek == 5, sat_dev, 0.0)}, index=idx)


def test_target_date_is_d_plus_22_sessions_of_visible_calendar_and_unknown_across_year_end():
    days = days_frame()
    mid, dec = pd.Timestamp("2017-06-14"), pd.Timestamp("2017-12-20")
    t = cal.target_dates(days, np.array([mid, dec], dtype="datetime64[ns]"))
    vis = days[days["known_from"] <= mid]["date"].reset_index(drop=True)
    assert t[0] == vis[int(vis[vis == mid].index[0]) + 22]
    assert pd.isna(t[1])  # 2018 на 20.12.2017 не виден: категория неизвестна, подстановки нет (Д4)


def test_saturday_target_is_sat_when_visible_and_unknown_before_year_start():
    days, exp = days_frame(), exp_frame()
    vis = days[days["known_from"] <= pd.Timestamp("2017-12-31")]  # рабочая суббота 2017-11-04 — день торгов года 2017
    i = int(vis.index[vis["date"] == pd.Timestamp("2017-11-04")][0])
    d_before = vis["date"].iloc[i - 22]
    cats = cal.target_cats(days, exp, np.array([d_before.to_datetime64()]))
    assert cats[0] == cal.SAT
    jan = pd.Timestamp("2018-01-20")  # суббота января 2018: d на 22 сессии раньше — в декабре 2017, год 2018 не виден
    full = days[days["date"] <= jan]["date"].reset_index(drop=True)
    d_dec = full[int(full[full == jan].index[0]) - 22]
    assert d_dec.year == 2017 and cal.target_cats(days, exp, np.array([d_dec.to_datetime64()]))[0] == -1


def test_coef_known_answer_sat_minus_overall_mean_and_zero_below_three_dates():
    days, exp = days_frame(), exp_frame()
    X = market_x(days)
    d = np.array([pd.Timestamp("2017-12-15").to_datetime64()])
    M = cal.coef_matrix(X, exp, d)
    past = X[X.index <= "2017-12-15"]["dev"]
    n_sat = int((past == -0.5).sum())
    assert n_sat >= 3 and abs(M[0, cal.SAT] - (-0.5 - past.mean())) < 1e-12  # суббота: среднее − общее среднее
    d2 = np.array([pd.Timestamp("2017-05-01").to_datetime64()])  # к маю прошло лишь две субботы (< 3) — коэффициент 0
    assert cal.coef_matrix(X, exp, d2)[0, cal.SAT] == 0.0


def test_coef_uses_only_dates_up_to_d_and_global_mean_mutant_is_caught():
    days, exp = days_frame(), exp_frame()
    X = market_x(days)
    d0 = pd.Timestamp("2017-12-15")
    dates = np.array([d0.to_datetime64()])
    base = cal.coef_matrix(X, exp, dates)
    X2 = X.copy()
    X2.loc[X2.index > d0, "dev"] += 3.0  # порча отклонений после d
    assert np.array_equal(cal.coef_matrix(X2, exp, dates), base)

    def glob(Xm):  # мутант: среднее по всей выборке (с будущим)
        m = Xm["dev"].to_numpy()
        return np.where(cal.category(Xm.index, exp["date"]) == cal.SAT, m, np.nan)[np.isfinite(np.where(cal.category(Xm.index, exp["date"]) == cal.SAT, m, np.nan))].mean() - m.mean()
    assert glob(X2) != glob(X)  # мутант по всей выборке чувствителен к будущему — тест различает
    print("MUTANT-CAUGHT: коэффициент по всей выборке")


def test_known_from_and_known_to_versions_of_expirations():
    e = exp_frame([("2017-03-16", "2017-01-01", None), ("2017-06-15", "2017-01-01", "2017-06-01"), ("2017-06-22", "2017-06-02", None)])
    assert list(cal.visible(e, pd.Timestamp("2017-05-20"))["date"]) == [pd.Timestamp("2017-03-16"), pd.Timestamp("2017-06-15")]
    assert list(cal.visible(e, pd.Timestamp("2017-06-10"))["date"]) == [pd.Timestamp("2017-03-16"), pd.Timestamp("2017-06-22")]  # перенос объявлен 02.06
    assert list(cal.visible(e, pd.Timestamp("2016-12-30"))["date"]) == []  # до known_from строка не видна
    idx = pd.DatetimeIndex(["2017-03-16", "2017-03-23", "2017-04-20", "2017-02-18"])  # квартальная; четверг не квартальной даты (март, дни 15–21? нет, 23); апрель 20; суббота
    got = cal.category(idx, pd.DatetimeIndex(["2017-03-16"]))
    assert list(got) == [cal.EXPQ, cal.CATS.index("wd3"), cal.EXPM, cal.SAT]


def test_mutant_calendar_without_known_from_is_caught(monkeypatch):
    days, exp = days_frame(), exp_frame()
    d = np.array([pd.Timestamp("2017-12-20").to_datetime64()])
    assert pd.isna(cal.target_dates(days, d)[0]) and cal.target_cats(days, exp, d)[0] == -1
    with monkeypatch.context() as m:
        m.setattr(cal, "visible", lambda frame, dd: frame)  # мутант: версии без known_from — виден весь календарь, включая будущий год
        assert pd.notna(cal.target_dates(days, d)[0]) and cal.target_cats(days, exp, d)[0] != -1
    print("MUTANT-CAUGHT: календарь без known_from")


def test_mutant_target_type_from_actual_panel_instead_of_known_calendar_is_caught():
    days, exp = days_frame(), exp_frame()
    X = market_x(days)
    full = days[days["date"] <= pd.Timestamp("2018-01-20")]["date"].reset_index(drop=True)
    d_dec = full[int(full[full == pd.Timestamp("2018-01-20")].index[0]) - 22]  # фактическая цель в панели — суббота 20.01.2018
    dates = np.array([d_dec.to_datetime64()])
    M = cal.coef_matrix(X, exp, dates)
    prod = cal.coef_by_date(M, cal.target_cats(days, exp, dates))
    panel_tcat = cal.category(pd.DatetimeIndex(["2018-01-20"]), exp["date"])  # мутант: категория из фактической даты цели панели
    mut = cal.coef_by_date(M, panel_tcat)
    assert prod[0] == 0.0 and mut[0] < -0.3  # календарь, известный на d, категории не знает; панель из будущего «знает»
    print("MUTANT-CAUGHT: тип даты цели из фактической панели")


def test_permutation_is_seed_zero_and_changes_categories():
    p = cal.permutation()
    assert sorted(p) == list(range(len(cal.CATS))) and np.array_equal(p, cal.permutation()) and not np.array_equal(p, np.arange(len(p)))
    M = np.arange(16, dtype=float).reshape(2, 8)
    t = np.array([cal.SAT, -1])
    assert np.array_equal(cal.coef_by_date(M, t, p), [M[0, p[cal.SAT]], 0.0])
