"""Лист В6-H22G: поведение календаря даты цели (H22-9) и режима всплеска (H22-8) на остановке торгов 28.02–23.03.2022 и в субботние сессии — ПО ДЕЙСТВУЮЩЕМУ коду `lgbm_h22c` (код не менялся).

Что закрепляется (синтетика; реальный календарь и панель 2022+ не читались):
1. t⁺ по календарю = d + 22 сессии календаря, видимого на d; сверки с панелью нет. Если календарь содержит плановые дни остановки, категория берётся по ПЛАНОВОЙ дате,
   поправка не обнуляется; если календарь остановку не содержит — t⁺ совпадает с панелью.
2. Поправка 0 — только когда t⁺ вне видимого календаря (год ещё не виден, календарь не достаёт до d + 22) или у категории < 3 прошлых дат.
3. Суббота / воскресенье — категория «sat»; субботняя сессия в календаре — обычная сессия (счёт по строкам), так же, как в панели.
4. Дата рынка с < 12 бумагами даёт x = NaN и выключает режим «затухание» на 66 дат вперёд; дата без единой строки (остановка) NaN не порождает — её в рыночном ряду нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import anchors, load
from models_v2.gl3v.lgbm_h22c import cal, market
from models_v2.gl3v.lgbm_h22g import frame
from models_v2.gl3v.lgbm_h22g import window as W

STOP = (pd.Timestamp("2022-02-28"), pd.Timestamp("2022-03-23"))


def days_frame(days) -> pd.DataFrame:
    d = pd.DataFrame({"date": pd.DatetimeIndex(days)})
    d["known_from"] = pd.to_datetime(d["date"].dt.year.astype(str) + "-01-01")
    return d


def exp_frame() -> pd.DataFrame:
    e = pd.DatetimeIndex(["2021-12-16", "2022-03-17", "2022-06-16"])
    return pd.DataFrame({"date": e, "known_from": pd.to_datetime(e.year.astype(str) + "-01-01"), "known_to": pd.NaT})


PLANNED = pd.bdate_range("2021-11-01", "2022-06-30")
ACTUAL = PLANNED[(PLANNED < STOP[0]) | (PLANNED > STOP[1])]
D_BEFORE_STOP = pd.Timestamp("2022-02-15")  # плановая d + 22 сессии = 2022-03-17 (квартальная экспирация, четверг)


def panel_tp(sessions, d):
    """t⁺ панели: d + 22 сессии бумаги (как `anchors.pairs_of`)."""
    i = int(np.searchsorted(sessions.to_numpy(), d.to_datetime64()))
    return sessions[i + 22]


def test_stop_calendar_with_planned_days_takes_category_of_planned_date_not_panel_date():
    t_cal = cal.target_dates(days_frame(PLANNED), np.array([D_BEFORE_STOP.to_datetime64()]))[0]
    t_panel = panel_tp(ACTUAL, D_BEFORE_STOP)
    assert t_cal == pd.Timestamp("2022-03-17") and t_panel != t_cal and t_panel > STOP[1]  # календарь и панель расходятся на длину остановки
    c = cal.target_cats(days_frame(PLANNED), exp_frame(), np.array([D_BEFORE_STOP.to_datetime64()]))[0]
    assert c == cal.EXPQ  # категория по плановой дате; поправка = коэффициент «квартальная экспирация», не 0
    M = np.zeros((1, len(cal.CATS)))
    M[0, cal.EXPQ] = 0.3
    assert cal.coef_by_date(M, np.array([c]))[0] == 0.3
    print("ОСТАНОВКА 2022: календарь с плановыми днями → категория плановой даты (exp q), t⁺ календаря ≠ t⁺ панели")


def test_stop_calendar_without_stopped_days_matches_panel_everywhere_it_is_known():
    dates = np.array([d.to_datetime64() for d in ACTUAL[:-30]])
    t_cal = cal.target_dates(days_frame(ACTUAL), dates)
    exp = pd.DatetimeIndex([panel_tp(ACTUAL, pd.Timestamp(d)) for d in dates])
    ok = np.asarray(t_cal.notna())
    assert ok.sum() > 100 and (t_cal[ok] == exp[ok]).all() and not ok.all()  # не все: в конце 2021 календарь 2022 не виден


def test_target_unknown_when_year_not_visible_or_calendar_too_short_and_coef_is_zero():
    days = days_frame(pd.bdate_range("2025-11-03", "2026-02-27"))  # календарь, как после предиката < 2026-03-02
    d = np.array([pd.Timestamp("2025-12-15").to_datetime64(), pd.Timestamp("2025-11-10").to_datetime64()])
    t = cal.target_dates(days, d)
    assert pd.isna(t[0])  # d + 22 сессии лежит в 2026 году: он ещё не виден на d → «неизвестна»
    assert pd.notna(t[1]) and t[1] <= pd.Timestamp("2025-12-31")
    cats = cal.target_cats(days, exp_frame(), d)
    M = np.full((2, len(cal.CATS)), 0.7)
    assert cats[0] == -1 and cal.coef_by_date(M, cats)[0] == 0.0 and cal.coef_by_date(M, cats)[1] == 0.7


def test_weekend_is_category_sat_and_saturday_session_counts_as_session_in_calendar_and_panel():
    sat = pd.Timestamp("2018-04-28")
    assert (cal.category(pd.DatetimeIndex([sat, sat + pd.Timedelta(days=1)]), []) == cal.SAT).all()
    base = pd.bdate_range("2018-03-01", "2018-06-29")
    days = pd.DatetimeIndex(sorted(set(base) | {sat}))
    d = days[int(np.searchsorted(days, sat)) - 22]
    t = cal.target_dates(days_frame(days), np.array([d.to_datetime64()]))[0]
    assert t == sat and cal.target_cats(days_frame(days), exp_frame(), np.array([d.to_datetime64()]))[0] == cal.SAT
    P = pd.DataFrame({"date": np.repeat(days, 2), "ticker": ["A", "B"] * len(days), "rv": 1.0})  # панель с субботней сессией
    pairs = anchors.pairs_of(P)
    assert (pairs[pairs["date"] == d]["tp"] == sat).all()  # t⁺ панели по строкам бумаги совпадает с календарём


def _panel(n=17, T=400, spike=150, drop=None, few=None):
    dates = pd.bdate_range("2019-01-01", periods=T)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.05, T)
    x[spike:spike + 40] += 1.6
    P = pd.DataFrame({"date": np.repeat(dates, n), "ticker": list(load.TICKERS)[:n] * T, "rv": np.exp(np.repeat(x, n) - 8 + rng.normal(0, 0.1, T * n))})
    if drop is not None:
        P = P[P["date"] != dates[drop]]
    if few is not None:
        P = P[~((P["date"] == dates[few]) & (P["ticker"].isin(list(load.TICKERS)[5:])))]
    return P, dates


def test_market_date_with_fewer_than_12_tickers_switches_regime_off_for_66_dates_but_absent_date_does_not():
    P0, dates = _panel()
    base = market.fade_mask(market.market(P0)).to_numpy()
    assert base[195:225].any()  # режим «затухание» в базе есть
    X1 = market.market(_panel(few=200)[0])
    assert np.isnan(X1.loc[dates[200], "x"]) and X1["n"].loc[dates[200]] == 5  # < 12 бумаг: рыночное среднее не определено (MINX)
    m1 = market.fade_mask(X1).to_numpy()
    assert not m1[200:266].any()  # NaN в s5 → mx66 = NaN: режим выключен на окно в 66 дат
    X2 = market.market(_panel(drop=200)[0])
    assert dates[200] not in X2.index and X2["x"].notna().all()  # остановка торгов без строк: NaN не порождается


def test_calendar_reader_cuts_rows_at_window_bound_while_reading(tmp_path):
    (tmp_path / "data/calendar").mkdir(parents=True)
    pd.DataFrame({"date": ["2021-12-30", "2021-12-31", "2022-01-03", "2026-03-02"]}).to_csv(tmp_path / W.CAL_DAYS, index=False)
    pd.DataFrame({"date": ["2021-12-16", "2022-03-17"], "event": "q", "known_from": ["2021-01-01", "2022-01-01"], "known_to": ["", ""]}).to_csv(tmp_path / W.CAL_EXPS, index=False)
    d, e = frame.read_calendar(tmp_path, W.DEV)
    assert list(d["date"].dt.strftime("%Y-%m-%d")) == ["2021-12-30", "2021-12-31"] and len(e) == 1 and e["known_to"].isna().all()
    d, e = frame.read_calendar(tmp_path, W.FULL)
    assert d["date"].max() == pd.Timestamp("2022-01-03") and len(e) == 2  # строка 2026-03-02 в таблицу не попала
