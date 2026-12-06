"""HARJ-OKNO2, окно оценки в месяцах на синтетике с известным ответом (панель `tests/s_harj_pod_kit`, движок клетки `harj_centr.ct_dvizhok`). (1) Число обучающих пар каждого из семи окон равно независимому подсчёту; 62 месяца ≠ 60
(разница — пары двух месяцев) и ≠ расширяющемуся. (2) Порог 100 пар допускает окна 12 и 18 месяцев, порог движка 250 — нет, порог возвращается всегда. (3) Расширяющееся окно — `okno_let = None`.
Мутанты: M1 окно считается от даты прогноза, а не от конца Y−2; M2 порог не снят / снят не до 100 / не возвращён; M3 62 месяца принято за 66."""
from __future__ import annotations

import dataclasses
import functools
from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_centr import ct_dvizhok as CD
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_okno import ok_spec as OS
from models_v2.gl3v.harj_okno2 import o2_raschet as RS, o2_spec as S
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P
from tests.s_harj_pod_kit import killed, n_expected, panel

H, LAM = 5, 0.625


@functools.lru_cache(maxsize=None)
def PAN(end="2019-12-31"):
    return panel(LAM, ("jump",), end=end)


def run(c, p, years):
    with mock.patch.object(P, "FULL_YEARS", years):
        return RS.forecast_full(p, c, H)


def check_pairs(c, p, years) -> None:
    """n_train каждой (бумага, якорь) равно независимому подсчёту `n_expected` (даты в [D − 1 год − окно, D − 1 год))."""
    fr = run(c, p, years)
    n = fr.drop_duplicates(["ticker", "anchor"]).set_index(["ticker", "anchor"])["n_train"]
    assert len(n) == 17 * len(years)
    for (t, a), v in n.items():
        assert v == n_expected(p, c, H, t, pd.Timestamp(a)), f"{c.id} {t} {a}: {v}"


def test_pairs_equal_independent_count_for_all_seven_windows():
    for wid in S.IDS:
        check_pairs(S.cell_of(wid), PAN(), (2018, 2019))


def test_expanding_is_none_and_months_are_months():
    assert S.cell_of(S.RAS).okno_let is None
    assert [round(12 * S.cell_of(w).okno_let) for w in S.IDS[:-1]] == [12, 18, 24, 36, 48, 62]


def test_62_months_differs_from_60_by_exactly_two_months_of_pairs():
    """Якорь 2021: окно 62 мес. начинается 01.11.2014, окно 60 — 01.01.2015; разница пар — строки бумаги с 01.11.2014 по 31.12.2014 (независимый подсчёт)."""
    p, c62 = PAN("2021-12-31"), S.cell_of(S.BASE)
    c60 = dataclasses.replace(c62, okno_mes=60)
    n62, n60 = (run(c, p, (2021,)).drop_duplicates("ticker").set_index("ticker")["n_train"] for c in (c62, c60))
    for t in n62.index:
        q = p[p["ticker"] == t].reset_index(drop=True)
        extra = int(((q["date"] >= "2014-11-01") & (q["date"] < "2015-01-01") & (np.arange(len(q)) >= 21) & q[f"y{H}"].notna()).sum())
        assert extra > 30 and n62[t] - n60[t] == extra, (t, n62[t], n60[t], extra)
    ras = run(S.cell_of(S.RAS), p, (2021,)).drop_duplicates("ticker").set_index("ticker")["n_train"]
    assert (ras > n62).all(), "расширяющееся не шире окна 62 месяца в 2021"


def test_m1_window_from_forecast_date_instead_of_end_of_y_minus_2_is_caught():
    real = E.bounds

    def from_forecast_date(c, d):
        lo, hi = real(c, d)
        return (None if lo is None else lo + pd.DateOffset(years=1)), hi

    with mock.patch.object(E, "bounds", from_forecast_date):
        assert killed(check_pairs, S.cell_of("O2.W24"), PAN(), (2018, 2019)), "мутант «окно от даты прогноза» не пойман"
    check_pairs(S.cell_of("O2.W24"), PAN(), (2018, 2019))


def check_threshold() -> None:
    """Окна 12 и 18 мес. на якоре 2016 (меньше 250, не меньше 100 пар) допускаются; порог движка возвращается."""
    old = P.N_MIN
    for wid in ("O2.W12", "O2.W18"):
        fr = run(S.cell_of(wid), PAN(), (2016,))
        assert 100 <= int(fr["n_train"].min()) < 250, (wid, int(fr["n_train"].min()))
    assert P.N_MIN == old, "порог движка не возвращён"


def test_threshold_100_admits_short_windows_and_engine_250_refuses():
    check_threshold()
    with mock.patch.object(P, "N_MIN", 250):  # движок без подмены (порог 250) окно 12 мес. на якоре 2016 отвергает
        try:
            CD.forecast(PAN(), S.cell_of("O2.W12"), H, "full", years=(2016,))
            raise AssertionError("порог 250 не отверг окно 12 месяцев")
        except D.Inadmissible:
            pass
    with mock.patch.object(P, "FULL_YEARS", (2015,)):  # якорь 2015: пар меньше 100 — отказ и порог возвращён
        try:
            RS.forecast_full(PAN(), S.cell_of("O2.W12"), H)
            raise AssertionError("отказа нет")
        except D.Inadmissible:
            pass
    assert P.N_MIN == 250


def test_m2_threshold_mutants_are_caught():
    with mock.patch.object(RS, "guarded", lambda fn, *a: fn(*a)):  # порог не снят
        assert killed(check_threshold), "мутант «порог 250 не снят» не пойман"
    with mock.patch.object(OS, "N_MIN_OKNO", 200):  # снижен не до 100: окна 12 и 18 месяцев (≈140 пар) отвергаются
        assert killed(check_threshold), "мутант «порог снижен не для всех окон» не пойман"

    def leaky(fn, *a):  # порог ставится и не возвращается
        P.N_MIN = 100
        return fn(*a)

    try:
        with mock.patch.object(RS, "guarded", leaky):
            assert killed(check_threshold), "мутант «порог не возвращён» не пойман"
    finally:
        P.N_MIN = 250
    check_threshold()
