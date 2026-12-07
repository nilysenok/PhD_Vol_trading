"""Дополнение к тестам st25 (замечания проверяющего К8-П1): две подложенные ошибки, которые прежние тесты не ловили.
(1) убрана охрана `check_panel` из `st25_ryad.load_panel`; (2) перепутан знак QLIKE в `st25_sverka.m17`. Код st25_* не менялся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import st25_ryad as R, st25_sverka as SV, st25_synt as S


def _fake_load(panel):
    return lambda *a, **k: panel.copy()


def guard_works(monkeypatch, bad_panel) -> bool:
    """True, если `load_panel` отказывает (ValueError) на испорченной панели."""
    monkeypatch.setattr(data, "load", _fake_load(bad_panel))
    try:
        R.load_panel()
    except ValueError:
        return True
    return False


def with_late_target() -> pd.DataFrame:
    p = S.synthetic_panel(tickers=("AAA", "BBB"), end="2025-12-30")
    i = p.index[(p["ticker"] == "AAA") & (p["date"] == pd.Timestamp("2025-12-30"))][0]
    p.loc[i, "tp22"] = pd.Timestamp("2026-03-10")  # цель закрыта после 03.02.2026 — отложенная выборка
    return p


def unsorted() -> pd.DataFrame:
    p = S.synthetic_panel(tickers=("AAA", "BBB"), end="2016-12-30")
    return p.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def test_load_panel_refuses_late_target_and_unsorted_panel(monkeypatch):
    assert guard_works(monkeypatch, with_late_target())
    assert guard_works(monkeypatch, unsorted())


def test_load_panel_cuts_dates_after_last_date_and_keeps_good_panel(monkeypatch):
    good = S.synthetic_panel(tickers=("AAA", "BBB"), end="2026-01-30")
    # цели строк января 2026 уходят после 03.02.2026? нет — но даты после 31.12.2025 должны быть срезаны до проверки
    monkeypatch.setattr(data, "load", _fake_load(good))
    out = R.load_panel()
    assert out["date"].max() <= pd.Timestamp("2025-12-31") and len(out) < len(good)


def test_mutant_check_panel_removed_from_load_panel_is_caught(monkeypatch):
    monkeypatch.setattr(R, "check_panel", lambda p: None)  # подложенная ошибка: охраны нет
    assert not guard_works(monkeypatch, with_late_target())  # тест «охрана работает» на ней падает бы
    assert not guard_works(monkeypatch, unsorted())
    with pytest.raises(AssertionError):
        test_load_panel_refuses_late_target_and_unsorted_panel(monkeypatch)


def check_m17(fn) -> None:
    """Известный ответ М17 чтения А: r = rv / f = 2 → 2 − ln 2 − 1; r = 0,5 → 0,5 + ln 2 − 1 (не симметрично); среднее по бумагам; rv ≤ 0 и годы вне 2017–2025 не входят."""
    d = pd.date_range("2018-01-01", periods=4)
    q2, q05 = 2 - np.log(2) - 1, 0.5 + np.log(2) - 1
    assert abs(fn(["A"] * 4, d, [2.0] * 4, [1.0] * 4) - q2) < 1e-12
    assert abs(fn(["A"] * 4, d, [0.5] * 4, [1.0] * 4) - q05) < 1e-12
    assert abs(fn(["A", "A", "B", "B"], d, [2.0, 2.0, 0.5, 0.5], [1.0] * 4) - (q2 + q05) / 2) < 1e-12
    assert abs(fn(["A"] * 3, d[:3], [2.0, 0.0, -1.0], [1.0] * 3) - q2) < 1e-12
    assert abs(fn(["A"] * 2, ["2018-03-01", "2026-03-01"], [2.0, 50.0], [1.0] * 2) - q2) < 1e-12
    assert fn(["A"] * 3, d[:3], [1.0] * 3, [1.0] * 3) == 0.0  # точный прогноз — потеря нуль


def test_m17_known_answer_and_sign_mutants_are_caught():
    check_m17(SV.m17)

    def sign_flipped(ticker, date, rv, f):
        return -SV.m17(ticker, date, rv, f)

    def plus_log(ticker, date, rv, f):  # r + ln r − 1
        d = pd.DataFrame({"t": ticker, "y": pd.to_datetime(date).year, "rv": np.asarray(rv, float), "f": np.asarray(f, float)})
        d = d[d["y"].between(2017, 2025) & (d["rv"] > 0)]
        r = d["rv"] / d["f"]
        return float((r + np.log(r) - 1).groupby(d["t"]).mean().mean())

    def inverted_ratio(ticker, date, rv, f):  # r = f / rv
        return SV.m17(ticker, date, f, rv)

    for bad in (sign_flipped, plus_log, inverted_ratio):
        with pytest.raises(AssertionError):
            check_m17(bad)
