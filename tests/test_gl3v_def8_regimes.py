"""DEF8 п. 2 (Р6-DEF8, Р7-W8): RV рынка «последнего известного дня» в В9 берётся по предыдущей СЕССИИ календаря, а не по предыдущей дате ряда.

Известный ответ: в ряду нет сессии D4 (пропуск); на дате D5 предыдущая сессия D4 — её цели в ряду нет, RV известной сессии неизвестна (NaN), а не RV сессии D3.
Мутант «shift(1) по датам ряда» (прежний код) — красный; на реальном ряду h = 1 пропусков сессий нет, и числа В9 от правки не меняются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.tab3 import regimes

SESSIONS = pd.bdate_range("2020-01-06", periods=8)  # D0 … D7


def _keys(skip: int | None) -> pd.DataFrame:
    rows = [(d, t, 1.0 + i + (0.5 if t == "B" else 0.0)) for i, d in enumerate(SESSIONS) if i != skip for t in ("A", "B")]
    return pd.DataFrame(rows, columns=["date", "ticker", "rv"])


@pytest.fixture
def calendar(monkeypatch):
    monkeypatch.setattr(regimes, "session_calendar", lambda: np.array(SESSIONS.values), raising=False)


def test_known_answer_without_gap_is_previous_row_mean(calendar):
    t = regimes.labels_table(_keys(None)).set_index("date")["m"]
    assert np.isnan(t[SESSIONS[0]]) and t[SESSIONS[3]] == pytest.approx(1.0 + 2 + 0.25)  # среднее A, B даты D2: (3,0 + 3,5) / 2 = 3,25


def test_gap_session_gives_nan_not_rv_of_older_session(calendar):
    t = regimes.labels_table(_keys(4)).set_index("date")["m"]
    assert SESSIONS[4] not in t.index
    assert np.isnan(t[SESSIONS[5]]), "предыдущая сессия D4 в ряду отсутствует: RV известной сессии неизвестна, брать D3 нельзя"
    assert t[SESSIONS[6]] == pytest.approx(1.0 + 5 + 0.25)  # дальше — снова строка предыдущей сессии D5


def test_real_h1_series_has_no_skipped_session():
    """Реальный ряд h = 1 (общие ключи): шаг по календарю панели ровно 1 сессия, значит правка календаря числа В9 не меняет."""
    from models_v2.gl3v.tab3 import calc, snap as TS

    k = calc.per_h(TS.read(), 1)["keys"]
    cal = regimes.session_calendar()
    d = np.sort(k["date"].unique())
    pos = np.searchsorted(cal, d)
    assert (cal[pos] == d).all() and (np.diff(pos) == 1).all()
