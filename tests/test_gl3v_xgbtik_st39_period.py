"""st39 (ИТ-Л3): М17 двух периодов на синтетике с известными ответами. 17 бумаг; у каждой строка 2019 года и две строки 2025 года с f = rv (потеря 0) и строка 2026 года с f = 2·rv (потеря L = r − ln r − 1 при r = 0,5).
«До 2025» = 0; «до 03.02.2026» = L / 4 (одна строка из четырёх); январь–февраль 2026 = L; тест 2019 = 0.
Мутанты (пойманы): «строка с датой цели после 03.02.2026 в расчёте»; «год по дате цели»; таблица шире 60 знаков отвергается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st26_metrika as MK, st39_md as M, st39_period as P

LOSS = 0.5 - np.log(0.5) - 1.0
TICK = [f"T{i:02d}" for i in range(17)]
RV = 1e-4


def frame(extra: list | None = None) -> pd.DataFrame:
    rows = []
    for t in TICK:
        rows += [(pd.Timestamp("2019-06-03"), t, RV, RV, pd.Timestamp("2019-06-04")), (pd.Timestamp("2025-12-29"), t, RV, RV, pd.Timestamp("2025-12-30")),
                 (pd.Timestamp("2025-12-30"), t, RV, RV, pd.Timestamp("2026-01-05")), (pd.Timestamp("2026-01-12"), t, RV, 2 * RV, pd.Timestamp("2026-01-13"))]
    return pd.DataFrame(rows + (extra or []), columns=["date", "ticker", "rv", "f", "tdate"])


def late_rows() -> list:
    return [(pd.Timestamp("2026-01-30"), t, RV, 1e-2 * RV, pd.Timestamp("2026-02-10")) for t in TICK]  # цель после 03.02.2026, огромная потеря


def test_known_answers_two_periods():
    n = P.numbers(frame())
    assert n["full_p1"] == pytest.approx(0.0, abs=1e-15) and n["t19"] == pytest.approx(0.0, abs=1e-15)
    assert n["full_p2"] == pytest.approx(LOSS / 4, rel=1e-12)
    assert n["jan_feb"] == pytest.approx(LOSS, rel=1e-12)
    assert (n["n_p1"], n["n_p2"], n["n_jan"]) == (51, 68, 17)


def test_mutant_row_with_target_after_limit_is_caught(monkeypatch):
    ok = P.numbers(frame(late_rows()))
    assert ok == P.numbers(frame())  # строки с целью после 03.02.2026 в расчёт не входят: все числа и счёт прежние
    monkeypatch.setattr(P, "select_period", lambda fr, limit=P.LIMIT: MK.select(fr, "A"))  # мутант: отсечки по дате цели нет
    mut = P.numbers(frame(late_rows()))
    assert mut["n_p2"] == 85 and mut["full_p2"] > 10 * LOSS  # мутант виден: строк больше, потеря на порядок выше


def test_mutant_year_by_target_date_is_caught(monkeypatch):
    assert P.numbers(frame())["n_p1"] == 51  # строка 30.12.2025 с целью 05.01.2026 — год даты прогноза 2025
    monkeypatch.setattr(MK, "year_of", lambda fr: fr["tdate"].dt.year)
    assert P.numbers(frame())["n_p1"] == 34  # мутант: год по дате цели — строка 30.12.2025 ушла в 2026


def test_status_and_deviation():
    assert P.status(0.390, 0.390) == "взята" and P.status(0.3901, 0.390) == "не взята"
    assert P.deviation(0.99, 1.0) == pytest.approx(-1.0)


def test_table_width_refused():
    ok = M.table(["a", "b"], [["1", "2"]])
    assert max(len(x) for x in ok.splitlines()) <= M.WIDTH
    with pytest.raises(ValueError, match="шире"):
        M.table(["колонка"] * 6, [["x" * 8] * 6])


def test_goals_cover_eight_numbers_and_k14_six():
    assert len(P.GOALS) == 8 and sorted(g[0] for g in P.GOALS if g[0].endswith("full+")) == ["h22 full+", "h5 full+"]
    assert len(P.K14_GOALS) == 6
