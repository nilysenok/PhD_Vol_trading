"""ЗК-Л1: запрет поправки по выходным (`st42_vyhodnye`) — известный ответ на синтетике, мутант «день недели по дате цели вместо даты прогноза», боевые числа и сверки.

Синтетика: две бумаги A, B. Пятница 07.03.2025 (цель — суббота), суббота 08.03.2025 (A и B; цель — понедельник; дата есть в «календаре»), воскресенье 09.03.2025 (только A), понедельник 10.03.2025.
Известный ответ по дате прогноза: две даты — 08.03 (2 бумаги, «рабочая суббота (перенос)») и 09.03 (1 бумага, «торги выходного дня»); по дате цели (мутант) — иные даты (07.03 и 09.03/…)."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st37_dm as D, st42_run, st42_vyhodnye as V


def synth() -> pd.DataFrame:
    d = pd.to_datetime
    rows = [("A", "2025-03-07", "2025-03-08"), ("B", "2025-03-07", "2025-03-08"), ("A", "2025-03-08", "2025-03-10"), ("B", "2025-03-08", "2025-03-10"),
            ("A", "2025-03-09", "2025-03-11"), ("A", "2025-03-10", "2025-03-12"), ("B", "2025-03-10", "2025-03-12")]
    return pd.DataFrame({"ticker": [r[0] for r in rows], "date": d([r[1] for r in rows]), "tdate": d([r[2] for r in rows])})


CAL = {pd.Timestamp("2025-03-08")}


def test_known_answer_by_forecast_date():
    t = V.weekend_table(synth(), CAL)
    assert [(str(x.date()), n, p) for x, n, p in zip(t["data"], t["bumag"], t["pometka"])] == [("2025-03-08", 2, V.WORK_SAT), ("2025-03-09", 1, V.WEEKEND_TRADE)]
    assert list(t["den"]) == ["суббота", "воскресенье"]


def test_mutant_weekday_by_target_date_is_caught(monkeypatch):
    """Мутант «день недели по дате цели»: берутся даты цели (08.03 — суббота у пятничных строк), ответ иной."""
    monkeypatch.setattr(V, "KEY_COL", "tdate")
    t = V.weekend_table(synth(), CAL)
    assert [str(x.date()) for x in t["data"]] == ["2025-03-08"] and list(t["bumag"]) == [2]  # строки пятницы, а не субботы/воскресенья
    assert t["bumag"].sum() != 3


def test_by_year_and_lone_saturdays_known_answer():
    df, t = synth(), V.weekend_table(synth(), CAL)
    y = V.by_year(t, df).set_index("god").loc[2025]
    assert (y["strok_goda"], y["dat"], y["strok"], y["sb"], y["vs"], y["rab_sb"]) == (7, 2, 3, 1, 1, 1) and y["dolya_pct"] == pytest.approx(100 * 3 / 7)
    cal = {pd.Timestamp("2024-12-30")}
    tab = pd.DataFrame({"data": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-11-01"]), "den": ["суббота", "воскресенье", "суббота"]})
    assert V.lone_saturdays(tab, cal) == [pd.Timestamp("2025-11-01")]  # суббота с воскресной сессией (03.01 и 03.02) — не одиночная


@pytest.fixture(scope="module")
def res():
    return V.compute()


def test_real_numbers(res):
    t, y = res["table"], res["years"].set_index("god")
    assert (len(t), int(t["bumag"].sum()), int(y["strok_goda"].sum())) == (72, 1201, 39492)
    assert {k: (int(y.loc[k, "dat"]), int(y.loc[k, "strok"])) for k in y.index if y.loc[k, "dat"]} == {2018: (3, 51), 2021: (1, 17), 2024: (3, 51), 2025: (65, 1082)}
    assert (int((t["den"] == "суббота").sum()), int((t["den"] == "воскресенье").sum()), int((t["pometka"] == V.WORK_SAT).sum())) == (40, 32, 7)
    assert res["cal_match"] and int(y.loc[2025, "rab_sb"]) == 0 and [str(x.date()) for x in res["lone"]] == ["2025-11-01"]
    assert round(float(y.loc[2025, "dolya_pct"]), 1) == 20.1


def test_real_all_three_horizons_and_cells_agree(res):
    assert [(c["h"], c["repl"], c["cells"], c["dates"], c["n_rows"]) for c in res["checks"]] == [(1, 1201, 1201, 72, 39492), (5, 1201, 1201, 72, 39492), (22, 1201, 1201, 72, 39492)]
    assert all(0 < c["med_shift"] < c["max_shift"] < 0.05 for c in res["checks"])  # f задетых строк отличается от опоры только сдвигом формы


def test_real_check_refuses_when_a_date_is_missing(res):
    bad = res["table"].iloc[1:].reset_index(drop=True)
    with pytest.raises(D.Refusal):
        V.per_h_check(1, res["checks"][0]["stage"], bad)


def test_real_mutant_by_target_date_on_ryady(res, monkeypatch):
    r = V.ryady(22).rename(columns={"tp": "tdate"})  # на h1 цель выходной строки — соседний день, наборы дат-выходных совпадают; на h22 — нет
    right = V.weekend_table(r, V.calendar_days())
    monkeypatch.setattr(V, "KEY_COL", "tdate")
    mut = V.weekend_table(r, V.calendar_days())
    assert int(right["bumag"].sum()) == 1201 and list(right["data"]) == list(res["table"]["data"])
    assert list(mut["data"]) != list(right["data"])  # по дате цели другие даты (число строк на h1 может совпасть случайно)


def test_run_is_bitwise_reproducible_and_files_are_fresh():
    a, b = st42_run.build(), st42_run.build()
    assert a == b and set(a) == {f"{n}.{e}" for n in ("TRI_STROKI", "STROKI_SRAVNENIYA", "VYHODNYE") for e in ("md", "csv")}
    assert st42_run.check(a) == 0
