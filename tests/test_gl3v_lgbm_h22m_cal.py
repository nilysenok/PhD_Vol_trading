"""Лист В10-KALK: календарь «как известно на день d» (`lgbm_h22m.pitcal`) — синтетика в памяти и проверка реальных файлов копии (без данных panel / data-root).

Мутанты: «решение об остановке известно заранее», «выходные сессии 2025 известны с 1 января», «known_to игнорируется»; ловятся тем же утверждением, которое проходит на настоящем коде.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22c import cal
from models_v2.gl3v.lgbm_h22m import pitcal as P
from models_v2.gl3v.lgbm_h22m import window as W

T = pd.Timestamp


def facts_of(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "trading", "type", "known_from", "source", "note"]).astype({"date": "datetime64[ns]", "known_from": "datetime64[ns]"})


def days_of(v: pd.DataFrame) -> pd.DataFrame:
    """Торговые версии, как их читает `frame.read_pit`."""
    return v[v["trading"].astype(bool)][["date", "known_from", "known_to"]].sort_values(["date", "known_from"]).reset_index(drop=True)


def tplus(days: pd.DataFrame, d: str):
    return cal.target_dates(days, np.array([T(d).to_datetime64()], "datetime64[ns]"))[0]


STOP = facts_of([(T("2022-03-01"), False, "остановка", T("2022-02-28"), "т", ""), (T("2022-03-02"), False, "остановка", T("2022-03-02"), "т", ""),
                 (T("2022-03-03"), False, "остановка", T("2022-03-02"), "т", ""), (T("2022-03-04"), False, "остановка", T("2022-03-04"), "т", "")])
FILE_2022 = pd.bdate_range("2021-12-01", "2022-06-30").difference(pd.DatetimeIndex(STOP["date"]))  # файл проекта: дни остановки исключены задним числом


def check_stop(v: pd.DataFrame) -> None:
    days = days_of(v)
    assert tplus(days, "2022-02-25") == T(np.busday_offset("2022-02-25", 22))  # дни остановки на 25.02 ещё торговые (план «будни»)
    assert tplus(days, "2022-03-07") == T(np.busday_offset("2022-03-07", 22))  # на 07.03 решения известны, но дней остановки впереди нет


def test_stop_days_unknown_before_decision_and_mutant_known_in_advance_is_caught(monkeypatch):
    v, _, _ = P.build(FILE_2022, STOP)
    check_stop(v)
    assert tplus(days_of(v), "2022-03-03") is pd.NaT  # после решения 02.03 день 03.03 — не сессия календаря: даты цели нет
    with monkeypatch.context() as m:  # мутант: решение об остановке известно с начала года
        m.setattr(P, "known_from_of", lambda row, pub: pd.Timestamp("2022-01-01"))
        v2, _, _ = P.build(FILE_2022, STOP)
        with pytest.raises(AssertionError):
            check_stop(v2)
    print("MUTANT-CAUGHT: решение об остановке известно заранее")


WEEKEND = facts_of([(T("2025-01-01"), False, "праздник", T("2024-10-02"), "т", ""), (T("2025-03-01"), True, "выходная_сессия", T("2025-02-24"), "т", ""),
                    (T("2025-03-02"), True, "выходная_сессия", T("2025-02-24"), "т", "")])
FILE_2024 = pd.bdate_range("2024-06-03", "2024-12-30")


def sessions(d: str) -> list:
    """Независимо: сессии, видимые на d — будни без 01.01.2025 плюс выходные сессии, если d ≥ 24.02.2025."""
    s = set(pd.bdate_range("2025-01-02", "2025-04-30"))
    if T(d) >= T("2025-02-24"):
        s |= {T("2025-03-01"), T("2025-03-02")}
    return sorted(s)


def check_weekend(v: pd.DataFrame) -> None:
    days = days_of(v)
    for d in ("2025-02-10", "2025-02-26"):
        s = sessions(d)
        assert tplus(days, d) == s[s.index(T(d)) + 22], d


def test_weekend_sessions_2025_unknown_before_announcement_and_mutant_from_jan1_is_caught(monkeypatch):
    v, _, _ = P.build(FILE_2024, WEEKEND)
    check_weekend(v)
    with monkeypatch.context() as m:  # мутант: выходные сессии известны с 1 января
        m.setattr(P, "known_from_of", lambda row, pub: pd.Timestamp("2025-01-01") if row.type == "выходная_сессия" else row.known_from)
        v2, _, _ = P.build(FILE_2024, WEEKEND)
        with pytest.raises(AssertionError):
            check_weekend(v2)
    print("MUTANT-CAUGHT: выходные сессии 2025 известны с 1 января")


def test_weekend_session_is_not_a_target_of_year_not_published():
    days = days_of(P.build(FILE_2024, WEEKEND)[0])
    assert tplus(days, "2025-02-26") != tplus(days_of(P.build(FILE_2024, WEEKEND.iloc[:1])[0]), "2025-02-26")  # выходные сессии сдвигают дату цели


PLAN = facts_of([(T("2022-03-05"), True, "будний", T("2021-12-29"), "т", "план"), (T("2022-03-05"), False, "остановка", T("2022-03-04"), "т", "отмена")])


def test_known_to_closes_plan_version_and_mutant_ignoring_known_to_is_caught():
    v, _, _ = P.build(pd.bdate_range("2021-12-01", "2022-06-30"), PLAN)
    days = days_of(v)
    vis = lambda d: pd.Timestamp("2022-03-05") in set(cal.visible(days, T(d))["date"])  # noqa: E731
    assert vis("2022-03-03") and not vis("2022-03-04") and not vis("2021-12-28") and vis("2021-12-29")
    mutant = days.drop(columns="known_to")  # мутант: known_to игнорируется — отменённый день остаётся видимым
    assert pd.Timestamp("2022-03-05") in set(cal.visible(mutant, T("2022-03-10"))["date"]), "MUTANT-CAUGHT: known_to игнорируется"
    assert not vis("2022-03-10")
    print("MUTANT-CAUGHT: known_to игнорируется")


def test_publication_year_without_facts_is_jan1_year_with_earlier_facts_uses_them_later_facts_ignored():
    f = facts_of([(T("2018-04-28"), True, "будний", T("2017-12-22"), "т", ""), (T("2020-03-30"), True, "будний", T("2020-03-25"), "т", "")])
    assert P.publication(f, 2019) == T("2019-01-01")  # нет фактов: прежнее правило проекта
    assert P.publication(f, 2018) == T("2017-12-22")  # расписание года опубликовано раньше 1 января
    assert P.publication(f, 2020) == T("2020-01-01")  # факт позже 1 января публикацию года не сдвигает


def test_year_with_publication_date_is_visible_from_it_year_without_is_not_visible_before_jan1():
    f = facts_of([(T("2018-04-28"), True, "будний", T("2017-12-22"), "т", "")])
    fd = pd.bdate_range("2017-06-01", "2019-12-31")
    days = days_of(P.build(fd, f)[0])
    assert tplus(days, "2017-12-22") == T(np.busday_offset("2017-12-22", 22))  # 2018 виден с 22.12.2017
    assert tplus(days, "2018-12-17") is pd.NaT  # 2019 до 1 января не виден — даты нет (прежнее поведение там, где расписание не опубликовано)
    assert tplus(days, "2017-12-21") is pd.NaT


def test_default_as_panel_adds_version_known_from_the_date_itself_only():
    fd = pd.bdate_range("2024-01-01", "2024-12-30")
    extra, missing = T("2024-06-15"), T("2024-07-10")  # суббота есть в панели, а в календаре нет; будний есть в календаре, а в панели нет
    panel = pd.DatetimeIndex(sorted((set(fd) - {missing}) | {extra}))
    v, only_cal, only_pan = P.build(fd, facts_of([]), panel)
    assert only_cal == [missing] and only_pan == [extra]
    vr = v[v["date"].isin([extra, missing])]
    assert set(vr[vr["trading"].astype(bool)]["known_from"]) == {extra, T("2024-01-01")}  # «заранее неизвестно»: известность — сама дата
    days = days_of(v)
    assert extra not in set(cal.visible(days, T("2024-06-14"))["date"]) and extra in set(cal.visible(days, extra)["date"])
    assert missing in set(cal.visible(days, T("2024-07-09"))["date"]) and missing not in set(cal.visible(days, missing)["date"])
    assert P.vs_panel(v, panel) == ([], [])  # после умолчания расхождений нет


def test_read_facts_drops_rows_after_calendar_end_and_sorts(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("date,торговый_да_нет,тип,known_from,источник,примечание\n2026-03-02,да,будний,2025-01-01,x,y\n2025-01-02,нет,праздник,2024-10-02,x,y\n2025-01-01,нет,праздник,2024-10-02,x,y\n", encoding="utf-8")
    f = P.read_facts(p)
    assert list(f["date"]) == [T("2025-01-01"), T("2025-01-02")] and not f["trading"].any()


def test_real_facts_and_pinned_calendar_file_states():
    f = P.read_facts()
    assert f["date"].max() <= W.CAL_END and (f["date"] >= T("2018-01-01")).all()
    assert hashlib.sha256(W.CAL_PIT.read_bytes()).hexdigest() == W.CAL_PIT_SHA  # файл календаря — тот, что записан в коде
    v = pd.read_csv(W.CAL_PIT, parse_dates=["date", "known_from", "known_to"])
    days = v[v["trading"] == 1]
    vis = lambda x, d: x in set(cal.visible(days, T(d))["date"])  # noqa: E731
    assert vis(T("2022-03-21"), "2022-03-10") and not vis(T("2022-03-21"), "2022-03-18")  # дефект старого файла: 21–23.03.2022 торговыми после решения
    assert vis(T("2022-03-05"), "2022-03-03") and not vis(T("2022-03-05"), "2022-03-04")  # плановая рабочая суббота отменена 04.03
    assert not vis(T("2025-03-01"), "2025-02-20") and vis(T("2025-03-01"), "2025-02-24") and not vis(T("2025-03-08"), "2025-03-05")
    assert not vis(T("2025-03-08"), "2025-03-03") and not vis(T("2025-03-08"), "2025-03-01")  # 8–9.03.2025 — «сессии не будет» (план от 01.03; в панели тоже нет)
    assert vis(T("2024-12-31"), "2024-11-20") and not vis(T("2024-12-31"), "2024-11-21")  # ❓8: 31.12.2024 до релиза 21.11.2024 — обычный будний
    assert vis(T("2025-08-09"), "2025-08-08") and not vis(T("2025-08-09"), "2025-08-09")  # ❓ умолчание «как в панели» (режим тестирования)
