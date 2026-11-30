"""Р8-K1: чтение событий — известные ответы и мутанты (строгий набор, единицы VTBR, отсечка чтения)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4k1 import events as E

EXCLUDED = {("HYDR", "2018-07-07"), ("HYDR", "2020-10-10"), ("IRAO", "2018-06-01"), ("LSRG", "2018-07-10"), ("MTSS", "2018-10-09"), ("OGKB", "2018-07-10"), ("RTKM", "2018-07-08")}


def _dev(ev):
    return ev[ev["record_date"] < "2022-01-01"]


def test_strict_set_drops_exactly_seven_on_dev():
    a, s = _dev(E.load(False)), _dev(E.load(True))
    assert len(a) - len(s) == 7
    gone = {(r.ticker, str(r.record_date.date())) for r in a.itertuples()} - {(r.ticker, str(r.record_date.date())) for r in s.itertuples()}
    assert gone == EXCLUDED


def test_vtbr_2018_known_answer():
    s = E.load(True)
    r = s[(s["ticker"] == "VTBR") & (s["record_date"] == "2018-06-04")]
    assert len(r) == 1 and abs(float(r["dps"].iloc[0]) - 17.27) < 1e-9          # 0,003454 × 5000
    assert abs(E.load(True).query("ticker == 'VTBR' and record_date == '2019-06-24'")["dps"].iloc[0] - 5.49) < 1e-9


def test_vtbr_mutation_sum_before_consolidation_caught(monkeypatch):
    monkeypatch.setattr(E, "split_factors", lambda path=E.CORP: [])
    s = E.load(True)
    r = s[(s["ticker"] == "VTBR") & (s["record_date"] == "2018-06-04")]
    assert abs(float(r["dps"].iloc[0]) - 17.27) > 1.0                           # мутант: сумма до консолидации — тест выше упал бы


def test_units_after_consolidation_unchanged():
    ev = pd.DataFrame({"ticker": ["VTBR", "VTBR", "SBER"], "record_date": pd.to_datetime(["2023-07-10", "2024-07-20", "2018-05-01"]), "dps": [1.0, 2.0, 3.0], "announce_pit": pd.to_datetime(["2023-05-01"] * 3)})
    out = E.fix_units(ev, [("VTBR", pd.Timestamp("2024-07-15"), 5000.0)])
    assert list(out["dps"]) == [5000.0, 2.0, 3.0]


def test_read_cutoff_drops_rows_from_20260302(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame({"ticker": ["SBER", "SBER"], "record_date": ["2026-02-01", "2026-03-02"], "announce_pit": ["2026-01-01", "2026-01-01"], "dps_rub": [1.0, 1.0], "godna_korr": [1, 1]}).to_csv(p, index=False)
    assert list(E.read_svod(p)["record_date"]) == [pd.Timestamp("2026-02-01")]


def test_strict_mutation_aggregator_kept_caught():
    ev = pd.DataFrame({"ticker": ["A", "B"], "record_date": pd.to_datetime(["2018-01-01", "2018-01-02"]), "dps": [1.0, 2.0], "announce_pit": pd.to_datetime(["2017-12-01"] * 2)})
    assert list(E.strict_set(ev, {("A", pd.Timestamp("2018-01-01"), 1.0)})["ticker"]) == ["B"]
    assert len(E.strict_set(ev, set())) == 2                                      # мутант «агрегатор в строгом наборе»: пустой набор исключений
    src = pd.DataFrame({"ticker": ["A", "B"], "record_date": pd.to_datetime(["2018-01-01", "2018-01-02"]), "dps": [1.0, 2.0], "tip": ["neagregator", "pervichnoe_x"], "hosts": [frozenset({"smart-lab.ru"}), frozenset({"dohod.ru"})]})
    assert E.aggregator_only(src) == {("A", pd.Timestamp("2018-01-01"), 1.0)}     # первичный тип не исключается даже при хосте-агрегаторе


def test_announce_pit_in_events():
    s = E.load(True)
    assert s["announce_pit"].notna().all() and (s["announce_pit"] <= s["record_date"]).all()


def test_read_has_no_row_from_2026_03_02():
    assert (E.load(False)["record_date"] < "2026-03-02").all()
