"""st23 (лист Л10): ряды для гибрида, М17 по годам и по тикерам — известные ответы на синтетике, окно строгое, мутанты (год по дате цели, окно без отсечки цели, QLIKE без rv > 0).

Синтетика: 17 бумаг; QLIKE при rv = 1, f = 2: r = 0,5, потеря 0,5 − ln 0,5 − 1 = 0,5 − 0,6931… … = 0,19314718.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as HH

from models_v2.gl3v.xgbtik import sravn_core as C, st23_tables as S

TICKS = [f"T{i:02d}" for i in range(17)]
Q = 0.5 - math.log(0.5) - 1.0


def frame(rows):
    """rows: (date, tp, rv, f) для каждой из 17 бумаг."""
    recs = [{"ticker": t, "date": pd.Timestamp(d), "tp": pd.Timestamp(tp), "rv": rv, "f": f} for t in TICKS for d, tp, rv, f in rows]
    return pd.DataFrame(recs)


ROWS = [("2017-03-01", "2017-03-02", 1.0, 2.0), ("2019-06-03", "2019-06-04", 1.0, 2.0), ("2021-12-30", "2022-01-04", 1.0, 2.0),
        ("2025-12-29", "2025-12-30", 1.0, 2.0), ("2025-12-30", "2026-01-02", 1.0, 2.0), ("2026-02-02", "2026-02-03", 1.0, 2.0), ("2016-12-30", "2017-01-03", 1.0, 2.0)]


def test_ryad_window_is_strict_and_columns_fixed():
    r = S.ryad(frame(ROWS), 5)
    assert list(r.columns) == ["ticker", "date", "tdate", "h", "rv", "f"] and (r["h"] == 5).all()
    assert sorted(r["date"].dt.strftime("%Y-%m-%d").unique()) == ["2017-03-01", "2019-06-03", "2021-12-30", "2025-12-29"]  # цель 2026 и даты вне 2017–2025 — вне ряда
    assert r["tdate"].max() <= pd.Timestamp("2025-12-31") and len(r) == 4 * 17
    assert r.equals(r.sort_values(["ticker", "date"]).reset_index(drop=True))


def test_ryad_2019_keeps_only_year_of_forecast_date():
    r = S.ryad(frame(ROWS + [("2019-12-31", "2020-01-02", 1.0, 2.0)]), 1, 2019)
    assert sorted(r["date"].dt.strftime("%Y-%m-%d").unique()) == ["2019-06-03", "2019-12-31"]  # цель 2020 остаётся: год считается по дате прогноза


def test_m17_known_answer_and_nonpositive_rv_excluded():
    r = S.ryad(frame(ROWS), 5)
    assert S.m17_file(r) == pytest.approx(Q, abs=1e-12)
    bad = pd.concat([r, r.iloc[:1].assign(rv=0.0, date=pd.Timestamp("2018-01-09"))])  # rv = 0 не входит в QLIKE (иначе inf)
    assert S.m17_file(bad) == pytest.approx(Q, abs=1e-12)


def test_m17_refuses_when_not_17_tickers():
    with pytest.raises(C.Refusal):
        S.m17_file(S.ryad(frame(ROWS), 5).query("ticker != 'T00'"))


def merged():
    """Общий кадр: 2019 → потеря XGBoost 1, 2021 → 2, 2023 → 3; HAR-J 0,5; строка с целью 2026 (потеря 100) вне всех окон."""
    rows = [("2019-06-03", "2019-06-04", 1.0), ("2021-06-01", "2021-06-02", 2.0), ("2023-06-01", "2023-06-02", 3.0), ("2025-12-30", "2026-01-02", 100.0)]
    recs = [{"ticker": t, "date": pd.Timestamp(d), "tp": pd.Timestamp(tp), "rv_h": 1.0, "lx": lx, "lh": 0.5, "repl": False} for t in TICKS for d, tp, lx in rows]
    return pd.DataFrame(recs)


def test_ticker_rows_known_answer_with_total_row():
    out = S.ticker_rows({5: merged()})
    assert len(out) == 17 + 1 and out[-1][1] == "М17"
    for h, k, full, y19, dev, hj in out:
        assert (full, y19, dev, hj) == pytest.approx((2.0, 1.0, 1.5, 0.5))  # full: (1+2+3)/3; 2019: 1; dev: (1+2)/2; цель 2026 не входит


def test_year_rows_known_answer_and_total():
    M = merged()
    res = {5: {"by_year": C.by_year_table(M), "windows": {"full": C.evaluate_window(M, "full", 5)}}}
    rows = {r[1]: r for r in S.year_rows(res)}
    assert rows[2019][4:] == pytest.approx((1.0, 0.5)) and rows[2021][4] == pytest.approx(2.0) and rows[2023][4] == pytest.approx(3.0)
    assert math.isnan(rows[2018][4]) and rows[2025][3] == 0  # года без данных — пусто, а не ноль
    assert rows["2017–2025"][4:] == pytest.approx((2.0, 0.5))


def test_tables_have_no_future_rows_in_text():
    txt = S.ticker_table(S.ticker_rows({5: merged()}), False)
    assert "100" not in txt.replace("1,000000", "") and txt.count("\n") == 1 + 18


def test_mutant_year_by_target_date_is_caught(tmp_path):
    pkg = HH.mutant(tmp_path, "st23_tables.py", 'y = x["date"].dt.year', 'y = x["tp"].dt.year')
    r = HH.mod(pkg, "st23_tables").ryad(frame(ROWS + [("2019-12-31", "2020-01-02", 1.0, 2.0)]), 1, 2019)
    assert len(S.ryad(frame(ROWS + [("2019-12-31", "2020-01-02", 1.0, 2.0)]), 1, 2019)) == 2 * 17
    assert len(r) != 2 * 17  # мутант потерял строку 31.12.2019 (цель в 2020)


def test_mutant_no_target_cutoff_is_caught(tmp_path):
    pkg = HH.mutant(tmp_path, "st23_tables.py", ' & (x["tp"] <= C.CUT_FULL)', "")
    r = HH.mod(pkg, "st23_tables").ryad(frame(ROWS), 5)
    assert r["tdate"].max() > pd.Timestamp("2025-12-31")  # мутант пропускает цель 2026; тест окна выше его ловит


def test_mutant_qlike_without_positive_rv_is_caught(tmp_path):
    pkg = HH.mutant(tmp_path, "st23_tables.py", 'ok = df[(df["rv"] > 0) & (df["f"] > 0)]', "ok = df")
    r = S.ryad(frame(ROWS), 5)
    bad = pd.concat([r, r.iloc[:1].assign(rv=0.0, date=pd.Timestamp("2018-01-09"))])
    with np.errstate(all="ignore"):
        assert not HH.mod(pkg, "st23_tables").m17_file(bad) == pytest.approx(Q, abs=1e-12)
