"""xgbtik st13: списки задетых пар и исключение из масок обучения (`st13_excl`): чтение, множество пар, маски, сверка дат цели с матрицей, реальные списки `harj/` (если файлы на месте).

Известный ответ реальных списков (`PRAVILO.md`): PARY.csv — 69 пар IRAO (по 23 на h1, h5, h22); PARY_5SKACHKOV.csv — те же и ещё по одной на горизонт (день t = 2015-02-19, лаг скачка 22): 72.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_st13_helpers as X

from models_v2.gl3v.xgbtik import consts, st13_excl as E

REAL = all(p.exists() for p in E.LISTS.values()) and consts.MATRIX.exists()
need_real = pytest.mark.skipif(not REAL, reason="списки harj/ или матрица не на месте")


def frame() -> pd.DataFrame:
    d = pd.bdate_range("2015-01-01", periods=30)
    return pd.DataFrame({"ticker": ["AAA"] * 30 + ["BBB"] * 30, "date": list(d) * 2})


def test_load_is_a_set_second_reason_row_is_the_same_pair(tmp_path):
    p = X.write_list(tmp_path / "l.csv", {("BBB", 5): ["2015-01-05", "2015-01-06"]}, dup=True)
    assert E.load(p) == frozenset({("BBB", "2015-01-05", 5), ("BBB", "2015-01-06", 5)}) and len(E.read_rows(p)) == 3


def test_load_refuses_target_after_2025(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("бумага,дата_t,дата_цели,горизонт,причина,дефектный_день,k\nIRAO,2025-12-30,2026-01-05,5,x,2025-12-30,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        E.load(p)


def test_digest_ignores_order_and_changes_with_any_pair():
    a = {("A", "2015-01-05", 1), ("B", "2015-01-06", 5)}
    assert E.digest(a) == E.digest(set(reversed(sorted(a)))) and E.digest(a) != E.digest(a | {("A", "2015-01-07", 1)}) and E.digest(a) != E.digest({("A", "2015-01-05", 5), ("B", "2015-01-06", 5)})


def test_exclusion_by_ticker_date_t_and_horizon():
    df = frame()
    pairs = {("BBB", "2015-01-07", 5), ("BBB", "2015-01-08", 1), ("AAA", "2015-01-12", 5)}
    ex = E.exclusion(df, 5, pairs)
    assert set(zip(df.loc[ex, "ticker"], df.loc[ex, "date"].dt.strftime("%Y-%m-%d"))) == {("BBB", "2015-01-07"), ("AAA", "2015-01-12")}
    assert E.exclusion(df, 22, pairs).sum() == 0 and E.exclusion(df, 5, set()).sum() == 0 and E.exclusion(df, 5, {("CCC", "2015-01-07", 5)}).sum() == 0


def test_train_masks_touch_only_training_masks():
    df = frame()[:30]
    n = len(df)
    m = {"tune_train": np.ones(n, bool), "final_train": np.ones(n, bool), "tune_val": np.ones(n, bool), "test": np.ones(n, bool)}
    out = E.train_masks(df, 5, m, {("AAA", "2015-01-07", 5)})
    assert out["tune_train"].sum() == n - 1 and out["final_train"].sum() == n - 1 and out["tune_val"].all() and out["test"].all()
    assert m["tune_train"].all()  # вход не изменён


def test_check_targets_catches_wrong_target_date_and_missing_pair(tmp_path):
    d = pd.bdate_range("2015-01-01", periods=10)
    panel = pd.DataFrame({"ticker": "AAA", "date": d, "tp5": d.to_series().shift(-5).to_numpy()})
    ok = X.write_list(tmp_path / "ok.csv", {("AAA", 5): ["2015-01-02"]})
    assert E.check_targets(panel, ok) == []
    rows = ok.read_text(encoding="utf-8").replace("2015-01-09", "2015-01-12")  # неверная дата цели
    (tmp_path / "bad.csv").write_text(rows, encoding="utf-8")
    assert len(E.check_targets(panel, tmp_path / "bad.csv")) == 1
    assert len(E.check_targets(panel, X.write_list(tmp_path / "no.csv", {("AAA", 5): ["2016-01-04"]}))) == 1  # дня нет в матрице
    assert len(E.check_targets(panel, X.write_list(tmp_path / "last.csv", {("AAA", 5): ["2015-01-13"]}))) == 1  # цель за краем панели (пропуск)


@need_real
def test_real_lists_sizes_and_difference():
    a, b = E.pairs_of("PARY"), E.pairs_of("PARY5")
    assert len(a) == 69 and len(b) == 72 and a < b and E.tickers(a) == E.tickers(b) == ("IRAO",)
    assert {h: sum(1 for p in a if p[2] == h) for h in (1, 5, 22)} == {1: 23, 5: 23, 22: 23}
    assert b - a == {("IRAO", "2015-02-19", h) for h in (1, 5, 22)}
    assert len(E.read_rows(E.LISTS["PARY"])) == 69 and len(E.read_rows(E.LISTS["PARY5"])) == 72  # у этих списков строк = пар


@need_real
def test_real_lists_target_dates_equal_matrix():
    panel = pd.read_parquet(consts.MATRIX, columns=["ticker", "date", "tp1", "tp5", "tp22"])
    assert panel["date"].max() <= consts.LAST_DATE
    for p in E.LISTS.values():
        assert E.check_targets(panel, p) == []
