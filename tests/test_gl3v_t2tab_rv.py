"""Таблица 2.7: известный ответ на синтетике; данные ≥ 2026 в статистику не попадают (мутант «строка 2026»)."""
from __future__ import annotations

import datetime as dt
import math

import pandas as pd
import pytest

from models_v2.gl3v.t2tab import describe, src


def _skew_kurt(x):
    n, m = len(x), sum(x) / len(x)
    m2, m3, m4 = (sum((v - m) ** k for v in x) / n for k in (2, 3, 4))
    g1, g2 = m3 / m2 ** 1.5, m4 / m2 ** 2 - 3
    return g1 * math.sqrt(n * (n - 1)) / (n - 2), ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6)


def test_describe_known_answer():
    x = [1.0, 2.0, 3.0, 4.0, 10.0]
    d = describe.describe(pd.Series(x))
    sk, ku = _skew_kurt(x)
    assert d["n"] == 5 and d["mean"] == 4.0 and d["median"] == 3.0 and d["min"] == 1.0 and d["max"] == 10.0
    assert d["p25"] == 2.0 and d["p75"] == 4.0
    assert d["std"] == pytest.approx(math.sqrt(12.5)) and d["skew"] == pytest.approx(sk) and d["kurt_excess"] == pytest.approx(ku)
    assert d["ln_mean"] == pytest.approx(sum(math.log(v) for v in x) / 5)


def test_zero_rv_is_in_raw_stats_but_not_in_log_stats():
    d = describe.describe(pd.Series([0.0, 1.0, math.e, 1.0]))
    assert d["n"] == 4 and d["min"] == 0.0 and d["ln_mean"] == pytest.approx(1.0 / 3.0)


def _panel(tmp_path, extra=()):
    rows = [(dt.date(2016, 12, 30), "A", 9.0), (dt.date(2017, 1, 3), "A", 1.0), (dt.date(2025, 12, 30), "A", 3.0),
            (dt.date(2017, 1, 3), "B", 2.0), (dt.date(2025, 12, 30), "B", 4.0), *extra]
    p = tmp_path / "f.parquet"
    pd.DataFrame(rows, columns=["date", "ticker", "rv"]).to_parquet(p)
    return p


def test_table_per_ticker_and_total_known_answer(tmp_path):
    t = describe.table(describe.load_rv(_panel(tmp_path)), ["A", "B"])
    by = {r["ticker"]: r for r in t}
    assert by["A"]["n"] == 2 and by["A"]["mean"] == 2.0  # 2016 отброшен (до периода)
    assert by["ИТОГО"]["n"] == 4 and by["ИТОГО"]["mean"] == 2.5
    assert by["ИТОГО"]["first"] == "2017-01-03" and by["ИТОГО"]["last"] == "2025-12-30"


def test_row_2026_does_not_enter_statistics(tmp_path):
    p = _panel(tmp_path, extra=[(dt.date(2026, 1, 12), "A", 1000.0), (dt.date(2026, 2, 2), "B", 1000.0)])
    d = describe.load_rv(p)
    assert d["date"].max() <= dt.date(2025, 12, 31) and 1000.0 not in set(d["rv"])
    assert describe.table(d, ["A", "B"])[-1]["max"] == 4.0


def test_mutant_reader_without_filter_is_caught(tmp_path, monkeypatch):
    p = _panel(tmp_path, extra=[(dt.date(2026, 1, 12), "A", 1000.0)])
    real = pd.read_parquet
    monkeypatch.setattr(describe.pd, "read_parquet", lambda path, **kw: real(path, columns=kw.get("columns")))
    with pytest.raises(ValueError, match="позже 2025-12-31"):
        describe.load_rv(p)


def test_real_table_has_17_tickers_plus_total_and_period():
    rows = pd.read_csv(src.OUT / "2_7_rv_stat.csv")
    assert len(rows) == 18 and rows["ticker"].iloc[-1] == "ИТОГО"
    assert rows["first"].min() >= "2017-01-01" and rows["last"].max() <= "2025-12-31"
    assert rows["n"].iloc[:-1].sum() == rows["n"].iloc[-1]
