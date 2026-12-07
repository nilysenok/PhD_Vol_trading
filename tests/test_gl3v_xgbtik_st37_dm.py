"""Тесты `st37_dm` / `st37_data` (ИТ-Л1): известный ответ на синтетике (циклами) и на рядах HAR-J K14 (только чтение; в сеть тест не ходит)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_st37_helpers as H

from models_v2.gl3v.xgbtik import st37_data as DT, st37_dm as D


def test_all_properties_true():
    bad = [k for k, v in H.props(D).items() if not v]
    assert not bad, bad


def test_weights_row_over_17_n_ticker():
    """Ручной ответ: у бумаги T00 две строки в дате-паре, вес 1 / (17 · 2); сумма по бумагам даты."""
    d1, d2 = pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-13")
    rows = []
    for k, t in enumerate(H.TICKERS):
        rows.append({"ticker": t, "date": d1, "tdate": d1 + pd.Timedelta(days=2), "rv": 1.0, "loss": 1.0})
        if k == 0:
            rows.append({"ticker": t, "date": d2, "tdate": d2 + pd.Timedelta(days=2), "rv": 1.0, "loss": 3.0})
    b = pd.DataFrame(rows)
    x = b.assign(loss=b["loss"] - 0.5)
    S = D.wide({"x": x, "b": b})
    d = D.d_series(S, "x", "b")
    assert d[d1] == pytest.approx(16 * (-0.5) / 17 + (-0.5) / (17 * 2))  # T00: n = 2; остальные n = 1
    assert d[d2] == pytest.approx(-0.5 / (17 * 2))
    assert d.sum() == pytest.approx(-0.5)  # = М17(x) − М17(b)


def test_self_zero_and_p_undefined():
    x, _ = H.scenario()
    e = D.evaluate(D.wide({"a": x, "b": x}), "a", "b", 22, "full")
    assert e["razn"] == 0.0 and e["razn_pct"] == 0.0 and e["sum_d"] == 0.0
    assert np.isnan(e["p_nw"]) and np.isnan(e["dm"])  # d_t ≡ 0: дисперсия нулевая — статистика не определена


def test_window_bez2022_by_forecast_year():
    x, b = H.scenario()
    W = D.wide({"x": x, "b": b})
    m = D.mask(W, "bez2022")
    assert not (W.loc[m, "date"].dt.year == 2022).any()
    assert (W.loc[~m, "date"].dt.year == 2022).all()
    assert (W.loc[W["date"] == pd.Timestamp("2021-12-30"), "tdate"].dt.year == 2022).all() and m[W["date"] == pd.Timestamp("2021-12-30")].all()


def test_refusal_on_wrong_target_date():
    x, b = H.scenario()
    with pytest.raises(D.Refusal):
        D.wide({"x": x, "b": b.assign(tdate=b["tdate"] + pd.Timedelta(days=1))})


def test_k14_m17_reading_a_known_answer():
    """М17 K14 чтения А = README ряда до 6 знаков (реальные файлы); тест 2019 отдельного прогона — справка README."""
    for h, want in DT.K14_M17.items():
        s = DT.k14_series(h)
        W = D.wide({"k": s})
        assert round(D.m17_of(W, "k", "full"), 6) == want
        assert len(s) == 39488
    t19 = {1: 0.298536, 5: 0.407206, 22: 0.462513}
    for h, want in t19.items():
        assert round(D.m17_of(D.wide({"k": DT.k14_series(h, "T2019")}), "k", "2019"), 6) == want


def test_k14_against_itself_on_real_series():
    for h in DT.HS:
        s = DT.k14_series(h)
        for w in D.WINDOWS:
            e = D.evaluate(D.wide({"a": s, "b": s}), "a", "b", h, w)
            assert e["razn"] == 0.0 and e["razn_pct"] == 0.0 and e["n_luchshe"] == 0


def test_k14_sha_refusal(tmp_path, monkeypatch):
    p = tmp_path / "x.parquet"
    p.write_bytes(b"not parquet")
    monkeypatch.setattr(DT, "k14_path", lambda h, kind: p)
    with pytest.raises(D.Refusal):
        DT.k14_series(1)
