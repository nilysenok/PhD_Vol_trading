"""Р7-K10, K10-0: кадры dev (`kadr10`) на боевых замороженных входах (только чтение, dev ≤ 2021-12-31): границы, PIN, ключи, просмотренные точки ARH10; сдвиг плацебо 252 (М9); мутации (monkeypatch)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c10 import kadr10 as K, ser10 as SE


@pytest.fixture(scope="module")
def f1():
    return K.frame(1, "dev")


@pytest.fixture(scope="module")
def f22():
    return K.frame(22, "dev")


def test_dev_frames_bounds_keys_and_points(f1, f22):
    for fr, n in ((f1, 21454), (f22, 21097)):
        k = fr["key"]
        assert len(k) == n and k["ticker"].nunique() == 17 and k["tp"].max() <= pd.Timestamp("2021-12-31") and k["date"].max() < pd.Timestamp("2021-12-31")   # М12: t⁺ > 2021-12-31 нет
        assert np.isfinite(fr["lk"]).all() and np.isfinite(fr["b0"]).all() and fr["n_in"] == n
    assert round(K.m17_of(f1, f1["lk"]), 5) == 0.28361 and round(K.m17_of(f1, f1["b0"]), 5) == 0.26955
    assert round(K.m17_of(f22, f22["b0"]), 5) == 0.49577 and round(K.m17_of(f22, f22["dir"]), 5) == 0.49960 and round(K.m17_of(f22, f22["lk"]), 5) == 0.53632
    assert f1["X"].shape == (21454, 23) and f1["cols"][:2] == ["ellL", "ellX"] and not np.isnan(f22["dir"]).any()


def test_x_columns_align_with_key_by_date_and_ticker(f1):
    p = K.panel("dev")
    m = f1["key"][["date", "ticker"]].merge(p[["date", "ticker", "rskew"]], on=["date", "ticker"], how="left")
    assert np.allclose(m["rskew"].to_numpy(), f1["X"][:, f1["cols"].index("rskew")], equal_nan=True)         # признак строки — той же бумаги и той же даты


def test_pin_mutation_refuses(monkeypatch):
    name = "KAL/KAL.HARJ.KL1.dev.h1.parquet"
    monkeypatch.setitem(K.PIN, name, "0" * 64)
    with pytest.raises(K.NotFrozen):
        K.frame(1, "dev")


def test_mutation_core_y_shifted_by_one_row_refused(monkeypatch):
    orig = K.kal_core

    def shifted(h, scope):
        d = orig(h, scope)
        d["y"] = d.groupby("ticker")["y"].shift(-1).fillna(d["y"])      # вход другого горизонта / сдвиг ключа на строку
        return d

    monkeypatch.setattr(K, "kal_core", shifted)
    with pytest.raises(K.SpecMismatch):
        K.frame(22, "dev")


def test_mutation_channels_shifted_one_day_refused(monkeypatch):
    orig = K.c7in.frame

    def shifted(h, scope):
        c = orig(h, scope).copy()
        c["date"] = pd.to_datetime(c["date"]) + pd.Timedelta(days=1)
        return c

    monkeypatch.setattr(K.c7in, "frame", shifted)
    with pytest.raises(K.SpecMismatch):
        K.frame(1, "dev")


def test_placebo_shift_252_per_ticker_without_wraparound_m9():
    n = 400
    tk = np.repeat([0, 1], n)
    d = np.tile(pd.bdate_range("2017-01-02", periods=n).to_numpy(), 2)
    X = np.column_stack([np.arange(2 * n, dtype=float)] * 2)
    out = SE.shift_cols({"tk": tk, "d": d}, X)
    for t in (0, 1):
        o, x = out[tk == t, 0], X[tk == t, 0]
        assert np.isnan(o[:252]).all() and np.array_equal(o[252:], x[:-252])      # ровно 252 сессии бумаги, первые 252 — NaN
    assert not np.array_equal(np.nan_to_num(out[:, 0]), np.roll(X[:, 0], 252))   # не np.roll (переноса через границу бумаги нет)
    assert SE.SHIFT == 252


def test_k_h22_not_registered_and_support_is_fixed_not_refit(f22):
    p = SE.h22_series(f22)
    assert np.array_equal(p["B0"], f22["b0"]) and np.array_equal(p["K"], f22["lk"]) and set(p) >= {"B0", "K", "M22", "DIR22", "HD22", "HD22L", "HD22p", "C1k"}
