"""Р7-K11V, G1/G3: кадры dev и full угла В1 на РЕАЛЬНЫХ замороженных входах C8/C9 (только чтение, PIN) и мутанты соединения (пробел V1-M1a: мутант на реальных dev- и full-кадрах, не только на синтетике).
Независимый оракул — соединение P5½ с M22 по (date, ticker) строки того же d прямо из PIN-файлов единиц/full C8h5 (без `kadr9.join_key`)."""
from __future__ import annotations

import io
import pickle

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from models_v2.gl3v.t4c11v import kadr11 as K
from models_v2.gl3v.t4c9 import kadr9 as K9

pytestmark = pytest.mark.skipif(not (K9.T4 / K9.UNIT[22]).exists(), reason="нет замороженных рядов C8 в рабочей копии")


@pytest.fixture(scope="module")
def dev():
    return K.frame("dev")


@pytest.fixture(scope="module")
def full():
    return K.frame("full")


def oracle_p5(scope: str, key: pd.DataFrame) -> np.ndarray:
    """P5½ по (date, ticker) того же d — из PIN-файла h5 напрямую."""
    if scope == "dev":
        o = pickle.loads(K9.pinned(K9.UNIT[5]))
        u = o["u"] if "u" in o else o
        s = u["key"][["date", "ticker"]].copy()
        s["v"] = np.asarray(u["series"]["F"], float)
    else:
        s = pq.read_table(io.BytesIO(K9.pinned(K9.FULLF[5]))).to_pandas()[["date", "ticker", "lnf"]].rename(columns={"lnf": "v"})
    s["date"] = pd.to_datetime(s["date"])
    m = key[["date", "ticker"]].merge(s, on=["date", "ticker"], how="left")
    return m["v"].to_numpy(float)


def test_dev_frame_basic_and_border(dev):
    assert len(dev["key"]) == 21097 and dev["key"]["ticker"].nunique() == 17
    assert dev["key"]["tp"].max() <= K.DEV_END and np.nanmax(dev["close"][~np.isnat(dev["close"])]) <= np.datetime64(K.DEV_END)
    assert np.isfinite(dev["yb"]).all() and int(np.isnat(dev["close"]).sum()) == 170
    assert abs(K.m17_of(dev, dev["b0"]) - 0.49577) < 1.5e-5 and abs(K.m17_of(dev, dev["m22"]) - 0.51090) < 1.5e-5


def test_p5_is_row_of_same_d_not_t_plus_dev(dev):
    want = oracle_p5("dev", dev["key"])
    assert np.array_equal(dev["p5"], want)
    assert K.hs22_vs_c9(dev) == 0.0


def test_full_frame_p5_row_of_same_d_and_four_rows_without_input(full):
    want = oracle_p5("full", full["key"])
    ok = np.isfinite(want)
    assert int((~ok).sum()) == 4 and np.array_equal(full["p5"][ok], want[ok])
    assert np.array_equal(full["p5"][~ok], full["m22"][~ok])                      # без входа P5½ ≡ M22, значит ln HS22 ≡ ln M22
    assert np.array_equal(full["b0"][~ok], full["m22"][~ok]) or np.allclose(full["b0"][~ok], full["m22"][~ok], atol=1e-15)
    assert len(full["key"]) == 39488 and full["key"]["date"].max() <= K.FULL_END and K.hs22_vs_c9(full) == 0.0


def shift_join(by_next: bool):
    real = K9.join_key

    def mutant(key, other_key, v, fill, by="date"):
        out, ok = real(key, other_key, v, fill, by)
        if by_next:                                                               # значение строки d + 1 той же бумаги (соединение «по t⁺ / сдвиг −1»)
            s = pd.Series(out).groupby(key["ticker"].to_numpy()).shift(-1)
            out = np.where(s.notna(), s, out)
        return out, ok
    return mutant


@pytest.mark.parametrize("scope", ["dev", "full"])
def test_mutation_p5_of_next_row_is_caught_on_real_frames(scope, monkeypatch):
    honest = K.frame(scope)
    assert np.isfinite(honest["p5"]).all()
    monkeypatch.setattr(K9, "join_key", shift_join(True))
    mut = K.frame(scope)
    want = oracle_p5(scope, mut["key"])
    ok = np.isfinite(want)
    assert not np.array_equal(mut["p5"][ok], want[ok])                            # оракул ловит подмену
    assert np.nanmax(np.abs(mut["b0"] - honest["b0"])) > 0.05                     # мутант реально меняет ln HS22 (ARH: max Δ ln F ≈ 0,678)


def test_mutation_join_by_t_plus_is_caught(monkeypatch):
    real = K9.join_key
    monkeypatch.setattr(K9, "join_key", lambda key, other, v, fill, by="date": real(key, other, v, fill, "tp"))
    try:
        mut = K.frame("dev")
    except K9.SpecMismatch:
        return                                                                      # отказ кадра — тоже поймано (у части строк нет входа на t⁺)
    assert not np.array_equal(mut["p5"], oracle_p5("dev", mut["key"]))


def test_mutation_yb_window_beyond_dev_is_refused(monkeypatch):
    full_panel = K.panel("full")
    monkeypatch.setattr(K, "panel", lambda scope: full_panel)                      # окно ȳ видит даты после 2021-12-31
    with pytest.raises(K.SpecMismatch):
        K.frame("dev")


def test_mutation_unpinned_input_is_refused(monkeypatch):
    monkeypatch.setitem(K.PIN9, "T4C9H22.unit_h22_O.pkl", "0" * 64)
    with pytest.raises(K.NotFrozen):
        K.pinned("T4C9H22.unit_h22_O.pkl")
    bad = dict(K9.PIN)
    bad["T4C8H5.unit_h5_O.pkl"] = "0" * 64
    monkeypatch.setattr(K9, "PIN", bad)
    with pytest.raises(K.NotFrozen):
        K.frame("dev")


def test_cleaned_target_dev_equals_independent_rolling(dev):
    from models_v2.gl3v.common import data
    p = data.load("dev", features="mix")[["date", "ticker", "rv"]]
    p = p[p["date"] <= K.DEV_END].sort_values(["ticker", "date"])
    p["rv"] = p["rv"].where(p["rv"] > 0)
    k = dev["key"]
    t, tp, yb = k["ticker"].iloc[1234], k["tp"].iloc[1234], dev["yb"][1234]
    s = p[p["ticker"] == t].reset_index(drop=True)
    j = int(np.flatnonzero(s["date"] == tp)[0])
    lo, hi = max(0, j - 10), min(len(s), j + 11)
    assert yb == pytest.approx(s["rv"].iloc[lo:hi].mean(), rel=1e-12)
