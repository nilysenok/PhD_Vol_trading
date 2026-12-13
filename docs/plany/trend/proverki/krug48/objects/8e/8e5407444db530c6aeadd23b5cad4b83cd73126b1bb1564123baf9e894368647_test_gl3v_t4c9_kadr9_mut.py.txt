"""Р7-K9, K9-0: кадры цикла 9 — соединение по (date, ticker) (О1), PIN sha (О2), граница dev (О12), класс перерыва. Боевые файлы читаются только на чтение (`check`), в tmp — подмена."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c9 import kadr9 as K


def keys(dates, tickers=("A", "B")):
    return pd.DataFrame([(d, t) for d in pd.to_datetime(dates) for t in tickers], columns=["date", "ticker"])


def test_join_by_date_not_by_tp_o1():
    k = keys(["2020-01-06", "2020-01-07", "2020-01-08"])
    o = keys(["2020-01-06", "2020-01-07", "2020-01-08"])
    o["tp"] = o["date"] + pd.Timedelta(days=4)                              # прогноз другого горизонта, чей t⁺ позже
    v = np.arange(len(o), dtype=float) * 10
    got, ok = K.join_key(k, o, v, -1.0)
    assert ok.all() and np.array_equal(got, v)                              # строка того же d
    leak, _ = K.join_key(k, o, v, -1.0, by="tp")                            # мутант: соединение по t⁺ — строка d + 4, значения иные или пропуск
    assert not np.array_equal(leak, v)


def test_join_missing_gets_fill_and_mask_and_duplicates_refused():
    k = keys(["2020-01-06", "2020-01-07"])
    o = keys(["2020-01-06"])
    got, ok = K.join_key(k, o, np.array([5.0, 6.0]), 9.0)
    assert ok.tolist() == [True, True, False, False] and got.tolist() == [5.0, 6.0, 9.0, 9.0]
    with pytest.raises(K.SpecMismatch):
        K.join_key(k, pd.concat([o, o]), np.array([1.0, 2.0, 3.0, 4.0]), 0.0)


def test_cls_calendar_classes():
    k = pd.DataFrame({"date": pd.to_datetime(["2020-01-07", "2020-01-10", "2020-01-02", "2020-01-08"]),
                      "tp": pd.to_datetime(["2020-01-08", "2020-01-13", "2020-01-09", "2020-01-13"])})
    assert K._cls(k).tolist() == [0, 1, 2, 2]                                # 1 день / выходные / длиннее


def test_pinned_refuses_tampered_file_o2(tmp_path):
    name = "T4C8H22.unit_h22_O.pkl"
    shutil.copy(K.T4 / name, tmp_path / name)
    assert len(K.pinned(name, tmp_path)) > 0
    with open(tmp_path / name, "ab") as f:
        f.write(b"x")
    with pytest.raises(K.NotFrozen):
        K.pinned(name, tmp_path)
    with pytest.raises(K.NotFrozen):
        K.pinned("T4C5H22.unit_h22_O.pkl", tmp_path)                         # не в PIN (ряд другого цикла, не C8)


def test_real_frames_dev_bound_and_counts_o12():
    for h, n in ((1, 21454), (5, 21386), (22, 21097)):
        fr = K.frame_dev(h)
        assert len(fr["key"]) == n and fr["key"]["tp"].max() <= K.DEV_END and fr["key"]["date"].max() <= K.DEV_END and fr["n_in"] == n


def test_real_h5_h22_inputs_equal_joined_c8_series_by_key():
    f5, f1 = K.frame_dev(5), K.frame_dev(1)
    u1 = K.unit(1)
    ref = dict(zip(zip(u1["key"]["date"], u1["key"]["ticker"]), u1["series"]["F"]))
    chk = np.array([ref[(a, b)] for a, b in zip(f5["key"]["date"], f5["key"]["ticker"])])
    assert np.array_equal(f5["hh"], chk)                                     # HH½ строки d — ряд C8 h1 той же даты


def test_unit_refuses_row_beyond_dev(monkeypatch):
    real = K.pinned
    import pickle

    def fake(name, base=K.T4):
        o = pickle.loads(real(name, base))
        u = o["u"] if "u" in o else o
        u["key"] = u["key"].copy()
        u["key"].loc[u["key"].index[-1], "tp"] = pd.Timestamp("2022-01-04")
        return pickle.dumps(o)

    monkeypatch.setattr(K, "pinned", fake)
    with pytest.raises(K.SpecMismatch):
        K.unit(22)


def test_full_frame_refuses_deferred_sample(monkeypatch):
    f = K.full_frame(22)
    assert f["tp"].max() < pd.Timestamp("2026-03-02") and f["date"].dt.year.max() <= 2025
