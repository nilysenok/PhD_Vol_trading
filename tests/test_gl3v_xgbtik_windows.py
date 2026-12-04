"""xgbtik: окна ячейки (очистка по t⁺, валидационный год, окно W лет); известный ответ перебором и мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import windows as W0

DF = H.panel(tickers=("AAA",), seed=3)
DF = DF[DF["y22"].notna()].reset_index(drop=True)


def expected(date, tp, year, window):
    """Независимый перебор по строкам (без numpy-масок модуля)."""
    jan = lambda y: pd.Timestamp(year=y, month=1, day=1)  # noqa: E731
    tr, va, fin, te = [], [], [], []
    for d, t in zip(date, tp):
        tr.append(t < jan(year - 1) and (window is None or d >= jan(year - 1 - window)))
        va.append(jan(year - 1) <= d < jan(year) and t < jan(year))
        fin.append(t < jan(year) and (window is None or d >= jan(year - window)))
        te.append(jan(year) <= d < jan(year + 1))
    return {"tune_train": np.array(tr), "tune_val": np.array(va), "final_train": np.array(fin), "test": np.array(te)}


def props(w):
    for year, window in ((2017, None), (2018, None), (2019, 2), (2019, 3), (2018, 4), (2017, 2)):
        m = w.split(DF["date"], DF["tp22"], year, window)
        e = expected(DF["date"], DF["tp22"], year, window)
        for k in e:
            assert np.array_equal(m[k], e[k]), f"{k} Y={year} W={window}"
        assert not (m["tune_train"] & m["tune_val"]).any()
        # строки конца года Y−1 с t⁺ в году Y в итоговое обучение не входят
        assert DF["tp22"][m["final_train"]].max() < pd.Timestamp(year, 1, 1)
        if window is not None:
            assert DF["date"][m["final_train"]].min() >= pd.Timestamp(year - window, 1, 1)


def test_windows_known_answer():
    props(W0)


@pytest.mark.parametrize("old,new", [
    ("tune_train = t < jv", "tune_train = t < jy"),  # валидационный год в обучении при настройке
    ("final_train = t < jy", "final_train = d < jy"),  # строка с t⁺ в прогнозном году в обучении
    ("final_train &= d >= np.datetime64(jan1(year - window))", "final_train &= d >= np.datetime64(jan1(year - window - 1))"),  # окно шире W
    ("tune_train &= d >= np.datetime64(jan1(year - 1 - window))", "tune_train &= d >= np.datetime64(jan1(year - 2 - window))"),
])
def test_windows_mutants_caught(tmp_path, old, new):
    pkg = H.mutant(tmp_path, "windows.py", old, new)
    with pytest.raises(AssertionError):
        props(H.mod(pkg, "windows"))
