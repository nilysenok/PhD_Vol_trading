"""Р7-T12 (пробелы мутантов C12, VERIFY_C12 разд. 3): M9b — порядок столбцов признаков h1 в кадре; M11c — база шага 8 цепочки h22 — точная после шага 7, а не предыдущий член.
Мутант строится из исходного текста боевой функции с одной заменой (`gl3v_t4c12_t12_lib.mutant`) и подставляется в память; тест на честном пути проходит, на мутанте падает. Ничего не пишется."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gl3v_t4c12_t12_lib import mutant

from models_v2.gl3v.t4c10 import feat10 as FE
from models_v2.gl3v.t4c12 import calc12 as CA, kadr12 as K, ser12 as SE, stat12 as S
from models_v2.gl3v.t4c2 import final as FN
from tests.gl3v_t4c12_helpers import frame22

QUIET = lambda *_: None  # noqa: E731


# ---------- M9b: порядок столбцов x13 кадра h1 ----------
def _fake_c10_frame(n: int = 40):
    """Кадр C10 h1 без чтения боевых файлов: столбцы X — в ОБРАТНОМ порядке к `FE.INT_COLS`, значение столбца j — j + 1 (по значению видно, какой столбец взят)."""
    cols = list(reversed(FE.INT_COLS))
    d = pd.bdate_range("2021-01-04", periods=n)
    key = pd.DataFrame({"date": d, "ticker": "T00", "y": np.ones(n), "tp": d + pd.offsets.BDay(1)})
    X = np.tile(np.arange(1, len(cols) + 1, dtype=float), (n, 1))
    return dict(h=1, scope="full", key=key, b0=np.zeros(n), lk=np.zeros(n), X=X, cols=cols, tk=np.zeros(n, int), d=d.to_numpy("datetime64[ns]"), tp=d.to_numpy("datetime64[ns]"), y=np.ones(n), n_in=n)


def _x13_property(monkeypatch, frame1=None):
    fake = _fake_c10_frame()
    monkeypatch.setattr(K.K10, "frame", lambda h, scope: dict(fake))
    monkeypatch.setattr(K, "p5_on", lambda key, scope="dev": (np.zeros(len(key)), np.ones(len(key), bool)))
    fr = (frame1 or K.frame1)("full")
    want = np.array([fake["cols"].index(c) + 1 for c in FE.HG_COLS], float)
    assert fr["x13"].shape == (len(fake["key"]), len(FE.HG_COLS)) == (40, 13)
    assert np.array_equal(fr["x13"][0], want), (fr["x13"][0].tolist(), want.tolist())   # i-й столбец кадра — i-й из `FE.HG_COLS`, найденный по имени в `cols` кадра C10
    assert (fr["x13"] == fr["x13"][0]).all()


def test_m9b_x13_columns_follow_hg_cols_order_by_name(monkeypatch):
    _x13_property(monkeypatch)


@pytest.mark.parametrize("old, new", [
    ("for c in FE.HG_COLS]", "for c in reversed(FE.HG_COLS)]"),                          # порядок признаков обращён (M9b)
    ("fr[\"cols\"].index(c) for c", "FE.INT_COLS.index(c) for c"),                       # столбцы взяты по порядку `INT_COLS`, а не кадра
    ("for c in FE.HG_COLS]", "for c in FE.INT_COLS[:13]]"),                              # первые 13 столбцов вместо `HG_COLS`
])
def test_m9b_mutants_are_caught(monkeypatch, old, new):
    mut = mutant(K.frame1, old, new)
    with pytest.raises(AssertionError, match="array_equal"):                                  # упало именно на сверке столбцов, а не на другом утверждении
        _x13_property(monkeypatch, mut)


# ---------- M11c: база шага 8 — точная после шага 7 ----------
def _worse_but_passing(fr):
    """Сдвиг ln F HS22s на ±0,02: берём знак, где М17 хуже B0, но (42) проходит — точная после шага 7 остаётся B0 (правило 7)."""
    for c in (0.02, -0.02, 0.01, -0.01):
        f2 = dict(fr, xkc=fr["xk3"] + c)
        ser = SE.h22_series(f2)
        m0, m1 = (FN.scores(fr["key"], ser[k], True)["m17"] for k in ("B0", "HS22s"))
        if m1 > m0 and S.simp(fr["key"], 22, ser["B0"], ser["HS22s"])["pass"]:
            return f2
    raise AssertionError("не найден пример: хуже, но (42) проходит")


def _step8_property(run):
    """`run(f2)` — боевой счёт h22 при прошедшем F5s на кадре f2 -> единица."""
    fr = frame22()
    f2 = _worse_but_passing(fr)
    u = run(f2)
    assert u["exact"] == "B0" and u["simp"]["HS22s"]["pass"]                              # шаг 7 прошёл, но HS22s хуже B0: точная после шага 7 — B0
    ser = SE.h22_series(f2)
    want = S.simp(fr["key"], 22, ser["B0"], ser["HS22ss"])                                # база шага 8 — точная (B0)
    prev = S.simp(fr["key"], 22, ser["HS22s"], ser["HS22ss"])                             # предыдущий член цепочки
    assert want["loss_pct"] != prev["loss_pct"]                                           # пример различает базы
    assert u["simp"]["HS22ss"]["loss_pct"] == want["loss_pct"] and u["simp"]["HS22ss"]["upper90_pct"] == want["upper90_pct"], "база шага 8 — не точная после шага 7"


def test_m11c_step8_base_is_exact_after_step7_not_previous_member():
    _step8_property(lambda f2: CA.compute_h22(f2, True, True, False, QUIET))
    _step8_property(lambda f2: CA.compute(f2, True, False, QUIET, True))                      # и через боевой вход `compute` (диспетчер h22)


def test_m11c_mutant_step8_base_previous_member_is_caught(monkeypatch):
    mut = mutant(CA.compute_h22, 's8 = S.simp(fr["key"], 22, ser[exact], ser["HS22ss"])', 's8 = S.simp(fr["key"], 22, ser["HS22s"], ser["HS22ss"])')
    monkeypatch.setattr(CA, "compute_h22", mut)
    with pytest.raises(AssertionError, match="база шага 8"):                                   # упало именно на сверке базы шага 8 с точной
        _step8_property(lambda f2: CA.compute_h22(f2, True, True, False, QUIET))
    with pytest.raises(AssertionError, match="база шага 8"):
        _step8_property(lambda f2: CA.compute(f2, True, False, QUIET, True))
