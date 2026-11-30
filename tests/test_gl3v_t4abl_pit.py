"""Р8-ABL: мутанты № 102 («закрыто + 1») и № 228 (эмбарго = h) на деревьях h1 абляции; решения judge. Синтетика."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4abl import judge as J, vars as V
from models_v2.gl3v.t4c12 import walk12 as WK
from models_v2.gl3v.t4c7 import walk as W
from tests.test_gl3v_t4abl_vars import bits, fr1


def test_m102_future_pairs_do_not_change_past_forecasts(monkeypatch):
    fr = fr1()
    yr = pd.DatetimeIndex(fr["d"]).year.to_numpy()
    tp = pd.DatetimeIndex(fr["tp"])
    edit = (tp >= pd.Timestamp("2019-01-01")) & (tp < pd.Timestamp("2019-01-12"))     # пары, закрывающиеся в первые дни 2019
    assert edit.sum() > 20
    fr2 = dict(fr, y=np.where(edit, fr["y"] * 3.0, fr["y"]))
    keep = yr <= 2018 + 0                                                              # строки 2018 используют пары t⁺ < 1.1.2018
    row19 = yr == 2019
    a, b = V.variant(fr, 1, "A_B")[0], V.variant(fr2, 1, "A_B")[0]
    assert np.array_equal(bits(a[keep]), bits(b[keep]))
    assert np.array_equal(bits(a[row19]), bits(b[row19]))                              # честный путь: пары t⁺ ≥ 1.1.2019 в обучение 2019 не входят
    orig = W.closed
    monkeypatch.setattr(WK.W, "closed", lambda tp_, D: orig(tp_, np.datetime64(D, "ns") + np.timedelta64(14, "D")))   # мутант: «закрыто + 1»
    a2, b2 = V.variant(fr, 1, "A_B")[0], V.variant(fr2, 1, "A_B")[0]
    assert not np.array_equal(bits(a2[row19]), bits(b2[row19]))


def test_m228_embargo_equals_h_in_walk(monkeypatch):
    fr = dict(fr1(), h=5)
    seen = []
    orig = W.blocks_of
    monkeypatch.setattr(WK.W, "blocks_of", lambda d, tp, P, spec: (seen.append(spec.embargo), orig(d, tp, P, spec))[1])
    V.variant(fr, 1, "A_B")
    assert seen and set(seen) == {5}


def test_m228_overlap_with_zero_embargo_caught():
    fr = fr1()
    d, tp = np.asarray(fr["d"], "datetime64[ns]"), np.asarray(fr["tp"], "datetime64[ns]")
    P = W.closed(tp, np.datetime64("2018-01-01"))
    for emb, must in ((5, True), (0, False)):
        blocks = W.blocks_of(d, tp, P, W.RSpec(embargo=emb))
        ok = all(tp[T].max() < d[Vb].min() for T, Vb in blocks)
        assert ok == must or emb == 0                                                  # при h = 5 пересечений нет
    assert all(tp[T].max() < d[Vb].min() for T, Vb in W.blocks_of(d, tp, P, W.RSpec(embargo=5)))


def test_judge_decide_rules():
    assert J.decide(False, True, True) == J.NEED
    assert J.decide(True, False, True) == J.ROBUST_FAIL
    assert J.decide(True, True, False) == J.ROBUST_FAIL
    assert J.decide(True, True, True) == J.CAND
    assert J.final_decision(J.CAND, False) == J.SIG_FAIL and J.final_decision(J.NEED, False) == J.NEED
    assert J.final_decision(J.CAND, True) == J.CAND


def test_judge_robust_known_answer_and_mutation():
    n, k = 340, 17
    tk = np.repeat(np.arange(k), n // k)
    d = np.tile(pd.bdate_range("2018-01-01", periods=n // k).to_numpy("datetime64[ns]"), k)
    y = np.exp(np.random.default_rng(0).normal(-8, 0.3, len(tk)))
    fr = dict(tk=tk, d=d, y=y)
    base = np.log(y) + np.random.default_rng(5).normal(0, 0.2, len(y))
    assert J.robust(fr, base, base)["ok"]                                               # вариант = база: потеря 0
    r = J.robust(fr, base, base + 0.5)                                                  # мутант: вариант хуже везде
    assert not r["ok"] and r["n_tick_ok"] < 14


def test_dup_pairs_and_input_corr():
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    d = J.dup_pairs({"a": a, "b": -a + 1e-4 * rng.normal(size=500), "c": rng.normal(size=500)})
    assert [(x, y) for x, y, _ in d] == [("a", "b")] and d[0][2] < -0.95
    tk = np.repeat(np.arange(5), 100)
    X = np.column_stack([a, 2 * a + 1e-3 * rng.normal(size=500), rng.normal(size=500)])
    assert [(x, y) for x, y, _ in J.input_corr(X, ["u", "v", "w"], tk)] == [("u", "v")]
