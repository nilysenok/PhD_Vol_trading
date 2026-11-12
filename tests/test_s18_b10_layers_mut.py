"""S-B10-IMPL-1 (Ж-260, разд. 10.2), тестировщик: мутации `b10_layers`. Каждая подложена monkeypatch (файлы models_v2 не правятся); детектор из `test_s18_b10_layers_h` обязан быть непустым. На честном коде — пуст (test_honest)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s18 import b10_layers as BL
import test_s18_b10_layers_h as H

ORIG_LAYERS, ORIG_RUN, ORIG_STATE, ORIG_WALK = BL.layers, BL.E1.run, BL.state, BL.W5.walk


def test_honest_detectors_are_clean():
    assert H.nest_problems(BL) == [] and H.recursion_problems(BL) == [] and H.calib_problems(BL) == [] and H.state_problems(BL) == []


def test_mut_b_in_recursion_is_caught(monkeypatch):
    """Н7: b вошёл в рекурсию (π^base сдвинут b до combine) — π^base зависит от b."""
    def layers(x, c, gap, b_day):
        def run(rv, B, C, s, d, tp):
            r = dict(ORIG_RUN(rv, B, C, s, d, tp))
            r["pi"] = expit(logit(r["pi"]) + np.broadcast_to(np.asarray(b_day, float), (len(rv), 2))[np.arange(len(rv)), s])
            return r
        monkeypatch.setattr(BL, "E1", SimpleNamespace(run=run))
        try:
            return ORIG_LAYERS(x, c, gap, b_day)
        finally:
            monkeypatch.setattr(BL, "E1", SimpleNamespace(run=ORIG_RUN))
    monkeypatch.setattr(BL, "layers", layers)
    assert H.recursion_problems(BL) != []


def test_mut_no_branch_at_b_zero_is_caught_on_39_dates(monkeypatch):
    """Н5: нет ветки при b = 0 (expit(logit π) без условия) — расхождение побитно на 39 датах."""
    def calib(pi_base, s, b_day):
        pi = np.asarray(pi_base, float)
        b = np.broadcast_to(np.asarray(b_day, float), (len(pi), 2))[np.arange(len(pi)), np.asarray(s, int)]
        return expit(logit(pi) + b)
    monkeypatch.setattr(BL, "calib", calib)
    probs = H.calib_problems(BL)
    assert probs != [] and H.nest_problems(BL) != []
    x, _ = H.inputs()
    assert int((calib(x["pi"], x["s"], np.zeros(2)) != x["pi"].to_numpy(float)).sum()) == 39


def test_mut_beta_on_all_days_in_state_is_caught(monkeypatch):
    """β на всех днях, а не только gap = 1 и refit ≠ NaT (в состоянии обучения)."""
    def state(lay, gap):
        st = ORIG_STATE(lay, gap)
        st.bg = lay["beta_gap"].to_numpy(float).copy()
        return st
    monkeypatch.setattr(BL, "state", state)
    assert H.state_problems(BL) != []


def test_mut_beta_on_all_days_in_layers_is_caught_by_n5(monkeypatch):
    """β на всех днях в слое W5 (`all_days=True`) — F ≠ cm_layers (Н5)."""
    for name in ("cfg8", "rck", "rcd"):      # эталон cm_layers считается до подмены (кэш), иначе W5.walk мутирован и у эталона
        H.ref_layers(name)
    monkeypatch.setattr(BL.W5, "walk", lambda *a, **k: ORIG_WALK(*a, **{**k, "all_days": True}))
    assert H.nest_problems(BL) != []


def test_mut_beta_nan_refit_not_gated_is_caught(monkeypatch):
    """Условие refit_date ≠ NaT снято: на днях до первой переоценки β берётся как есть."""
    monkeypatch.setattr(BL, "state", lambda lay, gap: ORIG_STATE(lay.assign(refit_date=pd.Timestamp("2020-01-01")), gap))
    assert H.state_problems(BL) != []
