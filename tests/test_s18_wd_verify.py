"""W1-D, проверяющий (риски К-1…К-4 из RISKS.md): известный ответ для веса надёжности, k, PIT и мутации на копиях `wd_feat.py`.
Синтетика, без сети и без чтения целей. Копии модуля — в `W1_MUT_DIR` (если задан) или в tmp_path; в sys.modules не регистрируются."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import wd_feat as WF

SRC = Path(WF.__file__).read_text()
N = 560


def load_mut(tmp_path, name, old=None, new=None):
    src = SRC
    if old is not None:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    d = Path(os.environ.get("W1_MUT_DIR") or tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("wd_feat_mut_%s.py" % name)
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("wd_feat_mut_" + name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def series(seed=1, s1=0.2, s2=0.1, shared=0.0):
    r = np.random.default_rng(seed)
    L = np.cumsum(r.normal(0, 0.05, N)) * 0.0 + r.normal(0, 0.5, N)
    e1, e2 = r.normal(0, s1, N), r.normal(0, s2, N)
    return L + e1, L + e2 + shared * e1


def test_weight_known_answer_and_nan_before_wmin():
    y1, y2 = series()
    w = WF.weights(y1, y2)
    assert np.isnan(w[:WF.WMIN]).all() and np.isfinite(w[WF.WMIN:]).all()
    # w = s2^2/(s1^2+s2^2) = 0,2; окно 120–250 шумное — проверяем порядок и грубую близость
    wb = WF.weights(*series(1, s1=0.1, s2=0.2))
    assert np.median(w[WF.WMIN:]) < 0.35 < 0.5 < np.median(wb[WF.WMIN:])
    assert ((w[WF.WMIN:] >= 0) & (w[WF.WMIN:] <= 1)).all()


def test_weight_is_pit_future_and_own_day_do_not_matter():
    y1, y2 = series(2)
    w = WF.weights(y1, y2)
    s = 300
    a, b = y1.copy(), y2.copy()
    a[s:] += 5.0
    b[s:] -= 3.0
    w2 = WF.weights(a, b)
    assert np.array_equal(w[:s + 1], w2[:s + 1], equal_nan=True)


def test_weight_clipped_when_errors_shared():
    y1, y2 = series(3, s2=0.05, shared=0.5)  # y2 = L + .5 e1 + малый шум: V2 < C12 -> сырой вес < 0
    w = WF.weights(y1, y2)
    assert (w[WF.WMIN:] >= 0).all() and np.median(w[WF.WMIN:]) < 0.05


def test_k_known_answers_all_kinds():
    r = np.random.default_rng(5)
    e = r.normal(0, 0.1, N)
    w = np.full(N, np.nan)
    w[WF.WMIN:] = 0.3
    k = WF.k_of("main", w, e)
    assert np.allclose(k[WF.WMIN:], np.exp(0.7 * e[WF.WMIN:]), rtol=0, atol=1e-15) and (k[:WF.WMIN] == 1).all()
    assert (WF.k_of("nest", w, e) == 1.0).all()
    ka = WF.k_of("abl", w, e)
    assert np.allclose(ka[WF.WMIN:], np.exp(0.5 * e[WF.WMIN:])) and (ka[:WF.WMIN] == 1).all()
    kc = WF.k_of("ctrl", w, e)
    ok = np.arange(N) >= WF.WMIN
    exp = np.ones(N)
    sh = np.arange(N) - WF.SHIFT
    m = ok & (sh >= 0)
    exp[m] = np.exp(0.7 * e[sh[m]])
    assert np.allclose(kc, exp, rtol=0, atol=1e-15)
    assert (kc[:WF.SHIFT] == 1).all()
    assert (WF.k_of("main", np.ones(N), e) == 1.0).all()


def test_ctrl_uses_only_past_e():
    e = np.random.default_rng(6).normal(0, 0.1, N)
    w = np.full(N, 0.2)
    k1 = WF.k_of("ctrl", w, e)
    e2 = e.copy()
    e2[300:] += 1.0
    k2 = WF.k_of("ctrl", w, e2)
    assert np.array_equal(k1[:300 + WF.SHIFT], k2[:300 + WF.SHIFT])
    assert not np.array_equal(k1[300 + WF.SHIFT:], k2[300 + WF.SHIFT:])


def _fake_inp(seed=7):
    y1, y2 = series(seed)
    n = len(y1)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return dict(index=idx, rv=np.exp(y1), rv_star=np.exp(y2), c=np.exp(y1) * .5, p=np.exp(y1) * .3, u=np.exp(y1) * .2,
                seg=np.zeros(n, int), j=np.zeros(n))


@pytest.fixture
def fake_memory(monkeypatch):
    def mem(c, p, u, seg, j, rows=None):
        return pd.DataFrame({"c": c, "p": p, "u": u})
    monkeypatch.setattr(WF.CF, "memory", mem)


def test_features_nest_equals_input_and_main_scales_sum(fake_memory):
    inp = _fake_inp()
    f0 = WF.features("nest", inp)
    assert (f0["c"].to_numpy() == inp["c"]).all() and (f0["k"] == 1).all()
    f = WF.features("main", inp)
    y1, y2 = np.log(inp["rv"]), np.log(inp["rv_star"])
    w = f["w"].to_numpy()
    on = np.isfinite(w)
    tot = (f["c"] + f["p"] + f["u"]).to_numpy()
    assert np.allclose(tot[on], np.exp(y1 + (1 - w) * (y2 - y1))[on], rtol=1e-12)
    assert (f["k"].to_numpy()[~on] == 1).all()


def test_features_pit_rows_up_to_d0(fake_memory):
    inp = _fake_inp(8)
    d0 = 350
    for kind in ("main", "abl", "ctrl"):
        a = WF.features(kind, inp)
        b = dict(inp)
        for key in ("rv", "rv_star", "c", "p", "u"):
            b[key] = inp[key].copy()
            b[key][d0 + 1:] *= 3.0
        z = WF.features(kind, b)
        assert a.iloc[:d0 + 1].equals(z.iloc[:d0 + 1]), kind


# ---------- мутации на копиях ----------
def test_mut_weight_with_own_day(tmp_path):
    m = load_mut(tmp_path, "own", "ok[:s]", "ok[:s + 1]")
    y1, y2 = series(2)
    s = 300
    a, b = y1.copy(), y2.copy()
    a[s] += 5.0
    assert not np.array_equal(m.weights(y1, y2)[s:s + 1], m.weights(a, b)[s:s + 1])
    assert np.array_equal(WF.weights(y1, y2)[s:s + 1], WF.weights(a, b)[s:s + 1])


def test_mut_weight_future_window(tmp_path):
    m = load_mut(tmp_path, "fut", "np.flatnonzero(ok[:s])[-W:]", "np.flatnonzero(ok)[s - 100:s + 150]")
    y1, y2 = series(2)
    a = y1.copy()
    a[400:] += 5.0
    assert not np.array_equal(m.weights(y1, y2)[300], m.weights(a, y2)[300])


def test_mut_no_clip(tmp_path):
    m = load_mut(tmp_path, "clip", "min(max((v2 - c12) / den, 0.0), 1.0)", "(v2 - c12) / den")
    y1, y2 = series(3, s2=0.05, shared=0.5)
    assert (m.weights(y1, y2)[WF.WMIN:] < 0).any()


def test_mut_roll_in_shift(tmp_path):
    m = load_mut(tmp_path, "roll", "out[lag:] = e[:len(e) - lag]", "out = np.roll(e, lag)")
    e = np.random.default_rng(1).normal(0, .1, N)
    assert np.isfinite(m._shift(e)[:WF.SHIFT]).any() and not np.isfinite(WF._shift(e)[:WF.SHIFT]).any()


def test_mut_shift_wrong_lag(tmp_path):
    m = load_mut(tmp_path, "lag", "W, WMIN, SHIFT = 250, 120, 252", "W, WMIN, SHIFT = 250, 120, 251")
    e = np.random.default_rng(1).normal(0, .1, N)
    assert not np.array_equal(m._shift(e), WF._shift(e), equal_nan=True)


def test_mut_ctrl_not_shifted(tmp_path):
    m = load_mut(tmp_path, "ctrl", "        e = _shift(e)\n", "        pass\n")
    e = np.random.default_rng(1).normal(0, .1, N)
    w = np.full(N, 0.2)
    assert np.array_equal(m.k_of("ctrl", w, e), m.k_of("main", w, e))
    assert not np.array_equal(WF.k_of("ctrl", w, e), WF.k_of("main", w, e))


def test_mut_nest_not_identity(tmp_path):
    m = load_mut(tmp_path, "nest", 'if kind == "nest":\n        return np.ones(len(e))', 'if kind == "nest":\n        kind = "main"')
    e = np.random.default_rng(1).normal(0, .1, N)
    w = np.full(N, 0.2)
    assert not (m.k_of("nest", w, e) == 1.0).all() and (WF.k_of("nest", w, e) == 1.0).all()


def test_mut_sign_of_exponent(tmp_path):
    e = np.random.default_rng(1).normal(0, .1, N)
    w = np.full(N, np.nan)
    w[WF.WMIN:] = 0.3
    m2 = load_mut(tmp_path, "sign", "np.exp((1.0 - w[act]) * e[act])", "np.exp(-(1.0 - w[act]) * e[act])")
    assert not np.allclose(m2.k_of("main", w, e), WF.k_of("main", w, e))


def test_mut_k_applied_to_c_only(tmp_path, fake_memory):
    m = load_mut(tmp_path, "konly", 'inp["p"] * k, inp["u"] * k', 'inp["p"], inp["u"]')
    inp = _fake_inp()
    a, b = WF.features("main", inp), m.features("main", inp)
    assert not a["p"].equals(b["p"])
