"""W1-A, проверяющий: фильтр `wa_filt` — известный ответ, причинность, мутации на копиях модуля (каталог копий — W1_MUT_DIR или tmp_path).
Мутант грузится из файла без записи в sys.modules (классы № 43/52/110). Ничего не пишет в боевые каталоги."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "models_v2/s18/wa_filt.py"
TH = (-3.0, 0.97, 0.08, 5.0, 0.8)


def load(tmp, old: str | None = None, new: str | None = None):
    txt = SRC.read_text()
    if old is not None:
        assert txt.count(old) == 1, old
        txt = txt.replace(old, new)
    d = Path(os.environ.get("W1_MUT_DIR") or tmp)
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("wa_filt_mut_%d.py" % abs(hash((old, new))))
    p.write_text(txt)
    spec = importlib.util.spec_from_file_location("wa_filt_copy_" + p.stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def world(S=40, K=6, seed=1):
    g = np.random.default_rng(seed)
    a = np.exp(g.normal(-3.0, 1.0, S * K)) * g.chisquare(1, S * K)
    lm = np.log(g.uniform(0.5, 1.5, S * K))
    reset = np.zeros(S, bool)
    reset[[0, 17]] = True
    return a, lm, np.arange(S + 1, dtype=np.int64) * K, reset


def ref(th, a, lm, st, reset, ll_from=0):
    om, ph, ka, nu, phn = th
    c, ll, lam, L = nu - 2.0, 0.0, om, []
    cst = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * c)
    for s in range(len(st) - 1):
        lam = om if reset[s] else om + phn * (lam - om)
        for k in range(st[s], st[s + 1]):
            x = a[k] * math.exp(-lam)
            if s >= ll_from:
                ll += cst - 0.5 * (lam + lm[k]) - 0.5 * (nu + 1) * math.log(1 + x / c)
            lam = om + ph * (lam - om) + ka * ((nu + 1) * x / (c + x) - 1)
        L.append(lam)
    return ll, np.array(L)


def test_known_answer_pure_python(tmp_path):
    a, lm, st, rs = world()
    m = load(tmp_path)
    ll, L = m.filt(TH, a, lm, st, rs, 5)
    ll0, L0 = ref(TH, a, lm, st, rs, 5)
    assert np.allclose(L, L0, rtol=0, atol=1e-12) and abs(ll - ll0) < 1e-9


@pytest.mark.parametrize("old,new", [
    ("lam = om + ph * (lam - om) + ka * u", "lam = om + ph * (lam - om) - ka * u"),
    ("lam = om + phn * (lam - om)", "lam = om"),
    ("lam = om + phn * (lam - om)", "lam = lam"),
    ("if reset[s]:", "if False:"),
    ("u = (nu + 1.0) * x / (c + x) - 1.0", "u = (nu + 1.0) * x / (c + x)"),
    ("if s >= ll_from:", "if s > ll_from:"),
    ("x = a[k] * math.exp(-lam)\n            if s", "x = a[k] * math.exp(-om)\n            if s"),
])
def test_mutants_of_filter_caught_by_known_answer(tmp_path, old, new):
    a, lm, st, rs = world()
    m = load(tmp_path, old, new)
    ll, L = m.filt(TH, a, lm, st, rs, 5)
    ll0, L0 = ref(TH, a, lm, st, rs, 5)
    assert not (np.allclose(L, L0, rtol=0, atol=1e-12) and abs(ll - ll0) < 1e-9)


def test_future_sessions_do_not_change_past_states(tmp_path):
    a, lm, st, rs = world()
    s0, a2 = 20, a.copy()
    a2[st[s0 + 1]:] *= 7.0
    m = load(tmp_path)
    assert np.array_equal(m.filt(TH, a, lm, st, rs)[1][: s0 + 1], m.filt(TH, a2, lm, st, rs)[1][: s0 + 1])
    mut = load(tmp_path, "L[s] = lam", "L[s] = lam + 1e-3 * a[start[min(s + 1, S - 1)]]")
    assert not np.array_equal(mut.filt(TH, a, lm, st, rs)[1][: s0 + 1], mut.filt(TH, a2, lm, st, rs)[1][: s0 + 1])


def test_order_matters_only_with_dynamics_and_static_root_is_order_free(tmp_path):
    a, lm, st, rs = world()
    p = a.copy()
    for s in range(len(st) - 1):
        p[st[s]:st[s + 1]] = np.random.default_rng(s).permutation(a[st[s]:st[s + 1]])
    m = load(tmp_path)
    assert not np.allclose(m.filt(TH, a, lm, st, rs)[1], m.filt(TH, p, lm, st, rs)[1], atol=1e-6)
    th0 = (TH[0], TH[1], 0.0, TH[3], TH[4])      # κ = 0: порядок не важен для L закрытия
    assert np.allclose(m.filt(th0, a, lm, st, rs)[1], m.filt(th0, p, lm, st, rs)[1], atol=1e-12)
    assert np.allclose(m.static_root(a, st, 5.0), m.static_root(p, st, 5.0), rtol=0, atol=1e-12)


def test_static_root_known_answer_and_mutant(tmp_path):
    A, nu, K = 0.37, 6.0, 9
    a, st = np.full(2 * K, A), np.array([0, K, 2 * K], np.int64)
    want = math.log(A * nu / (nu - 2.0))      # u = 0 при x = (ν−2)/ν
    m = load(tmp_path)
    assert np.allclose(m.static_root(a, st, nu), want, atol=1e-9)
    mut = load(tmp_path, "if g > 0.0:\n                lo = mid\n            else:\n                hi = mid", "if g < 0.0:\n                lo = mid\n            else:\n                hi = mid")
    assert not np.allclose(mut.static_root(a, st, nu), want, atol=1e-3)
    z = np.zeros(K)
    assert np.isnan(m.static_root(z, np.array([0, K], np.int64), nu)).all()      # нет корня (Д4: NaN, без подстановки)


def _sim(S=620, K=8, seed=3):
    g, th = np.random.default_rng(seed), (-3.0, 0.98, 0.07, 6.0, 0.85)
    lam, a = th[0], np.empty(S * K)
    for s in range(S):
        lam = th[0] if s == 0 else th[0] + th[4] * (lam - th[0])
        for k in range(K):
            e = g.standard_t(th[3]) * math.sqrt((th[3] - 2) / th[3])
            a[s * K + k] = math.exp(lam) * e * e
            x = a[s * K + k] * math.exp(-lam)
            lam = th[0] + th[1] * (lam - th[0]) + th[2] * ((th[3] + 1) * x / (th[3] - 2 + x) - 1)
    return a, np.zeros(S * K), np.arange(S + 1, dtype=np.int64) * K, np.r_[True, np.zeros(S - 1, bool)]


def test_fit_never_reads_bars_after_s_end_and_cut_mutant_caught(tmp_path):
    a, lm, st, rs = _sim()
    s_end, a2 = 560, a.copy()
    a2[st[s_end]:] *= 5.0
    m = load(tmp_path)
    t1, t2 = m.fit(a, lm, st, rs, s_end)[0], m.fit(a2, lm, st, rs, s_end)[0]
    assert np.array_equal(t1, t2)
    mut = load(tmp_path, "return a[:e], lm[:e], start[: s_end + 1], reset[:s_end]", "return a, lm, start, reset")
    assert not np.array_equal(mut.fit(a, lm, st, rs, s_end)[0], mut.fit(a2, lm, st, rs, s_end)[0])
    assert np.all(np.abs(t1 - np.array([-3.0, 0.98, 0.07, 6.0, 0.85])) < [0.4, 0.05, 0.05, 2.5, 0.2])      # грубо; φ_N на границе 1,0 при 620 сессиях — слабо идентифицирован (замечание)
