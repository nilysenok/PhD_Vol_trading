"""W2-G, проверяющий: клетки 2 x 2 (`wg_filt`, `wg_data.cells`) — известный ответ, перестановка строго внутри дня, сброс, PIT, невырожденность; мутации на копиях модулей.
Мутант грузится из файла без записи в sys.modules (классы № 43/52/110); каталог копий — W1_MUT_DIR или tmp_path. Ничего не пишет в боевые каталоги."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

S18 = Path(__file__).resolve().parents[1] / "models_v2/s18"
TH = np.array([-3.0, 0.97, 0.08, 5.0, 0.8])
S, K, Y, S0 = 1000, 6, 2019, 790


def load(name, tmp, old=None, new=None):
    txt = (S18 / (name + ".py")).read_text()
    if old is not None:
        assert txt.count(old) == 1, old
        txt = txt.replace(old, new)
    d = Path(os.environ.get("W1_MUT_DIR") or tmp)
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("%s_wgv_%d.py" % (name, abs(hash((old, new)))))
    p.write_text(txt)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prep(seed=3):
    g = np.random.default_rng(seed)
    n = S * K
    a = np.exp(g.normal(-3.0, 0.8, n)) * g.chisquare(1, n)
    lm = np.log(g.uniform(0.5, 1.5, n))
    return dict(days=pd.bdate_range("2016-01-04", periods=S), seg=np.zeros(S, int), K=np.full(S, K), rv=np.exp(g.normal(0, .3, S)), a=a, lm=lm,
                start=np.arange(S + 1, dtype=np.int64) * K, reset=np.r_[True, np.zeros(S - 1, bool)])


def ref(th, a, lm, st, reset):
    om, ph, ka, nu, phn = th
    c, lam, L = nu - 2.0, om, []
    for s in range(len(st) - 1):
        lam = om if reset[s] else om + phn * (lam - om)
        for k in range(st[s], st[s + 1]):
            x = a[k] * math.exp(-lam)
            lam = om + ph * (lam - om) + ka * ((nu + 1) * x / (c + x) - 1)
        L.append(lam)
    return np.array(L)


def fast_checks(GF, tmp):
    p = prep()
    st = p["start"]
    pa0, pl0 = GF.permute(p, 0)
    pa1, _ = GF.permute(p, 1)
    assert not np.array_equal(pa0, pa1), "j не меняет перестановку"
    for s in (0, 5, 500, S - 1):
        sl = slice(st[s], st[s + 1])
        key = lambda x, y: sorted(zip(np.round(x, 15), np.round(y, 15)))
        assert key(pa0[sl], pl0[sl]) == key(p["a"][sl], p["lm"][sl]), "перестановка не внутри дня или a и m не вместе (день %d)" % s
    assert (pa0 != p["a"]).any()
    assert np.array_equal(GF.resets(p, 1), p["reset"]) and GF.resets(p, 0).all() and len(GF.resets(p, 0)) == S, "сброс n"
    assert GF.REFIT == {"01": (1,), "10": (4,), "00": (1, 4)}, "правило переобучения"
    assert GF.fixed_of("01", TH) == {1: 0.97} and GF.fixed_of("00", TH) == {1: 0.97, 4: 0.0}, "закреплённые"
    assert GF.at_bound([0, 0.9985, 0.1, 5, 0.5], {}) == [1] and GF.at_bound([0, 0.9985, 0.1, 5, 0.5], {1: 0.9985}) == [], "граница"
    q = dict(p, a=p["a"].copy())
    q["a"][st[S0]:] *= 7.0
    t1, i1 = GF.fit_fixed(p["a"], p["lm"], st, p["reset"], 700, {1: 0.97})
    t2, _ = GF.fit_fixed(q["a"], p["lm"], st, p["reset"], 700, {1: 0.97})
    assert np.array_equal(t1, t2) and t1[1] == 0.97 and i1["free"] == [0, 2, 3, 4], "fit_fixed читает сессии ≥ s_end или меняет закреплённое"
    return p


def cells_checks(GD, GF):
    p = prep()
    st, th = p["start"], {Y: TH}
    df, meta = GD.cells(p, th, 0, years=(Y,))
    k = lambda o, n: ref(TH, *(GF.permute(p, 0) if o == 0 else (p["a"], p["lm"])), st, GF.resets(p, n))
    for kind, o, n in (("c11", 1, 1), ("c10", 1, 0), ("c01", 0, 1), ("c00", 0, 0)):
        assert np.allclose(df["%s_%d" % (kind, Y)], k(o, n), rtol=0, atol=1e-10), "клетка " + kind
    assert abs(df["c11_%d" % Y] - df["c10_%d" % Y]).max() > 1e-3 and abs(df["c11_%d" % Y] - df["c01_%d" % Y]).max() > 1e-3
    fr = {kk: v["free"] for kk, v in meta["fit"][Y].items()}
    assert fr == {"r01": [0, 2, 3, 4], "r10": [0, 1, 2, 3], "r00": [0, 2, 3]}, fr
    assert abs(meta["theta"][Y]["r01"][1] - TH[1]) < 1e-15 and meta["theta"][Y]["r10"][4] == 0.0
    q = dict(p, a=p["a"].copy())
    q["a"][st[S0]:] *= 7.0
    d2, m2 = GD.cells(q, th, 0, years=(Y,))
    for kind in GD.KINDS:
        assert np.array_equal(df["%s_%d" % (kind, Y)].to_numpy()[:S0], d2["%s_%d" % (kind, Y)].to_numpy()[:S0]), "будущее меняет прошлое: " + kind
    assert all(meta["theta"][Y][r] == m2["theta"][Y][r] for r in GD.REFITS), "θ переобучения видит сессии ≥ 01.01.Y"


def test_honest_fast(tmp_path):
    fast_checks(load("wg_filt", tmp_path), tmp_path)


def test_honest_cells(tmp_path):
    cells_checks(load("wg_data", tmp_path), load("wg_filt", tmp_path))


F_MUT = {
    "perm_across_days": ('return pa, plm\n\n\ndef resets', 'return np.roll(pa, 1), np.roll(plm, 1)\n\n\ndef resets'),
    "perm_lm_not_with_a": ('a[st[s]:st[s + 1]][p], lm[st[s]:st[s + 1]][p]', 'a[st[s]:st[s + 1]][p], lm[st[s]:st[s + 1]]'),
    "perm_j_ignored": ('default_rng([int(j), d.toordinal()])', 'default_rng([0, d.toordinal()])'),
    "reset_zero_is_carry": ('if n == 1 else np.ones(len(prep["reset"]), bool)', 'if True else np.ones(len(prep["reset"]), bool)'),
    "reset_zero_all_false": ('np.ones(len(prep["reset"]), bool)', 'np.zeros(len(prep["reset"]), bool)'),
    "refit_01_fixes_phin": ('REFIT = {"01": (1,)', 'REFIT = {"01": (1, 4)'),
    "fixed_phi_wrong_index": ('float(th_dyn[1]) if i == 1', 'float(th_dyn[2]) if i == 1'),
    "at_bound_tol_tiny": ('tol: float = 1e-3', 'tol: float = 1e-9'),
    "fit_fixed_no_cut": ('a, lm, st, rs = WF._cut(np.asarray(a, float), np.asarray(lm, float), np.asarray(start, np.int64), np.asarray(reset, np.bool_), s_end)',
                         'a, lm, st, rs = np.asarray(a, float), np.asarray(lm, float), np.asarray(start, np.int64), np.asarray(reset, np.bool_)'),
}
D_MUT = {
    "cells_o_n_swapped": ('o, n = int(k[1]), int(k[2])', 'o, n = int(k[2]), int(k[1])'),
    "cells_s_end_full": ('s_end, td = int((days < pd.Timestamp(Y, 1, 1)).sum()), th_dyn[Y]', 's_end, td = len(days), th_dyn[Y]'),
    "cells_s_end_plus_50": ('s_end, td = int((days < pd.Timestamp(Y, 1, 1)).sum()), th_dyn[Y]', 's_end, td = int((days < pd.Timestamp(Y, 1, 1)).sum()) + 50, th_dyn[Y]'),
}


@pytest.mark.parametrize("name", sorted(F_MUT))
def test_mutation_wg_filt_caught(tmp_path, name):
    m = load("wg_filt", tmp_path, *F_MUT[name])
    with pytest.raises((AssertionError, ValueError, IndexError)):
        fast_checks(m, tmp_path)


@pytest.mark.parametrize("name", sorted(D_MUT))
def test_mutation_wg_data_caught(tmp_path, name):
    m, gf = load("wg_data", tmp_path, *D_MUT[name]), load("wg_filt", tmp_path)
    with pytest.raises((AssertionError, ValueError, IndexError)):
        cells_checks(m, gf)
