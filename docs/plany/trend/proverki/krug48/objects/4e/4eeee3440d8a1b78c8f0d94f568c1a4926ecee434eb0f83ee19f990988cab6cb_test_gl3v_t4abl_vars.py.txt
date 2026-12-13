"""Р8-ABL: известный ответ формул h5/h22, вложение h1 (T0 ≡ HH½, L0 ≡ HG, F_<c> ≡ деревья без столбца), мутанты. Синтетика, боевых файлов не читает, ничего не пишет."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4abl import ladder as LD, vars as V
from models_v2.gl3v.t4c12 import ser12 as SE
from tests.gl3v_t4c12_helpers import frame1, frame5, frame22


def bits(x):
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


def fr1():
    fr = frame1(nt=6, start="2016-01-04", end="2019-06-28")
    rng = np.random.default_rng(1)
    n = len(fr["y"])
    fr["lb0"] = fr["b0"] + rng.normal(0, 0.05, n)
    fr["llin"] = fr["b0"] + rng.normal(0, 0.05, n)
    fr["lk"] = fr["b0"] + rng.normal(0, 0.05, n)
    fr["p5"] = fr["b0"] + 0.3 * fr["l5"]
    fr["x13"] = fr["x13"]
    return fr


def fr5():
    fr = frame5(nt=5)
    rng = np.random.default_rng(2)
    n = len(fr["y"])
    fr["f0raw"], fr["l4raw"] = fr["f0"] + 0.01, fr["l4"] + 0.01
    for k in ("lb0", "llin", "f2f", "lk"):
        fr["h1_" + k] = fr["hh"] + rng.normal(0, 0.05, n)
    return fr


def f5c(p, hh):
    return (2.0 * p + hh) / 3.0


def test_h5_known_answer_formulas():
    fr = fr5()
    f0, l4, hh = fr["f0"], fr["l4"], fr["hh"]
    p5s = 0.5 * f0 + 0.5 * l4
    exp = {"BASE": f5c(p5s, hh), "X_HH": p5s, "X_F0": f5c(l4, hh), "X_L": f5c(f0, hh),
           "KL_F0": f5c(0.5 * fr["f0raw"] + 0.5 * l4, hh), "KL_L": f5c(0.5 * f0 + 0.5 * fr["l4raw"], hh),
           "HH_B": f5c(p5s, fr["h1_lb0"]), "HH_N": f5c(p5s, fr["h1_llin"]), "HH_J": f5c(p5s, fr["h1_lk"]),
           "HH_D": f5c(p5s, 0.5 * fr["h1_f2f"] + 0.5 * fr["h1_llin"])}
    for vid, e in exp.items():
        assert np.array_equal(bits(V.variant(fr, 5, vid)[0]), bits(e)), vid


def test_h5_mutation_wrong_weights_caught(monkeypatch):
    fr = fr5()
    good = V.variant(fr, 5, "BASE")[0].copy()
    monkeypatch.setattr(V.ST, "f5c", lambda p, hh: 0.5 * np.asarray(p) + 0.5 * np.asarray(hh))   # мутант: веса ½/½ вместо ⅔/⅓
    assert not np.array_equal(bits(V.variant(fr, 5, "BASE")[0]), bits(good))


def test_h5_missing_hh_takes_base_not_constant():
    fr = fr5()
    fr["h1_lb0"] = fr["h1_lb0"].copy()
    fr["h1_lb0"][:3] = np.nan
    v = V.variant(fr, 5, "HH_B")[0]
    assert np.isfinite(v).all() and np.array_equal(bits(v[:3]), bits(V.variant(fr, 5, "BASE")[0][:3]))


def test_h22_known_answer_formulas():
    fr = frame22(nt=5)
    rng = np.random.default_rng(3)
    n = len(fr["y"])
    fr["f0"], fr["l4"] = fr["hh"] + rng.normal(0, .05, n), fr["hh"] + rng.normal(0, .05, n)
    fr["f0raw"], fr["l4raw"] = fr["f0"] + .01, fr["l4"] + .01
    xk, lf3, p5s = fr["xkc"], fr["lf3"], fr["p5s"]
    m = 0.5 * xk + 0.5 * lf3
    g = lambda mm, p: (2.0 * mm + p) / 3.0  # noqa: E731
    exp = {"BASE": g(m, p5s), "X_P5": m, "X_X": g(lf3, p5s), "X_L": g(xk, p5s), "P_F0": g(m, fr["f0"]), "P_L": g(m, fr["l4"]),
           "KL_F0": g(m, 0.5 * fr["f0raw"] + 0.5 * fr["l4"]), "KL_L": g(m, 0.5 * fr["f0"] + 0.5 * fr["l4raw"])}
    for vid, e in exp.items():
        assert np.array_equal(bits(V.variant(fr, 22, vid)[0]), bits(e)), vid


def test_h22_mutation_equal_weights_caught(monkeypatch):
    fr = frame22(nt=5)
    fr["f0"] = fr["l4"] = fr["f0raw"] = fr["l4raw"] = fr["hh"]
    good = V.variant(fr, 22, "BASE")[0].copy()
    src = V.h22_variant.__code__
    monkeypatch.setattr(V, "h22_variant", lambda f, vid: (0.5 * f["xkc"] + 0.5 * f["lf3"] + f["p5s"]) / 2.0)     # мутант: веса ветвей ½/½ вместо ⅔/⅓
    assert not np.allclose(V.variant(fr, 22, "BASE")[0], good) and src is not None


def test_h1_t0_equals_anchor_and_l0_equals_hg_bitwise():
    fr = fr1()
    assert np.array_equal(bits(V.variant(fr, 1, "T0")[0]), bits(fr["b0"]))
    hg = SE.walk(fr, fr["x13"])[0]
    assert np.array_equal(bits(V.variant(fr, 1, "L0")[0]), bits(hg))


def test_h1_mutation_l0_other_columns_caught():
    fr = fr1()
    hg = SE.walk(fr, fr["x13"])[0]
    bad = SE.walk(fr, fr["x13"][:, 1:])[0]                              # мутант: потерян первый признак
    assert not np.array_equal(bits(bad), bits(hg))


def test_h1_loo_equals_trees_without_column_and_drop_changes_series():
    fr = fr1()
    c = LD.HG_COLS[0]
    cols = [x for x in LD.HG_COLS if x != c]
    exp = SE.walk(fr, np.column_stack([SE.x_cols(fr, cols), fr["p5"] - fr["b0"]]))[0]
    got = V.variant(fr, 1, "F_" + c)[0]
    assert np.array_equal(bits(got), bits(exp))
    assert not np.array_equal(bits(got), bits(V.variant(fr, 1, "BASE")[0]))


def test_h1_anchor_variant_uses_own_anchor_for_ell5():
    fr = fr1()
    got = V.variant(fr, 1, "A_B")[0]
    exp = SE.walk(dict(fr, b0=fr["lb0"]), np.column_stack([fr["x13"], fr["p5"] - fr["lb0"]]))[0]
    assert np.array_equal(bits(got), bits(exp))
    bad = SE.walk(dict(fr, b0=fr["lb0"]), np.column_stack([fr["x13"], fr["p5"] - fr["b0"]]))[0]     # мутант: ℓ5 от HH½, а не от своей опоры
    assert not np.array_equal(bits(bad), bits(got))


def test_ladder_counts_and_unique_ids():
    assert {h: len(LD.registered(h)) for h in LD.HS} == {1: 24, 5: 10, 22: 8}
    assert LD.n_comparisons() == 39
    allp = LD.all_registered("dev") + LD.all_registered("full")
    assert len(allp) == len(set(allp)) == 84
