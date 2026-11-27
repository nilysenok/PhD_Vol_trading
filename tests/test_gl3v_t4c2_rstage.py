"""Р3-T4S: слот R (R1, R2, R1s) и слот N (N1, N1n) цикла 2 — известный ответ, сдвиг без переноса, PIT, свойство S, мутанты.

Мутации (копии в scratchpad R3T4S): сдвиг через np.roll; разрывы от базы с будущей строкой; S снят в N1; перестановка src игнорируется;
обучение по парам «закрыто + 1»; квадраты в R1.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c2_helpers import caught, mutant, real
from tests.gl3v_t4c2_stage_helpers import perturbed_states, state_frame

RS = real("rstage")
T0, T1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-08-01")


@pytest.fixture(scope="module")
def ctx():
    fr = state_frame(0)
    from models_v2.gl3v.t4c2 import blend
    return fr, perturbed_states(fr, T0, T1), blend.steps_of(fr)


def test_gaps_known_answer():
    fr = pd.DataFrame({"ln_rv0": [1.0, 2.0]})
    g = RS.gaps(fr, np.array([3.0, 4.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert np.allclose(g, [[2.5, -0.5, 0.5], [3.5, 0.5, 1.5]])


def _shift_check(M):
    fr = pd.DataFrame({"ticker": ["A"] * 300 + ["B"] * 300})
    X = np.c_[np.arange(600.0), -np.arange(600.0)]
    s = M.shift_in_ticker(fr, X)
    assert np.isnan(s[:252]).all() and np.isnan(s[300:552]).all(), "первые 252 строки бумаги не NaN (перенос с конца)"
    assert np.array_equal(s[252:300, 0], np.arange(48.0)) and np.array_equal(s[552:600, 0], np.arange(300.0, 348.0))
    assert not np.isnan(s[252:300]).any()


def test_shift_inside_ticker_no_wraparound_and_np_roll_caught():
    _shift_check(RS)
    mut = mutant("rstage", ('d = pd.DataFrame(X, index=fr.index).groupby(fr["ticker"].to_numpy()).shift(k)\n    return d.to_numpy(float)',
                            "return np.roll(np.asarray(X, float), k, axis=0)"), tag="np_roll")
    assert caught(_shift_check, mut), "сдвиг через np.roll не пойман"


def test_r1_removes_constant_bias_known_answer(ctx):
    """База смещена на −0,5 при точной цели: QLIKE-поправка по закрытым парам возвращает уровень (γ₀ = 0,5) после 252 сессий."""
    fr, _, steps = ctx
    lt = np.log(fr["y"].to_numpy())
    f = fr.assign(lx=lt - 0.5 + 0.01, ll=lt - 0.5 - 0.01)
    out, _ = RS.build("R1", f, steps, lt - 0.5, f["lx"].to_numpy(), f["ll"].to_numpy())
    late = (fr["date"] >= "2019-01-01").to_numpy()
    assert np.abs(out[late] - lt[late]).max() < 0.02, "поправка не возвращает уровень"
    early = (fr["date"] < "2017-06-01").to_numpy()
    assert np.array_equal(out[early], (lt - 0.5)[early]), "до 252 закрытых сессий должна быть база без изменений"


def test_r2_adds_squares_r1_does_not(ctx):
    fr, _, steps = ctx
    base = fr["lh"].to_numpy(float)
    r1, _ = RS.build("R1", fr, steps, base, fr["lx"].to_numpy(float), fr["ll"].to_numpy(float))
    r2, _ = RS.build("R2", fr, steps, base, fr["lx"].to_numpy(float), fr["ll"].to_numpy(float))
    assert not np.array_equal(r1, r2)
    mut = mutant("rstage", ('squares=(0, 1, 2) if form == "R2" else ()', 'squares=(0, 1, 2) if form == "R1" else ()'), tag="sq_swapped")
    m1, _ = mut.build("R1", fr, steps, base, fr["lx"].to_numpy(float), fr["ll"].to_numpy(float))
    assert not np.array_equal(m1, r1), "квадраты в R1 (мутант) не отличимы"


def test_r1s_equals_r1_on_shifted_gaps_and_differs(ctx):
    fr, _, steps = ctx
    base = fr["lh"].to_numpy(float)
    lx, ll = fr["lx"].to_numpy(float), fr["ll"].to_numpy(float)
    s, _ = RS.build("R1s", fr, steps, base, lx, ll)
    r, _ = RS.build("R1", fr, steps, base, lx, ll)
    assert not np.array_equal(s, r)
    from models_v2.gl3v.t4 import c1_stage as S1
    direct, _ = S1.ridge(fr, steps, base, RS.shift_in_ticker(fr, RS.gaps(fr, lx, ll, base)), use_s=False)
    assert np.array_equal(s, direct)


def test_pit_future_does_not_change_past_and_closed_plus_one_caught(ctx):
    fr, f2, steps = ctx
    rows = (fr["date"] < T1).to_numpy()
    for nm, over in (("R1", "R1"), ("R2", "R1"), ("R1s", "R1"), ("N1", "R2"), ("N1n", "R1")):
        outs = []
        for f in (fr, f2):
            lf0 = f["lh"].to_numpy(float)
            outs.append(RS.build(nm, f, steps, lf0, f["lx"].to_numpy(float), f["ll"].to_numpy(float), over=over)[0])
        assert np.array_equal(outs[0][rows], outs[1][rows]), f"{nm}: будущее изменило прогнозы прошлого"
    mut = [SimpleNamespace(start=s.start, test=s.test, train=np.flatnonzero((fr["date"] < s.start).to_numpy())) for s in steps]
    a = RS.build("R1", fr, mut, fr["lh"].to_numpy(float), fr["lx"].to_numpy(float), fr["ll"].to_numpy(float))[0]
    b = RS.build("R1", f2, mut, f2["lh"].to_numpy(float), f2["lx"].to_numpy(float), f2["ll"].to_numpy(float))[0]
    assert not np.array_equal(a[rows], b[rows]), "«закрыто + 1» не отличим от честного"


def test_n1_s_property_mean_a_one_and_n1n_equals_r(ctx):
    fr, _, steps = ctx
    base = fr["lh"].to_numpy(float)
    lx, ll = fr["lx"].to_numpy(float), fr["ll"].to_numpy(float)
    n1, log = RS.build("N1", fr, steps, base, lx, ll)
    means = [x["mean_a"] for x in log if "mean_a" in x and "g0" in x]
    assert means and all(abs(m - 1.0) < 1e-9 for m in means), "mean_T A ≠ 1 у N1"
    nn, logn = RS.build("N1n", fr, steps, base, lx, ll)
    r1, _ = RS.build("R1", fr, steps, base, lx, ll)
    assert np.array_equal(nn, r1), "N1n (без S) ≠ R1"
    mut = mutant("rstage", ('use_s=name == "N1"', "use_s=False"), tag="n1_no_S")
    _, lm = mut.build("N1", fr, steps, base, lx, ll)
    bad = [x["mean_a"] for x in lm if "g0" in x]
    assert not all(abs(m - 1.0) < 1e-9 for m in bad), "N1 без S (мутант) не отличим по mean_T A"


def test_src_permutation_reaches_gaps_and_mutation_ignoring_it_caught(ctx):
    fr, _, steps = ctx
    base = fr["lh"].to_numpy(float)
    lx, ll = fr["lx"].to_numpy(float), fr["ll"].to_numpy(float)
    src = np.random.default_rng(3).permutation(len(fr))
    a, _ = RS.build("R1", fr, steps, base, lx, ll, src=src)
    b, _ = RS.build("R1", fr, steps, base, lx, ll)
    assert not np.array_equal(a, b), "перестановка разрывов не доходит до ступени"
    mut = mutant("rstage", ("    if src is not None:\n        X = X[src]\n", ""), tag="src_ignored")
    m, _ = mut.build("R1", fr, steps, base, lx, ll, src=src)
    assert np.array_equal(m, b) and not np.array_equal(m, a)


def test_unknown_name_refused(ctx):
    fr, _, steps = ctx
    with pytest.raises(KeyError):
        RS.build("R3", fr, steps, fr["lh"].to_numpy(float), fr["lx"].to_numpy(float), fr["ll"].to_numpy(float))
