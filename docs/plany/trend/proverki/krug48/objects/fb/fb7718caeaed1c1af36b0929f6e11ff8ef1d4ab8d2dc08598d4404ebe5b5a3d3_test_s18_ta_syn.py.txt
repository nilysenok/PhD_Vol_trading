"""TA-SYN, тестировщик (Y.G3, Y.G4, TA-M17): истина синтетики `ta_syn.truth` против независимого эталона (последовательная рекурсия с α* = 0,05 по формулам
S_TA_SPEC разд. 5.1) и против боевого прохода `ta_core.recurse`/`final` при фиксированном α* побитно (e(F*) = 0). Без записи в data/, docs/, CHECKPOINT."""
import numpy as np
import pytest

import test_s18_ta_core_h as H
import test_s18_ta_syn_h as S

KINDS = ("TA1", "TA", "TAC")


@pytest.fixture(scope="module")
def world():
    X = S.inp()
    return X, {k: S.tilde(X, k) for k in (1, 4)}


def fixed_alpha_f(kind, Y, M, C, X, astar=0.05):
    """F тем же боевым проходом `ta_core.recurse` + `final` с фиксированным α* (мера «e(F*) = 0 побитно», Y.G4)."""
    core = H.mod()
    qc, qm = H.ql(Y, C), H.ql(Y, M)
    abar = core.abar_of(X) if kind == "TAC" else None
    mult = {"TA1": None, "TA": lambda i, j, k: X["a"][j], "TAC": lambda i, j, k: abar[i, k]}[kind]
    pis, _ = core.recurse(qc, qm, X["s"], X["ncl"], lambda i: (astar, astar), mult)
    return core.final(M, C, pis[np.arange(X["n"]), X["s"]], X)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("k", (1, 4))
def test_truth_equals_independent_sequential_oracle(world, kind, k):
    X, ex = world
    M, C = ex[k]
    Z = S.noise(0)
    Y, Fs = S.mod().truth(Z, M, C, X, kind)
    Yo, Fo = S.truth_own(Z, M, C, X, kind)
    assert np.allclose(Fs, Fo, rtol=1e-11, atol=0) and np.allclose(Y, Yo, rtol=1e-11, atol=0)
    assert np.array_equal(Y, Fs * Z)           # Y = F*·Z, единственный вход потерь
    assert np.isfinite(Y).all() and (Fs > 0).all()


def test_astar_default_is_005_and_kinds_differ(world):
    X, ex = world
    M, C = ex[4]
    Z = S.noise(1)
    y5, f5 = S.mod().truth(Z, M, C, X, "TA")
    y5b, f5b = S.mod().truth(Z, M, C, X, "TA", astar=0.05)
    y2, f2 = S.mod().truth(Z, M, C, X, "TA", astar=0.02)
    assert np.array_equal(f5, f5b) and not np.allclose(f5, f2, rtol=1e-6)
    f1 = S.mod().truth(Z, M, C, X, "TA1")[1]
    fc = S.mod().truth(Z, M, C, X, "TAC")[1]
    assert not np.array_equal(f1, f5) and not np.array_equal(fc, f5) and not np.array_equal(f1, fc)   # истины трёх классов различимы (№ 184)


@pytest.mark.parametrize("kind", KINDS)
def test_estar_is_zero_bitwise_fixed_alpha_on_own_Y(world, kind):
    """S-TA1 с α* на Y «нулевого» = F*, S-TA с α* на Y «скорости» = F* (и TAC) — побитно: e(F*) = 0 точно."""
    X, ex = world
    for k in (1, 4):
        M, C = ex[k]
        Y, Fs = S.mod().truth(S.noise(2), M, C, X, kind)
        F = fixed_alpha_f(kind, Y, M, C, X)
        assert np.array_equal(F, Fs), (kind, k, float(np.abs(F / Fs - 1).max()))
        assert S.e_of(F, Fs) == 0.0


def test_wrong_class_has_positive_e_and_e_is_nonnegative(world):
    """S-TA1 (α* без часов) на Y «скорости»: e > 0; поточечно r − ln r − 1 ≥ 0 (знак «минус» дал бы e < 0)."""
    X, ex = world
    M, C = ex[4]
    Y, Fs = S.mod().truth(S.noise(3), M, C, X, "TA")
    F1 = fixed_alpha_f("TA1", Y, M, C, X)
    r = Fs / F1
    assert (r - np.log(r) - 1.0 >= 0).all() and S.e_of(F1, Fs) > 0
    assert S.e_of(F1, Fs) == pytest.approx(float(np.mean(r - np.log(r) - 1.0)), rel=1e-15)


def test_k1_experts_are_C_bitwise_and_k_gt1_changes_pi(world):
    X, ex = world
    assert np.array_equal(ex[1][1], X["C"]) and np.array_equal(ex[1][0], X["M"])
    assert not np.allclose(ex[4][1], X["C"], rtol=1e-3)
    Z = S.noise(0)
    f1 = S.mod().truth(Z, *ex[1], X, "TA")[1]
    f4 = S.mod().truth(Z, *ex[4], X, "TA")[1]
    assert not np.allclose(f1, f4, rtol=1e-6)


def test_truth_is_pit_future_Z_does_not_change_past_F(world):
    """F*_i зависит от Z только до дня i − 1: порча Z после дня D не меняет F* на днях ≤ D."""
    X, ex = world
    M, C = ex[4]
    Z = S.noise(4)
    Z2 = Z.copy()
    Z2[1000:] = Z2[1000:][::-1] * 1.7
    Fa = S.mod().truth(Z, M, C, X, "TA")[1]
    Fb = S.mod().truth(Z2, M, C, X, "TA")[1]
    assert np.array_equal(Fa[:1001], Fb[:1001]) and not np.allclose(Fa[1005:], Fb[1005:])
