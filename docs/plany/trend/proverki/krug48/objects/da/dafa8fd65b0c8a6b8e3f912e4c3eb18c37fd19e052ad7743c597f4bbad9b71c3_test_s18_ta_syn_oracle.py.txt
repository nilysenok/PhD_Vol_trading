"""TA-SYN, тестировщик: проверка самого эталона истины `truth_own` (не зависит от `ta_syn`): известный ответ на малом примере, согласие с боевым `ta_core.recurse`/`final`."""
import numpy as np
import pytest

import test_s18_ta_core_h as H
import test_s18_ta_syn_h as S


@pytest.mark.parametrize("kind,mult", [("TA1", None), ("TA", "a")])
def test_oracle_matches_core_fixed_alpha_pass(kind, mult):
    X = S.inp()
    M, C = S.tilde(X, 4)
    Y, F = S.truth_own(S.noise(0), M, C, X, kind)
    core = H.mod()
    pis, _ = core.recurse(H.ql(Y, C), H.ql(Y, M), X["s"], X["ncl"], lambda i: (0.05, 0.05), None if mult is None else (lambda i, j, k: X["a"][j]))
    Fc = core.final(M, C, pis[np.arange(X["n"]), X["s"]], X)
    assert np.allclose(F, Fc, rtol=1e-12, atol=0) and np.array_equal(Y, F * S.noise(0))


def test_oracle_first_day_is_unconditional_and_a_one_equals_ta1_when_a_is_one():
    X = S.inp()
    M, C = S.tilde(X, 4)
    Z = S.noise(5)
    Y1, F1 = S.truth_own(Z, M, C, X, "TA1")
    X1 = dict(X, a=np.ones(X["n"]))
    Y2, F2 = S.truth_own(Z, M, C, X1, "TA")
    assert np.array_equal(F1, F2) and np.array_equal(Y1, Y2)      # a ≡ 1 ⇒ класс S-RCK (вложение, ветка a = 1)
    assert np.allclose(F1[0], np.exp(0.5 * np.log(M[0]) + 0.5 * np.log(C[0])) * (np.exp(X["beta"][0]) if X["on"][0] else 1.0), rtol=1e-14)   # π = 0,5 до первых пар


def test_e_of_known_answer():
    assert S.e_of(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
    r = np.exp(0.1)
    assert S.e_of(np.array([1.0]), np.array([r])) == pytest.approx(r - 0.1 - 1.0, rel=1e-14)
    assert S.e_of(np.array([1.0]), np.array([1 / r])) == pytest.approx(1 / r + 0.1 - 1.0, rel=1e-14)
