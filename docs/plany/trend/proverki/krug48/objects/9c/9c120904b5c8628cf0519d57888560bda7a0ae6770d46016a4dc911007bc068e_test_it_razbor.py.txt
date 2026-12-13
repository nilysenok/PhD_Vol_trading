"""IT_RAZBOR (Ж-298): известный ответ сопоставления «обновление → первый последующий выпуск той же цепочки» и разностей ΔR₁, ΔR₂ на календаре из 6 дней; мутанты ловятся.
Без реальной RV и без seeds 94700–94999. F(w) = exp(w) при B = 1, C = e; F*_i = exp(0,5 + 0,1·i)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("it_razbor_match", Path(__file__).resolve().parents[1] / "scripts/it_razbor/match.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

N = 6
S = np.array([0, 1, 0, 1, 1, 0])
Q, P, PN = 0.5, 0.7, 0.6
EXPECT = [(0, 2), (1, 3), (2, 5), (3, 4)]        # (пара j, выпуск i′); пара 4 (день обработки 5, цепочка 1) — без выпуска; пара 5 не обработана


def issue(B, C, w, kap, on):
    return np.asarray(B, float) ** (1 - np.asarray(w)) * np.asarray(C, float) ** np.asarray(w)


def rec():
    n_it = np.array([1, 1, 1, 1, 1, -1])
    pair = lambda v: np.where(n_it >= 0, v, np.nan)
    return dict(d=np.arange(N), s=S, pi=np.full(N, 0.55), Bt=np.ones(N), Ct=np.full(N, math.e), kappa=np.zeros(N), on=np.zeros(N, bool), Fstar=np.exp(0.5 + 0.1 * np.arange(N)),
                avail=np.arange(N) + 1, n_it=n_it, u_q=pair(0.0), p_star=pair(P), pi_next=pair(PN))


def e(mu_i, w):
    x = (0.5 + 0.1 * mu_i) - w
    return math.exp(x) - x - 1.0


def test_known_answer():
    t = M.transitions(rec(), issue)
    assert list(zip(t["j"], t["i_iss"])) == EXPECT
    assert t["n_unmatched"] == 1
    for n, (j, i2) in enumerate(EXPECT):
        assert t["k"][n] == S[j] and t["i_proc"][n] == j + 1
        assert t["dR1"][n] == pytest.approx(e(i2, P) - e(i2, Q), abs=1e-14)
        assert t["dR2"][n] == pytest.approx(e(i2, PN) - e(i2, P), abs=1e-14)
        assert t["dR1"][n] == pytest.approx(float(M.formula_dr(t["mu"][n], t["Fp"][n], t["Fq"][n])), abs=1e-14)


def _differs(t) -> bool:
    ok = list(zip(t["j"], t["i_iss"])) == EXPECT and t["n_unmatched"] == 1
    d2 = [e(i2, PN) - e(i2, P) for _, i2 in EXPECT]
    return not (ok and np.allclose(t["dR2"], d2, atol=1e-14))


def test_mutant_next_issue_strictly_after(monkeypatch):
    monkeypatch.setattr(M, "next_issue", lambda ip, k, s: next((i for i in range(ip + 1, len(s)) if s[i] == k), -1))
    assert _differs(M.transitions(rec(), issue))


def test_mutant_issue_of_other_chain(monkeypatch):
    monkeypatch.setattr(M, "next_issue", lambda ip, k, s: next((i for i in range(ip, len(s)) if s[i] != k), -1))
    assert _differs(M.transitions(rec(), issue))


def test_mutant_step2_against_q(monkeypatch):
    monkeypatch.setattr(M, "step_deltas", lambda eq, ep, en: (ep - eq, en - eq))
    assert _differs(M.transitions(rec(), issue))


def test_proc_index_and_e_loss():
    assert list(M.proc_index([0, 1, 2], [1, 3, 2])) == [1, 3, 2]
    assert M.e_loss(2.0, 1.0) == pytest.approx(2.0 - math.log(2.0) - 1.0)
